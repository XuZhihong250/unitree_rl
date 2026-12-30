"""V4 Isaac Lab adapter. Free floating H1, only position drives act on the robot."""

import torch
from isaaclab.managers import ActionTerm, ObservationGroupCfg, ObservationTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

from . import balance
from .motor import CourseContext, MotorState
from .stages import V4_FLAT
from .v4_gait import (ACTIONS, DROP, HALF_WIDTH, HIP_X, HIP_Y, HIP_Z, NEUTRAL_X, IDLE, LAND, SHIFT, SWING,
                      Gait, surface_at)
from .v4_kinematics import leg_ik, sole_geometry
from .v4_metrics import V4Metrics


class V4Motor(MotorState):
    """Track real sole contact and the last commanded step independently for each lane."""

    def __init__(self, env, rays):
        super().__init__(env, rays)
        self.stage = env.cfg.stage
        self.drills = self.stage in (*V4_FLAT, "v4_step")
        self.metrics = V4Metrics(env.num_envs, env.device, self.stage, env.step_dt)
        self.gait = Gait(env.num_envs, env.device, env.step_dt, self.stage == "v4_march")
        self.filtered = torch.zeros_like(self.gait.params)
        self.active = torch.zeros_like(self.gait.left)
        self.started = torch.zeros_like(self.active)
        self.paired = env.cfg.scene.terrain.terrain_generator.repeat_lane
        self.spawn = torch.zeros_like(self.command[:, :2])
        self.skid = torch.zeros_like(self.air)

    def reset(self, ids, xy):
        self.spawn[ids] = xy
        self.metrics.reset(ids, xy)
        self.gait.reset(ids, torch.rand(len(ids), device=xy.device) < .5 if not self.paired else True)
        for buf in (self.filtered, self.command, self.active, self.started, self.skid):
            buf[ids] = 0

    def push(self, env):
        pass

    def request(self, env):
        elapsed = env.episode_length_buf * env.step_dt
        moving = elapsed >= 1.30
        if self.stage == "v4_stand":
            moving = torch.zeros_like(moving)
        elif self.stage in ("v4_march", "v4_walk"):
            moving &= elapsed < env.cfg.episode_length_s - 2.2
        elif self.stage == "v4_step":
            moving &= self.metrics.best_first_s < .2 - 1e-5
        else:
            moving &= ~env.episodes.reached
        return moving

    def reward(self, env, motion, points, failed, power):
        data = env.scene["robot"].data
        g = self.gait
        feet = motion.feet
        corners = sole_geometry(feet, data.body_quat_w[:, env.feet])
        margin = corners[..., 2] - surface_at(env.courses, corners[..., 0], corners[..., 1])
        clearance = margin.amin(2)
        # Only measure the material point closest to the tread, not ankle translation.
        offset = (corners - feet[:, :, None]).gather(
            2, margin.argmin(2)[:, :, None, None].expand(-1, -1, 1, 3)).squeeze(2)
        vel = (data.body_link_lin_vel_w[:, env.feet]
               + torch.linalg.cross(data.body_link_ang_vel_w[:, env.feet], offset))
        self.skid.copy_(vel[:, :, :2].norm(dim=-1) * motion.contact)
        _, _, load, _, _ = self.sense(env)
        local = quat_apply_inverse(yaw_quat(data.root_quat_w), motion.velocity)[:, :2]
        # The entire leading foot has to be on the top, not just its toe.
        on = ((corners[..., 0].amin(2) > env.courses.top_x[:, None])
              & ((corners[..., 2].amin(2) - env.courses.top_z[:, None]).abs() < .025)
              & motion.contact & (load >= .55) & (self.skid < .14))
        first = on.any(1) & ~failed & (motion.up > .94)
        was_first = self.metrics.best_first_s >= .2 - 1e-5
        steps = self.metrics.record(motion, env.episodes, self.command, local, data.root_ang_vel_w[:, 2],
                                    self.pushed, clearance, self.skid, load, g.swing, self.active, first)
        swing = g.swing
        # A transfer counts when the other foot is down. A hop earns no tracking reward.
        supported = (~swing & motion.contact).any(1)
        airborne = supported & ~(swing & motion.contact).any(1)
        swing_xyz = (feet * swing[..., None]).sum(1)
        tracking = torch.exp(-((swing_xyz - g.path) / .05).square().sum(1))
        lifting = (g.mode == SWING) & supported
        clear = ((clearance * swing).sum(1) / .03).clamp(0., 1.)
        count = self.metrics.counts
        matched = steps.any(1) & ((count[:, 0] - count[:, 1]).abs() <= 1)
        # Rates integrate with dt. Discrete rewards are paid once per measured landing.
        rate = (.5 * motion.up + .5 * torch.exp(-4. * motion.spin.square())
                - .003 * power.clamp_max(500.) - 2.5 * self.skid.sum(1).clamp_max(1.)
                - .05 * self.filtered.square().mean(1) - 2. * ~motion.contact.any(1))
        rate += self.active * (lifting * (tracking + 1.4 * airborne * clear)
                               + .4 * (g.mode == SHIFT) * supported * (load * ~swing).sum(1)
                               - .08 * (count[:, 0] - count[:, 1]).abs().clamp_max(5.))
        rate += ~self.active * (env.episodes.steady > .1)
        events = .45 * matched.float()
        if self.stage in ("v4_stand", "v4_march"):
            rate -= 3. * (motion.root[:, :2] - self.spawn).norm(dim=1).clamp_max(.5)
        else:
            rate += self.active * (2. * motion.velocity[:, 0].clamp(-.3, .4)
                                   - .35 * (local[:, 0] - self.command[:, 0]).abs().clamp_max(1.))
        if self.stage == "v4_step":
            rate += 4. * first
            events += 3. * (~was_first & (self.metrics.best_first_s >= .2 - 1e-5))
        if self.drills:
            points = -6. * failed
        return (rate + events / env.step_dt) * ~failed + points / env.step_dt


class FootControl(ActionTerm):
    """Nine bounded gait parameters, analytic IK, load-aware ankle feedback, then joint PD."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._raw = torch.zeros_like(env.motor.filtered)
        self._target = self._asset.data.default_joint_pos.clone()
        self.joints = [self._asset.find_joints([f"left_{j}", f"right_{j}"], preserve_order=True)[0]
                       for j in ("hip_pitch", "knee", "ankle", "hip_roll", "hip_yaw")]

    @property
    def action_dim(self):
        return ACTIONS

    @property
    def raw_actions(self):
        return self._raw

    @property
    def processed_actions(self):
        return self._target

    def reset(self, env_ids=None):
        self._raw[env_ids] = 0.
        self._target[env_ids] = self._asset.data.default_joint_pos[env_ids]

    @torch.no_grad()
    def process_actions(self, actions):
        env, data = self._env, self._asset.data
        state = env.motor
        g = state.gait
        self._raw.copy_(actions)
        state.filtered.lerp_(actions.tanh(), .24)
        a = state.filtered
        feet = data.body_pos_w[:, env.feet] - env.scene.env_origins[:, None]
        root = data.root_pos_w - env.scene.env_origins
        center, v, load, contact, _ = state.sense(env)
        state.active.copy_(state.request(env))
        walk = state.active & (state.stage not in ("v4_march", "v4_stand"))
        state.command[:, 0] = .10 * walk
        yaw = yaw_quat(data.root_quat_w)
        separation = quat_apply_inverse(yaw, feet[:, 0] - feet[:, 1])
        stance_com = center[:, 0] + (.175 * (load[:, 0] - load[:, 1]) + g.left.float() - .5) * separation[:, 0]
        # Extrapolate COM from the support ankle, before latching the next step.
        capture = (stance_com - .015 + .40 * (v[:, 0] - .10)).clamp(-.060, .065)
        edge = env.courses.stairs[:, :, 0]
        approach = ((edge - (feet[:, :, 0] * ~g.swing).sum(1, keepdim=True) <= .248)
                    & (edge > (feet[:, :, 0] * g.swing).sum(1, keepdim=True) - .05)).any(1)
        g.update(state.active, feet, contact, load, a, env.courses.stairs, env.courses, capture)
        swing = g.swing
        moving = ((g.mode == SWING) | (g.mode == LAND))[:, None] & swing
        relative = quat_apply_inverse(data.root_quat_w, g.path - root)
        # Track measured stance spacing. The stance holds its ground during swing.
        spread = .5 * separation[:, :1] * state.side
        state.started |= walk
        x = NEUTRAL_X + spread.clamp(-.20, .20) * state.started[:, None]
        rising = (g.end[:, 2] - g.start[:, 2] > .002) & moving.any(1)
        # A long uphill swing must not pull the planted leg backwards with it.
        # Keep the support ankle close to the hip until the new foot takes load.
        x = torch.where(rising[:, None], NEUTRAL_X + spread.clamp_min(.025), x)
        x = torch.where(moving, (relative[:, :1] - HIP_X).clamp(-.32, .34), x)
        lateral = center[:, 1] + .175 * (load[:, 0] - load[:, 1]) * separation[:, 1]
        bias = (.5 * lateral).clamp(-.085, .085)
        y = (HALF_WIDTH - HIP_Y) * state.side - bias[:, None]
        y = torch.where(moving, relative[:, 1:2] - HIP_Y * state.side, y)
        # Keep both legs on their own treads while raising the pelvis over the new support.
        surface = surface_at(env.courses, feet[:, :, 0], feet[:, :, 1])
        support_z = (surface * ~swing).sum(1)
        base_z = torch.where(moving.any(1), support_z, surface.mean(1))
        shift = g.shift * torch.where(approach, 1.15, 1.)
        pressure = .09 * lateral + .05 * v[:, 1] - .15 * shift
        # Once both feet are on the destination, arrest residual sway. Do
        # not increase the feedback gain during the final swing or landing.
        holding = env.episodes.reached & ~state.active & (g.mode == IDLE)
        pressure = torch.where(holding, 1.35 * pressure, pressure).clamp(-.014, .014)
        drop = DROP + base_z[:, None] - surface - g.preload[:, None] * swing
        drop += pressure[:, None] * state.side * ~moving.any(1, keepdim=True)
        drop = torch.where(moving, -relative[:, 2:3] - HIP_Z + .11536 * state.side * y / .78
                           + .002, drop)
        lift_pitch = -.06 * (4. * g.phase * (1. - g.phase))
        hip, knee, ankle, roll = leg_ik(x, y, drop, moving * lift_pitch[:, None])
        # Loaded feet provide pitch control. In the air the toe pitch follows IK.
        desired = state.command[:, :1] * 1.425 + .025 * a[:, 8:9]
        desired += .21 * ((approach & (g.mode == SHIFT)) | rising)[:, None]
        arm = (4. * center[:, :1] + 1.4 * (v[:, :1] - desired)).clamp(-.080, .145)
        correction = .5 * 9.81 / balance.ANKLE_KP * state.mass * arm
        correction *= torch.where(holding, 1.20, 1.)[:, None]
        measured = data.joint_pos[:, self.joints[2]]
        ankle += (~moving) * (measured - ankle + correction).clamp(-.48, .48)
        turn = (.10 * a[:, 7:8] - .20 * yaw[:, 3:4]).clamp(-.13, .13) * moving
        for ids, target in zip(self.joints, (hip, knee, ankle, roll, turn)):
            previous = self._target[:, ids]
            self._target[:, ids] = previous + (target - previous).clamp(-.085, .085) * .72
        lo, hi = data.soft_joint_pos_limits.unbind(-1)
        self._target.clamp_(lo, hi)

    def apply_actions(self):
        self._asset.set_joint_position_target(self._target)


def observe(env):
    state, data = env.motor, env.scene["robot"].data
    g = state.gait
    scan = env.scene["scan"].data
    terrain = balance.terrain_features(scan.ray_hits_w[..., 2], scan.pos_w[:, 2], env.under_root)
    center, velocity, load, contact, height = state.sense(env)
    root = data.root_pos_w - env.scene.env_origins
    feet = data.body_pos_w[:, env.feet] - env.scene.env_origins[:, None]
    toe = sole_geometry(feet, data.body_quat_w[:, env.feet])
    gap = toe[..., 2] - surface_at(env.courses, toe[..., 0], toe[..., 1])
    edge = env.courses.stairs[:, None, :, 0]
    next_x = edge.masked_fill(edge <= feet[:, :, :1], 100.).amin(2)
    dist = (next_x - toe[..., 0].amax(2)).clamp(-.3, 1.5)
    return torch.cat((
        data.root_lin_vel_b, .25 * data.root_ang_vel_b, data.projected_gravity_b,
        data.joint_pos - data.default_joint_pos, .05 * data.joint_vel, state.filtered,
        state.target(env).clamp(-1., 1.), state.request(env)[:, None].float(), state.command[:, :1],
        (feet - root[:, None]).flatten(1), height * 5., dist, state.skid.clamp_max(2.),
        gap[:, :, :2].amin(2) * 5., gap[:, :, 2:].amin(2) * 5., yaw_quat(data.root_quat_w)[:, 3:4],
        center * 4., velocity, load, contact.float(), g.swing.float(),
        torch.stack([g.mode == i for i in range(5)], 1).float(),
        g.phase[:, None], g.t[:, None].clamp_max(1.), g.shift[:, None] * 10.,
        ((g.end - root).clamp(-1., 1.) * (g.mode >= SWING)[:, None]), terrain,
    ), dim=1)


@configclass
class FootPolicy(ObservationGroupCfg):
    state = ObservationTermCfg(func=observe)


@configclass
class FootObservations:
    policy = FootPolicy()
    context = CourseContext()


def configure_v4(cfg, args):
    if args.push_scale is not None:
        raise ValueError("--push_scale applies only to V3 balance/walk.")
    cfg.training = args.mode == "train"
    cfg.diagnostic = args.mode in ("check", "preview")
    cfg.scene.terrain.terrain_generator.stage = cfg.stage
    cfg.actions.joints.class_type = FootControl
    cfg.observations = FootObservations()
    cfg.scene.scan.pattern_cfg.resolution = .10
    cfg.episode_length_s = {"v4_stand": 6., "v4_march": 10., "v4_walk": 17.,
                            "v4_step": 14., "v4_climb": 24., "v4_stairs": 50., "v4_full": 110.}[cfg.stage]
    cfg.scene.robot.init_state.pos = (0., 0., 1.033)
    cfg.scene.robot.actuators["legs"].stiffness = 900.
    cfg.scene.robot.actuators["legs"].damping = 32.
    cfg.scene.robot.spawn.articulation_props.solver_position_iteration_count = 8
    cfg.sim.dt, cfg.decimation, cfg.sim.render_interval = .0025, 8, 8
    cfg.scene.contact.update_period = cfg.sim.dt
    cfg.scene.robot.init_state.joint_pos.pop(".*_hip_roll", None)
    cfg.scene.robot.init_state.joint_pos.update({
        "left_hip_roll": -.125, "right_hip_roll": .125,
        ".*_hip_pitch": -.135, ".*_knee": .392, ".*_ankle": -.257,
    })
    cfg.events.root.params["pose_range"] = {"x": (-.05, .05), "y": (-.08, .08), "yaw": (-.035, .035)}
