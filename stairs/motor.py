"""Isaac Lab adapter for V3 command following and the frozen motor policy."""

import torch

import isaaclab.envs.mdp as mdp
from isaaclab.managers import ActionTerm, ObservationGroupCfg, ObservationTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

from . import balance, locomotion
from .drills import DURATIONS, Drills
from .metrics import V3Metrics
from .policies import HIGH_ACTIONS, combine_actions


class MotorState:
    """Per-lane command, support and gait state. Mutate only on action, reward or reset."""

    def __init__(self, env, rays):
        n, device = env.num_envs, env.device
        self.high = env.cfg.stage in ("stairs", "full")
        self.drills = None
        if env.cfg.stage in DURATIONS:
            self.drills = Drills(n, device, env.cfg.stage, env.cfg.training, env.cfg.push_scale,
                                 paired=env.cfg.scene.terrain.terrain_generator.repeat_lane)
        self.metrics = V3Metrics(n, device, env.cfg.stage, env.step_dt)
        self.command = torch.zeros(n, 5, device=device)
        self.plan = torch.zeros_like(self.command)
        self.filtered = torch.zeros(n, 19, device=device)
        self.correction = torch.zeros_like(self.filtered)
        self.phase = torch.zeros(n, 1, device=device)
        self.air = torch.zeros(n, 2, device=device)
        self.pushed = torch.zeros(n, device=device, dtype=torch.bool)
        self.side = torch.tensor([[1., -1.]], device=device)
        mass = env.scene["robot"].data.default_mass.to(device).unsqueeze(-1)
        self.mass = mass.sum(1)
        self.weights = mass / self.mass[:, None]
        self.ahead = ((rays[:, 0] > .10) & (rays[:, 0] <= .65) & (rays[:, 1].abs() < .25))
        self.ahead = self.ahead.nonzero().flatten()
        if not self.ahead.numel():
            raise ValueError("The terrain scanner has no forward rays.")

    def reset(self, ids, xy):
        for field in (self.command, self.plan, self.filtered, self.correction, self.phase, self.air, self.pushed):
            field[ids] = 0
        if self.drills:
            self.drills.reset(ids)
        self.metrics.reset(ids, xy)

    def push(self, env):
        if not self.drills or not env.cfg.push_scale or env.cfg.stand_only:
            return
        dv = self.drills.push(env.episode_length_buf * env.step_dt, env.step_dt)
        self.pushed.copy_(dv.abs().sum(1) > 0.)
        ids = self.pushed.nonzero().flatten()
        if ids.numel():
            robot = env.scene["robot"]
            velocity = robot.data.root_vel_w[ids].clone()
            velocity[:, :2] += dv[ids]
            robot.write_root_velocity_to_sim(velocity, env_ids=ids)

    def sense(self, env):
        data = env.scene["robot"].data
        yaw = yaw_quat(data.root_quat_w)
        forces = env.scene["contact"].data.net_forces_w[:, env.sensor_feet, 2]
        load = locomotion.support_fraction(forces)
        feet = data.body_pos_w[:, env.feet]
        pressure = (feet * load.unsqueeze(-1)).sum(1)
        # Bound discrete contact jumps at heel strike while tracking load transfer.
        pivot = feet.mean(1).lerp(pressure, locomotion.LOAD_BLEND)
        center = (data.body_com_pos_w * self.weights).sum(1)
        velocity = (data.body_com_lin_vel_w * self.weights).sum(1)
        center = quat_apply_inverse(yaw, center - pivot)[:, :2]
        velocity = quat_apply_inverse(yaw, velocity)[:, :2]
        clearance = feet[:, :, 2] - feet[:, :, 2].amin(1, keepdim=True)
        return center, velocity, load, forces > 12., clearance

    def target(self, env):
        data = env.scene["robot"].data
        root = data.root_pos_w - env.scene.env_origins
        xy = env.courses.target(root)
        z = env.courses.top_z - root[:, 2] + 1.
        return quat_apply_inverse(yaw_quat(data.root_quat_w), torch.cat([xy, z[:, None]], dim=1))

    def request(self, env):
        if env.cfg.stand_only:
            return torch.zeros_like(self.command)
        time = env.episode_length_buf * env.step_dt
        if self.drills:
            return self.drills.command(time)
        hits = env.scene["scan"].data.ray_hits_w[..., 2]
        ankle_z = env.scene["robot"].data.body_pos_w[:, env.feet, 2]
        rise = locomotion.upcoming_rise(hits[:, env.under_root], hits[:, self.ahead], ankle_z)
        return locomotion.command_from_plan(self.plan, self.target(env), rise,
                                            time, env.episodes.reached)

    def observe(self, env, command, sensed, planner=False):
        """152 V2.1 feature slots plus normalized commands, COM, load and feet."""
        center, velocity, load, contact, clearance = sensed
        data = env.scene["robot"].data
        scan = env.scene["scan"].data
        terrain = balance.terrain_features(scan.ray_hits_w[..., 2], scan.pos_w[:, 2], env.under_root)
        walk = locomotion.gait_amount(command)
        if planner:
            target = self.target(env)
            direction = target[:, :2] / target[:, :2].norm(dim=1, keepdim=True).clamp_min(1.)
            intent = torch.cat((direction, target[:, 2:3].clamp(-.6, .6)), 1)
        else:
            # The low-level actor is not given the global course destination.
            intent = torch.cat((walk, command[:, 1:2] * 5., command[:, 2:3]), 1)
        return torch.cat((
            data.root_lin_vel_b, data.root_ang_vel_b * .25, data.projected_gravity_b,
            intent, walk, walk * self.phase.sin(), walk * self.phase.cos(), contact.float(),
            data.joint_pos - data.default_joint_pos, .05 * (data.joint_vel - data.default_joint_vel),
            self.filtered, terrain, command * env.command_scale, center * 4., velocity, load, clearance * 5.,
        ), dim=1)

    def reward(self, env, motion, points, failed, power):
        data = env.scene["robot"].data
        local = quat_apply_inverse(yaw_quat(data.root_quat_w), motion.velocity)[:, :2]
        rate = data.root_ang_vel_w[:, 2]
        center, _, _, contact, clearance = self.sense(env)
        self.metrics.record(motion, env.episodes, self.command, local, rate, self.pushed)
        motor = locomotion.motor_reward(self.command, local, rate, motion, power, self.phase,
                                        clearance, center[:, 1])
        self.phase, self.air = locomotion.advance_phase(
            self.phase, self.air, contact, self.command[:, :1] > .005, env.step_dt)
        if self.drills:
            # No navigation or platform bonuses on command-following tasks.
            return motor * (~failed) - 6. * failed / env.step_dt
        if env.cfg.stage == "residual":
            return locomotion.residual_reward(motor, points, self.correction, failed, env.step_dt)
        if self.high:
            # A planner must move toward the goal rather than earn rewards
            # for issuing commands that are easy for its own motor to track.
            dx = motion.velocity[:, 0].clamp(-.4, .4)
            motor = .25 * motor + 2. * dx * (~env.episodes.reached)
        return motor * (~failed) + points / env.step_dt


class MotorJoints(mdp.JointPositionAction):
    """Apply the same joint mapping during motor training and planner inference."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.joints = [self._asset.find_joints([f"left_{j}", f"right_{j}"], preserve_order=True)[0]
                       for j in ("hip_pitch", "knee", "ankle", "hip_roll", "hip_yaw")]

    @torch.no_grad()
    def process_actions(self, actions):
        env = self._env
        state = env.motor
        command, sensed = state.request(env), state.sense(env)
        if env.cfg.stage == "residual" and not env.cfg.diagnostic:
            # Both policies see the same pre-action state, including the last
            # filtered *combined* action. Filter and apply joint limits once.
            base = env.walk_actor(state.observe(env, command, sensed))
            actions = combine_actions(base, actions)
            state.correction.copy_(actions - base.clamp(-2., 2.))
        self.drive(actions, command, sensed)

    def drive(self, actions, command, sensed):
        state = self._env.motor
        data = self._asset.data
        self._raw_actions.copy_(actions)
        state.command.copy_(command)
        state.filtered.lerp_(actions.clamp(-2., 2.), .22)
        center, velocity, load, _, _ = sensed
        hip, knee, ankle, roll, yaw, strength = locomotion.foot_targets(
            state.phase, command, center, velocity, load, state.side)
        target = self._offset.clone()
        for ids, change in zip(self.joints, (hip, knee, ankle, roll, yaw)):
            target[:, ids] += change
        ankles = self.joints[2]
        feedforward = locomotion.VELOCITY_FEEDFORWARD * command[:, :1]
        feedback = balance.ankle_correction(center[:, :1], velocity[:, :1] - feedforward, state.mass)
        shift = data.joint_pos[:, ankles] - target[:, ankles] + feedback
        target[:, ankles] += strength * shift.clamp(-.48, .48)
        target += state.filtered * self._scale * (.30 + .35 * locomotion.gait_amount(command))
        lo, hi = data.soft_joint_pos_limits.unbind(-1)
        self._processed_actions.copy_(target.clamp(lo, hi))


class Planner(ActionTerm):
    """Filter five planner outputs into commands for a frozen motor actor."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.motor = MotorJoints(cfg, env)
        self._raw = torch.zeros_like(env.motor.command)

    @property
    def action_dim(self):
        return HIGH_ACTIONS

    @property
    def raw_actions(self):
        return self._raw

    @property
    def processed_actions(self):
        return self._env.motor.command

    def reset(self, env_ids=None):
        self._raw[env_ids] = 0.
        self.motor.reset(env_ids)

    @torch.no_grad()
    def process_actions(self, actions):
        env = self._env
        state = env.motor
        self._raw.copy_(actions)
        state.plan.lerp_(actions.clamp(-3., 3.), .15)
        command, sensed = state.request(env), state.sense(env)
        if env.cfg.diagnostic:
            residual = torch.zeros_like(state.filtered)
        else:
            residual = env.low_actor(state.observe(env, command, sensed)).clamp(-3., 3.)
        self.motor.drive(residual, command, sensed)

    def apply_actions(self):
        self.motor.apply_actions()


def observe(env):
    state = env.motor
    command = state.command if state.high else state.request(env)
    return state.observe(env, command, state.sense(env), planner=state.high)


@configclass
class MotorPolicy(ObservationGroupCfg):
    state = ObservationTermCfg(func=observe)


def course_context(env):
    """Privileged critic inputs. The motor can still run without a course map."""
    goal = env.motor.target(env).clamp(-4., 4.) * .25
    remaining = (1. - env.episode_length_buf.float() / env.max_episode_length).clamp(0., 1.)
    flags = torch.stack((env.episodes.reached.float(), env.episodes.hold.clamp(0., 1.),
                         remaining, env.stages.level.float() / 5.), dim=1)
    return torch.cat((goal, flags), dim=1)


@configclass
class CourseContext(ObservationGroupCfg):
    goal = ObservationTermCfg(func=course_context)


@configclass
class ResidualObservations:
    policy = MotorPolicy()
    context = CourseContext()


def configure_v3(cfg, args):
    cfg.training = args.mode == "train"
    cfg.diagnostic = args.mode in ("check", "preview")
    cfg.scene.terrain.terrain_generator.stage = cfg.stage
    cfg.actions.joints.class_type = Planner if cfg.stage in ("stairs", "full") else MotorJoints
    if cfg.stage == "residual":
        cfg.observations = ResidualObservations()
    else:
        cfg.observations.policy = MotorPolicy()
    if args.push_scale is not None and (cfg.stage not in DURATIONS or cfg.stand_only):
        raise ValueError("--push_scale applies only to balance/walk drills; stand is always undisturbed.")
    cfg.push_scale = 1. if args.push_scale is None else args.push_scale
    if cfg.stand_only:
        cfg.episode_length_s = 30.
    else:
        cfg.episode_length_s = DURATIONS.get(cfg.stage, 45. if cfg.stage == "full" else 30.)
