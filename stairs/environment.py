"""Isaac Lab 2.3.2 adapter. Import after launching Isaac Sim."""

import math

import torch

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from isaaclab.managers import (
    EventTermCfg as Event, ObservationGroupCfg, ObservationTermCfg as Obs,
    RewardTermCfg as Reward, SceneEntityCfg, TerminationTermCfg as Done,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse, yaw_quat
from isaaclab_assets import H1_MINIMAL_CFG

from . import balance
from .stages import V4_STAGES
from .task import Courses, Curriculum, Episodes, Motion, fallen
from .terrain import CourseGenerator, TILE_SIZE


def contacts(env):
    return env.scene["contact"].data.net_forces_w[:, env.sensor_feet, 2] > 12.0


def movement(env):
    root = env.scene["robot"].data.root_pos_w - env.scene.env_origins
    walk = balance.walking_weight(env.episode_length_buf * env.step_dt,
                                  env.courses.top_x + 0.85 - root[:, 0], env.cfg.stand_only)
    if env.cfg.balance_preview or env.cfg.stand_only:
        return walk
    # After both feet plant on the goal, stop requesting repeated small steps.
    # Residual actions, physical balance, fall detection and scoring remain active.
    e = env.episodes
    return balance.finish_step(walk, e.reached, e.elapsed, e.arrival, env.step_dt)


def gait_phase(env):
    period = 0.9 if env.cfg.balance_preview else balance.PERIOD_S
    return (env.episode_length_buf * env.step_dt - balance.SETTLE_S) * (2 * math.pi / period)


class BalancedJoints(mdp.JointPositionAction):
    """PPO gives filtered joint offsets. A standing feedback loop acts on the ankles."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.filtered = torch.zeros_like(self.raw_actions)

        def pair(joint):
            names = [f"left_{joint}", f"right_{joint}"]
            return self._asset.find_joints(names, preserve_order=True)[0]

        self.hips, self.knees, self.ankles = pair("hip_pitch"), pair("knee"), pair("ankle")
        mass = self._asset.data.default_mass.to(env.device).unsqueeze(-1)
        self.mass = mass.sum(1)
        self.weights = mass / self.mass[:, None]

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self.filtered[env_ids] = 0.

    def process_actions(self, actions):
        self._raw_actions.copy_(actions)
        self.filtered.lerp_(actions.clamp(-2., 2.), 0.22)
        data = self._asset.data
        walk = movement(self._env)[:, None]
        preview = self._env.cfg.balance_preview
        residual = self.filtered * self._scale * (0.3 + (0.7 if preview else 0.35) * walk)
        target = self._offset.clone()
        yaw = yaw_quat(data.root_quat_w)
        center = (data.body_com_pos_w * self.weights).sum(1)
        velocity = (data.body_com_lin_vel_w * self.weights).sum(1)
        pivot = data.body_pos_w[:, self._env.feet].mean(1)
        x = quat_apply_inverse(yaw, center - pivot)[:, :1]
        vx = quat_apply_inverse(yaw, velocity)[:, :1]
        ankles = self.ankles
        if preview:
            strength = 1. - walk
        else:
            # Keep feedback during single support instead of switching it off at takeoff.
            vx = vx - 0.069 * walk
            hip, knee, ankle, strength = balance.leg_reference(gait_phase(self._env)[:, None], walk, x, vx)
            target[:, self.hips] += hip
            target[:, self.knees] += knee
            target[:, ankles] += ankle
        feedback = balance.ankle_correction(x, vx, self.mass)
        shift = data.joint_pos[:, ankles] - target[:, ankles] + feedback
        target[:, ankles] += strength * shift.clamp(-0.48, 0.48)
        target += residual
        lo, hi = data.soft_joint_pos_limits.unbind(-1)
        self._processed_actions.copy_(target.clamp(lo, hi))


def applied_offsets(env):
    return env.action_manager.get_term("joints").filtered


def goal_and_contacts(env):
    data = env.scene["robot"].data
    root = data.root_pos_w - env.scene.env_origins
    delta = env.courses.target(root)
    z = env.courses.top_z - root[:, 2] + 1.0
    local = quat_apply_inverse(yaw_quat(data.root_quat_w), torch.cat([delta, z[:, None]], dim=1))
    if not env.cfg.legacy:
        direction = local[:, :2] / local[:, :2].norm(dim=1, keepdim=True).clamp_min(1.)
        walk = movement(env)
        phase = gait_phase(env)
        command = torch.stack((walk, walk * phase.sin(), walk * phase.cos()), dim=1)
        return torch.cat([direction, local[:, 2:3].clamp(-0.6, 0.6), command, contacts(env).float()], dim=1)
    return torch.cat([local, contacts(env).float()], dim=1)


def heights(env):
    scan = env.scene["scan"].data
    if not env.cfg.legacy:
        return balance.terrain_features(scan.ray_hits_w[..., 2], scan.pos_w[:, 2], env.under_root)
    # Gaps next to the course are below the feet, including rays that miss the mesh.
    h = scan.ray_hits_w[..., 2] - scan.pos_w[:, 2:3] + 1.0
    return torch.where(torch.isfinite(h), h.clamp(-1., 1.), -1.)


def fall(env):
    robot = env.scene["robot"].data
    force = env.scene["contact"].data.net_forces_w_history[:, :, env.torso_id]
    hit = force.norm(dim=-1).amax(dim=1) > 5.
    ground = env.scene["scan"].data.ray_hits_w[:, env.under_root, 2]
    clearance = robot.root_pos_w[:, 2] - ground
    return fallen(-robot.projected_gravity_b[:, 2], hit, clearance)


def out_of_bounds(env):
    return env.courses.outside(env.scene["robot"].data.root_pos_w - env.scene.env_origins)


def climb(env):
    """RewardManager multiplies terms by dt, so convert discrete points to a rate."""
    robot = env.scene["robot"].data
    origin = env.scene.env_origins
    m = Motion(
        root=robot.root_pos_w - origin,
        feet=robot.body_pos_w[:, env.feet] - origin[:, None, :],
        contact=contacts(env),
        up=-robot.projected_gravity_b[:, 2],
        velocity=robot.root_lin_vel_w,
        spin=robot.root_ang_vel_w.norm(dim=1),
        slide=robot.body_lin_vel_w[:, env.feet, :2].norm(dim=-1),
    )
    power = (robot.applied_torque * robot.joint_vel).abs().sum(dim=1)
    fail = env.termination_manager.terminated
    points = env.episodes.update(env.courses, m, fail, power)
    if env.cfg.stage:
        return env.motor.reward(env, m, points, fail, power)
    # Shape the first steps, then brake as the robot enters the target zone.
    delta = env.courses.target(m.root)
    if not env.cfg.legacy:
        walk = movement(env)
        speed = 0.6 if env.cfg.balance_preview else 0.40
        desired = delta / delta.norm(dim=1, keepdim=True).clamp_min(0.25) * (speed * walk[:, None])
        tracking = torch.exp(-(desired - m.velocity[:, :2]).square().sum(1) / 0.09)
        # At the start and at the goal, reward progressively smaller velocities
        # even before the strict dual-contact hold criterion is attained.
        quiet = torch.exp(-4.0 * m.velocity.square().sum(1) - 0.4 * m.spin.square())
        posture = (m.up.clamp(0., 1.) ** 6) * (m.contact.any(1) & ~fail)
        stopping = (1. - walk) * quiet * (0.5 + 0.5 * m.contact.all(1).float())
        slip = (m.contact * m.slide).sum(dim=1)
        return (points / env.step_dt + posture * (2.0 * tracking + 1.5 * stopping)
                - 0.35 * slip - 0.00015 * power)
    desired = delta / delta.norm(dim=1, keepdim=True).clamp_min(0.75) * 0.85
    velocity_error = (desired - m.velocity[:, :2]).square().sum(dim=1)
    tracking = torch.exp(-velocity_error / 0.28)
    slip = (m.contact * m.slide).sum(dim=1)
    effort = power * 0.00015
    return points / env.step_dt + 1.8 * tracking * (~fail) - 0.3 * slip - effort


@configclass
class CourseCfg(TerrainGeneratorCfg):
    stage: str | None = None
    only_level: int | None = None
    repeat_lane: bool = False


@configclass
class Scene(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground", max_init_terrain_level=0, visual_material=None,
        terrain_generator=CourseCfg(
            class_type=CourseGenerator, seed=42, size=TILE_SIZE, num_rows=6, num_cols=12,
            sub_terrains={}, curriculum=True,
        ),
        physics_material=sim.RigidBodyMaterialCfg(
            static_friction=1., dynamic_friction=1., friction_combine_mode="multiply",
        ),
    )
    robot: ArticulationCfg = H1_MINIMAL_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    contact = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=4)
    scan = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/pelvis",
        mesh_prim_paths=["/World/ground"], ray_alignment="yaw",
        offset=RayCasterCfg.OffsetCfg(pos=(0.6, 0., 3.0)),
        pattern_cfg=patterns.GridPatternCfg(size=[2., 1.2], resolution=0.1, ordering="xy"),
    )
    sky = AssetBaseCfg(prim_path="/World/Sky", spawn=sim.DomeLightCfg(
        intensity=235., color=(0.70, 0.82, 1.0)))
    sun = AssetBaseCfg(prim_path="/World/Sun", spawn=sim.DistantLightCfg(intensity=625.),
                       init_state=AssetBaseCfg.InitialStateCfg(rot=(0.8924, 0.2391, -0.3696, 0.0990)))


@configclass
class Actions:
    joints = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[".*"], scale=0.45, use_default_offset=True,
    )


@configclass
class Observations:
    @configclass
    class Policy(ObservationGroupCfg):
        velocity = Obs(func=mdp.base_lin_vel)
        angular = Obs(func=mdp.base_ang_vel, scale=0.25)
        gravity = Obs(func=mdp.projected_gravity)
        goal_feet = Obs(func=goal_and_contacts)
        joints = Obs(func=mdp.joint_pos_rel)
        speeds = Obs(func=mdp.joint_vel_rel, scale=0.05)
        action = Obs(func=mdp.last_action)
        terrain = Obs(func=heights)

    policy = Policy()


@configclass
class Events:
    material = Event(func=mdp.randomize_rigid_body_material, mode="startup", params={
        "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
        "static_friction_range": (0.8, 1.15), "dynamic_friction_range": (0.65, 0.8),
        "restitution_range": (0., 0.), "num_buckets": 48,
    })
    root = Event(func=mdp.reset_root_state_uniform, mode="reset", params={
        "pose_range": {"x": (-0.15, 0.10), "y": (-0.24, 0.24), "yaw": (-0.16, 0.16)},
        "velocity_range": {},
    })
    joints = Event(func=mdp.reset_joints_by_scale, mode="reset", params={
        "position_range": (0.97, 1.03), "velocity_range": (0., 0.),
    })


@configclass
class Rewards:
    course = Reward(func=climb, weight=1.)
    tilt = Reward(func=mdp.flat_orientation_l2, weight=-1.2)
    wobble = Reward(func=mdp.ang_vel_xy_l2, weight=-0.04)
    limits = Reward(func=mdp.joint_pos_limits, weight=-1.)
    jitter = Reward(func=mdp.action_rate_l2, weight=-0.007)
    posture = Reward(func=mdp.joint_deviation_l1, weight=-0.07, params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_shoulder_.*", ".*_elbow", "torso"]),
    })


@configclass
class Terminations:
    fall = Done(func=fall)
    outside = Done(func=out_of_bounds)
    timeout = Done(func=mdp.time_out, time_out=True)


@configclass
class StairCfg(ManagerBasedRLEnvCfg):
    scene = Scene(num_envs=1024, env_spacing=5.0)
    observations = Observations()
    actions = Actions()
    rewards = Rewards()
    terminations = Terminations()
    events = Events()
    fixed_level: int | None = None
    stage: str | None = None
    training: bool = False
    diagnostic: bool = False
    push_scale: float = 0.
    legacy: bool = False
    balance_preview: bool = False
    stand_only: bool = False
    diagnose_goal: bool = False
    decimation = 4
    episode_length_s = 30.

    def __post_init__(self):
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        self.scene.scan.update_period = self.decimation * self.sim.dt
        self.scene.contact.update_period = self.sim.dt
        self.viewer.origin_type = "asset_root"
        self.viewer.asset_name = "robot"
        self.viewer.eye = (-2.6, -4.1, 1.7)
        self.viewer.lookat = (1.25, 0., 0.15)


def configure_balance(cfg):
    """V2 changes control and policy inputs. Leave V1 checkpoint evaluation untouched."""
    robot = cfg.scene.robot
    robot.init_state.pos = (0., 0., balance.SPAWN_Z)
    robot.init_state.joint_pos.update({
        ".*_hip_pitch": balance.HIP, ".*_knee": balance.KNEE, ".*_ankle": balance.ANKLE,
    })
    robot.actuators["legs"].stiffness = 400.
    robot.actuators["legs"].damping = 12.
    robot.actuators["feet"].stiffness = balance.ANKLE_KP
    robot.actuators["feet"].damping = 6.
    cfg.actions.joints.class_type = BalancedJoints
    cfg.actions.joints.scale = {
        ".*_hip_pitch": 0.32, ".*_knee": 0.45, ".*_ankle": 0.20,
        ".*_hip_roll": 0.18, ".*_hip_yaw": 0.14,
        ".*_shoulder_.*": 0.18, ".*_elbow": 0.16, "torso": 0.12,
    }
    cfg.observations.policy.action.func = applied_offsets
    cfg.scene.scan.pattern_cfg.resolution = 0.2


class StairEnv(ManagerBasedRLEnv):
    def load_managers(self):
        # ObservationManager probes terms on construction. Bind bodies first.
        names = ["left_ankle_link", "right_ankle_link"]
        self.feet = self.scene["robot"].find_bodies(names, preserve_order=True)[0]
        self.sensor_feet = self.scene["contact"].find_bodies(names, preserve_order=True)[0]
        self.torso_id = self.scene["contact"].find_bodies("torso_link")[0][0]
        rays = self.scene["scan"].ray_starts[0, :, :2]
        self.under_root = int(rays.norm(dim=1).argmin().item())
        terrain = self.cfg.scene.terrain.terrain_generator
        self.courses = Courses(terrain.seed, terrain.num_cols, self.num_envs, self.device, self.cfg.stage)
        self.episodes = Episodes(self.num_envs, self.device, self.step_dt, legacy=self.cfg.legacy,
                                 diagnose=self.cfg.diagnose_goal)
        if self.cfg.stage:
            from .curriculum import StageCurriculum
            from .motor import MotorState
            self.stages = StageCurriculum(self.num_envs, self.device, self.cfg.stage, self.cfg.fixed_level)
            if self.cfg.stage in V4_STAGES:
                from .v4_motor import V4Motor
                self.motor = V4Motor(self, rays)
            else:
                self.motor = MotorState(self, rays)
            self.command_scale = torch.tensor([2.5, 10., 2.5, 5., 15.], device=self.device)
        else:
            self.stages = Curriculum(self.num_envs, self.device, self.cfg.fixed_level)
        self._stepping = False
        super().load_managers()

    def step(self, action):
        # The base env reuses its extras dictionary, even on frames without a reset.
        self.extras.pop("log", None)
        self.extras.pop("finished", None)
        self._stepping = True
        try:
            if self.cfg.stage:
                self.motor.push(self)
            return super().step(action)
        finally:
            self._stepping = False

    def _reset_idx(self, env_ids):
        terrain = self.scene.terrain
        stats = None
        if self._stepping:
            stats = self.episodes.metrics(env_ids, terrain.terrain_levels,
                                          self.termination_manager.get_term("fall"),
                                          self.termination_manager.get_term("outside"))
            if self.cfg.stage:
                failed = (stats["fall"] + stats["outside"]) > 0
                stats.update(self.motor.metrics.metrics(env_ids, failed))
                if self.motor.drills:
                    stats["success"] = stats["final_success"]
                self.stages.update(env_ids, stats["final_success"])
            else:
                self.stages.update(env_ids, stats["success"])

        level = self.stages.level[env_ids]
        # GPU collision filtering isolates robots sharing static terrain. Give the
        # camera its own lane, so the featured robot is always visible in the GUI.
        cols = self.courses.cols
        generator = self.cfg.scene.terrain.terrain_generator
        if generator.repeat_lane:
            lane = cols - 1 - env_ids  # left-to-right viewed from behind
        elif generator.only_level is not None:
            lane = env_ids % cols
        elif self.sim.has_gui() and self.num_envs > 1:
            lane = torch.where(env_ids == 0, 0, torch.randint_like(env_ids, 1, cols))
        else:
            lane = torch.randint_like(env_ids, cols)
        terrain.terrain_levels[env_ids] = level
        terrain.terrain_types[env_ids] = lane
        terrain.env_origins[env_ids] = terrain.terrain_origins[level, lane]
        self.courses.assign(env_ids, level, torch.zeros_like(lane) if generator.repeat_lane else lane)
        super()._reset_idx(env_ids)
        spawn_x = self.scene["robot"].data.root_pos_w[env_ids, 0] - terrain.env_origins[env_ids, 0]
        self.episodes.reset(env_ids, spawn_x)
        if self.cfg.stage:
            xy = self.scene["robot"].data.root_pos_w[env_ids, :2] - terrain.env_origins[env_ids, :2]
            self.motor.reset(env_ids, xy)
        if stats is not None:
            self.extras["finished"] = (env_ids, stats)
            self.extras["log"].update({"Task/" + k: v for k, v in stats.items()})
