"""Batched H1 minimal-model kinematics, in metres and radians.

The leg frame is fixed at the hip-pitch centre, before hip roll, with X
forward, Y left and Z up. Compensate pelvis attitude and yaw upstream.
The USD's lateral link from hip roll to hip pitch is outside this model.
"""

from functools import lru_cache
import math

import torch


# assets/H1/physics_minimal.usda: both legs have the same axes and lengths.
LINK = .4
KNEE_MAX = 2.05
ROLL_MAX = .43
ANKLE_MIN, ANKLE_MAX = -.87, .52
HIP_MIN, HIP_MAX = -3.14, 2.53


@lru_cache(maxsize=16)
def _sole_corners(device, dtype):
    # assets/H1/geometries.usd: box centre (.05, 0, -.05), half extents
    # (.14, .015, .012). Avoid a CPU-to-GPU transfer on each control tick.
    with torch.inference_mode(False):
        return torch.tensor(((.19, .015, -.062), (.19, -.015, -.062),
                             (-.09, .015, -.062), (-.09, -.015, -.062)),
                            device=device, dtype=dtype)


def sole_geometry(ankle_pos, quat_wxyz):
    """World-space sole corners [N,2,4,3], toe pair first, then heel.

    The origins [N,2,3] and orientations [N,2,4] are the link poses,
    not centres of mass. The two corners in each pair are +Y, then -Y.
    """
    corners = _sole_corners(ankle_pos.device, ankle_pos.dtype)
    # Apply q * v * q^-1. Scaling by norm squared also handles rounded poses.
    q = quat_wxyz.unsqueeze(-2)
    xyz = q[..., 1:]
    scale = 2. / q.square().sum(dim=-1, keepdim=True).clamp_min(1e-8)
    cross = torch.linalg.cross(xyz, corners.expand(*xyz.shape[:-2], 4, 3))
    rotated = corners + scale * (q[..., :1] * cross + torch.linalg.cross(xyz, cross))
    return ankle_pos.unsqueeze(-2) + rotated


def _ease(t):
    """Quintic smoothstep, with zero velocity and acceleration at both ends."""
    t = t.clamp(0., 1.)
    return t.square() * t * (10. + t * (-15. + 6. * t))


def swing_path(start, end, phase, clearance):
    """Interpolate [N,3] ankle targets at phase [N] using latched endpoints.

    Clearance [N] is measured above the higher endpoint. Start by lifting
    vertically, traverse with a short apex plateau, then descend vertically.
    """
    xy = torch.lerp(start[..., :2], end[..., :2], _ease((phase - .2) / .6).unsqueeze(-1))
    apex = torch.maximum(start[..., 2], end[..., 2]) + clearance.clamp_min(0.)
    rise = torch.lerp(start[..., 2], apex, _ease(phase / .43))
    z = torch.lerp(rise, end[..., 2], _ease((phase - .57) / .43))
    return torch.cat((xy, z.unsqueeze(-1)), dim=-1)


def leg_ik(x, y, drop, sole_pitch):
    """Return (hip pitch, knee, ankle pitch, hip roll), all [N,2].

    Inputs are ankle displacements from each pitch centre. Drop is positive
    downward. Positive sole pitch lowers the toe. Both knees bend forward.
    Project unreachable radii to the two-link workspace and clip joint limits.
    """
    drop = drop.clamp_min(0.)
    roll = torch.atan2(y, drop).clamp(-ROLL_MAX, ROLL_MAX)
    vertical = torch.hypot(y, drop)
    radius = torch.hypot(x, vertical)
    half_knee = torch.acos((radius / (2. * LINK)).clamp(math.cos(.5 * KNEE_MAX), 1.))
    hip = (-torch.atan2(x, vertical) - half_knee).clamp(HIP_MIN, HIP_MAX)
    knee = 2. * half_knee
    # Rx(roll) Ry(pitch) tilts the foot's longitudinal axis out of the
    # sagittal plane. Convert the desired elevation back to in-plane pitch.
    pitch = torch.asin((sole_pitch.sin() / roll.cos()).clamp(-1., 1.))
    ankle = (pitch - hip - knee).clamp(ANKLE_MIN, ANKLE_MAX)
    return hip, knee, ankle, roll


def leg_fk(hip_pitch, knee, ankle_pitch, hip_roll):
    """Forward counterpart of leg_ik, returning (x, y, drop, sole_pitch)."""
    shin = hip_pitch + knee
    x = -LINK * (hip_pitch.sin() + shin.sin())
    vertical = LINK * (hip_pitch.cos() + shin.cos())
    y, drop = vertical * hip_roll.sin(), vertical * hip_roll.cos()
    sole_pitch = torch.asin(((shin + ankle_pitch).sin() * hip_roll.cos()).clamp(-1., 1.))
    return x, y, drop, sole_pitch
