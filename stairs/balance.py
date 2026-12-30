"""Free-base balance helpers shared by the simulator and CPU tests."""

import math

import torch

SETTLE_S = 1.4
RAMP_S = 0.8
PERIOD_S = 0.46
ANKLE_KP = 120.0
SOLE = 0.062  # H1 minimal collision box centre -0.05, half-height 0.012 m
HIP, KNEE = -0.01, 0.14
ANKLE = -HIP - KNEE
SPAWN_Z = 0.1742 + 0.4 * (math.cos(HIP) + math.cos(HIP + KNEE)) + SOLE + 0.008


def walking_weight(time_s, remaining, stand_only=False):
    """Start on a timer, brake in the goal. Never wait for an RL success to start walking."""
    if stand_only:
        return torch.zeros_like(time_s)
    start = ((time_s - SETTLE_S) / RAMP_S).clamp(0., 1.)
    brake = ((remaining - 0.16) / 0.65).clamp(0., 1.)
    return start * brake


def finish_step(walk, reached, elapsed, arrival, dt):
    """Finish the current control tick after landing, then command standing."""
    fraction = ((elapsed - arrival) / dt).clamp(0., 1.)
    return torch.where(reached, walk * (1. - fraction), walk)


def ankle_correction(offset_x, velocity_x, mass):
    """Sagittal COM feedback, tuned in simulation for two support feet.

    Convert the requested moment about the ankle into a position offset
    through the implicit drive. Keep the moment arm inside the sole.
    """
    arm = (4.0 * offset_x + 1.4 * velocity_x).clamp(-0.05, 0.145)
    return (0.5 * 9.81 / ANKLE_KP) * mass * arm


def leg_reference(phase, walk, offset_x, velocity_x):
    """Alternate swing legs. All inputs are [batch, 1], outputs are [batch, 2]."""
    wave = torch.cat((phase, phase + math.pi), dim=1)
    swing = wave.sin().clamp_min(0.) * walk
    lift = 0.20 * swing
    pitch = 0.022 * wave.cos() * walk
    # Place the feet further forward when the COM gets ahead of them.
    pitch -= (offset_x + 0.30 * velocity_x - 0.01).clamp(-0.24, 0.24) * walk
    # The three pitch offsets sum to zero to keep the nominal sole level.
    return pitch - 0.5 * lift, lift, -pitch - 0.5 * lift, 1. - 0.6 * swing


def terrain_features(hits, root_z, under_root):
    """Keep one clearance scalar and a relative map. Flat ground stays flat when crouching."""
    ground = hits[:, under_root:under_root + 1]
    clearance = (root_z[:, None] - ground - 1.).clamp(-1., 1.)
    relative = hits - ground
    relative = torch.where(torch.isfinite(relative), relative.clamp(-0.6, 0.6), -0.6)
    return torch.cat([clearance.nan_to_num(), relative], dim=1)


def hold_checks(up, speed, spin, contact, slide):
    return {
        "upright": up > 0.96, "slow": speed < 0.20, "low_spin": spin < 0.55,
        "both_feet": contact.all(1), "low_slide": slide.amax(1) < 0.14,
    }
