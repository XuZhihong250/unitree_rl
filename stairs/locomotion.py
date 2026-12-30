"""Tensor-only command, foot contact and gait logic for H1 V3. SI units throughout."""
import math

import torch

from .balance import KNEE, PERIOD_S, RAMP_S, SETTLE_S, SOLE

# Limit the reference motion during transfer. PPO tracks the full command.
LOAD_BLEND = .35
VELOCITY_FEEDFORWARD = .40


def support_fraction(forces):
    """Left and right vertical loads. With no reliable support, use a neutral pivot."""
    load = torch.where(forces > 12., forces, 0.)
    total = load.sum(1, keepdim=True)
    return torch.where(total > 0., load / total.clamp_min(1.), 0.5)


def upcoming_rise(ground, ahead, ankle_z):
    """Preserve clearance for the trailing foot when the pelvis crosses a riser."""
    low_sole = ankle_z.amin(1) - SOLE
    floor = torch.where(torch.isfinite(ground), torch.minimum(ground, low_sole), low_sole)
    highest = torch.where(torch.isfinite(ahead), ahead, -torch.inf).amax(1)
    return (highest - floor).clamp(0., .18)


def command_from_plan(raw, local_target, rise, time, arrived):
    """Bound the planner's corrections to a heading and obstacle-aware approach.

    Five outputs are speed, side speed, turn rate, swing clearance and landing
    offset. The same nominal command (zero corrections) teaches the motor.
    """
    dx, dy = local_target[:, :2].unbind(1)
    heading = torch.atan2(dy, dx.clamp_min(0.05))
    obstacle = rise.clamp(0., .18)
    vx, vy, turn, lift, placement = raw.tanh().unbind(1)
    ramp = ((time - SETTLE_S) / RAMP_S).clamp(0., 1.)
    # Allow the trailing foot to finish entering the platform. A short minimum
    # approach avoids getting stuck with just one foot inside the target.
    brake = ((dx - .22) / .95).clamp(.32, 1.)
    active = ramp * (~arrived)
    forward = (.30 - .48 * obstacle + .13 * vx).clamp(.09, .40) * brake
    lateral = (.075 * dy + .06 * vy).clamp(-.09, .09)
    yaw = (.75 * heading + .22 * turn).clamp(-.40, .40)
    clearance = (.032 + obstacle + .045 * lift).clamp(.015, .21)
    offset = (.015 * (obstacle > .02) + .045 * placement).clamp(-.045, .06)
    return torch.stack((forward * active, lateral * active, yaw * active,
                        clearance * (active > 0), offset * active), dim=1)


def gait_amount(command):
    return (command[:, :1] / .19).clamp(0., 1.)


def advance_phase(phase, airborne, contact, walking, dt):
    """Use a nominal clock, correct the timing on measured touchdown.

    With one leg in the air, never accelerate the other leg into swing. A
    bounded correction keeps a single spurious sensor reading from skipping
    a half-cycle. Left swings first, right second.
    """
    wave = torch.cat([phase.sin(), -phase.sin()], dim=1)
    touchdown = (airborne > .035) & contact
    correction = ((touchdown * wave).sum(1, keepdim=True) * .25).clamp(-.10, .10)
    delayed = ((wave < -.05) & (airborne > .06) & ~contact).any(1, keepdim=True)
    step = (2. * math.pi * dt / PERIOD_S) * torch.where(delayed, .55, 1.)
    phase = (phase + step + correction).remainder(2. * math.pi)
    return torch.where(walking, phase, 0.), torch.where(contact | ~walking, 0., airborne + dt)


def swing_flexion(height):
    """Symmetric two-link leg shortening relative to the nominal bent knee."""
    return 2. * torch.acos((math.cos(KNEE / 2.) - height.clamp(0., .21) / .8).clamp(-1., 1.)) - KNEE


def foot_targets(phase, command, center, velocity, load, side):
    """Return pitch, knee, ankle, roll, yaw and support gains [batch,2]."""
    walk = gait_amount(command)
    swing = (phase.sin() * side).clamp_min(0.) * walk
    stride = phase.cos() * side * walk
    vx, vy, yaw, clearance, bias = command.split(1, 1)
    error = velocity - torch.cat([VELOCITY_FEEDFORWARD * vx, vy], dim=1)
    # Bounded feedback on both axes in the robot heading frame.
    capture = (center + .24 * error).clamp(-.12, .12)
    landing = (capture[:, :1] - .01).clamp(-.09, .09)
    pitch = .70 * stride * (.01 + .11 * vx + bias / .8) - walk * landing
    # Gentle bend on flat ground. Include the extra shortening for risers.
    bend = .40 * swing_flexion(clearance)
    riser_bend = swing_flexion((clearance - .032).clamp_min(0.))
    flexion = swing * torch.maximum(bend, riser_bend * ((clearance - .05) / .025).clamp(0., 1.))
    # Shift weight toward the stance leg. Use measured load rather than the
    # nominal phase to decide how much the swing foot can correct placement.
    free = 1. - load
    roll = walk * (.11 * vy + .18 * capture[:, 1:2] * free
                   + .018 * (load[:, :1] - load[:, 1:]))
    roll = 1.75 * (roll - .09 * stride * vy)
    turn = -.13 * stride * yaw
    strength = (1. - .60 * swing * free).clamp(.4, 1.)
    return pitch - .5 * flexion, flexion, -pitch - .5 * flexion, roll, turn, strength


def residual_reward(motor, points, correction, failed, dt):
    """Balance tracking with route rewards during terrain fine-tuning.

    The manager integrates rates over dt. Keep the full fall cost, reduce
    the platform bonus from 10/s to 2/s and discourage needless deviations.
    """
    tracking = motor - 2. * correction.square().mean(dim=1)
    return torch.where(failed, -6. / dt, tracking + .2 * points / dt)


def motor_reward(command, velocity, yaw_rate, motion, power, phase, clearance, center_y):
    """Continuous rates for the motor objective. Never award idle time as walking."""
    speed_error = (velocity - command[:, :2]).square().sum(1)
    tracking = torch.exp(-speed_error / .035 - (yaw_rate - command[:, 2]).square() / .20)
    move = gait_amount(command).flatten()
    upright = motion.up.clamp(0., 1.) ** 6
    stationary = torch.exp(-12. * motion.velocity.square().sum(1) - .60 * motion.spin.square())
    support = motion.contact.any(1).float()
    both = motion.contact.all(1).float()
    swing = torch.cat([phase.sin(), -phase.sin()], dim=1).clamp_min(0.)
    expected = swing * command[:, 3:4]
    foot_error = (swing * (clearance - expected).abs()).sum(1)
    step = (swing * (~motion.contact)).sum(1)
    lateral = torch.exp(-80. * center_y.square())
    slip = (motion.slide * motion.contact).sum(1)
    along = (velocity[:, 0] / command[:, 0].clamp_min(.1)).clamp(-1., 1.)
    walking = 2.2 * tracking + .65 * along + .45 * step - 4. * foot_error
    stopping = 1.5 * tracking + 1.8 * stationary * (.5 + .5 * both)
    return (upright * support * (move * walking + (1. - move) * stopping + .3 * lateral)
            - .35 * slip - .00012 * power)
