"""
2D navigation: preferred velocity computation for ORCA.
"""

import math


def toward_goal(position, goal, speed, measured_velocity, kp, kd):
    """
    Preferred velocity toward the goal with PD feedback and saturation on the magnitude.
    v_pref = Kp * (goal - position) - Kd * measured_velocity
    """
    ex = goal[0] - position[0]
    ey = goal[1] - position[1]

    vx = kp * ex - kd * measured_velocity[0]
    vy = kp * ey - kd * measured_velocity[1]

    magnitude = math.hypot(vx, vy)
    if magnitude > speed:
        scale = speed / magnitude
        vx *= scale
        vy *= scale

    return (vx, vy)


def constant_speed_toward_goal(position, goal, speed, goal_tolerance=0.0):
    """
    Preferred velocity toward the goal with constant speed and saturation on the magnitude.
    Returns (0, 0) when the distance to the goal is <= goal_tolerance.
    """
    if speed < 0:
        raise ValueError('speed must be non-negative')
    if goal_tolerance < 0:
        raise ValueError('goal_tolerance must be non-negative')

    dx = goal[0] - position[0]
    dy = goal[1] - position[1]
    distance = math.hypot(dx, dy)

    if distance <= goal_tolerance or distance == 0.0:
        return (0.0, 0.0)

    return (speed * dx / distance, speed * dy / distance)
