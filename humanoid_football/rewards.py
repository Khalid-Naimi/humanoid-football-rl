"""Points the robot earns or loses each step. Stages add more rules.

Stage 0: stay standing.   Stage 1: + walk to the ball.
Stage 2: + kick it toward the goal.   Stage 3: + score (big bonus).
"""
import numpy as np

GOAL_BONUS = 100.0
FALL_PENALTY = -10.0
OUT_PENALTY = -5.0     # ball or player left the pitch
KICK_SPEED_CAP = 6.0   # m/s; striker papers cap ball-speed reward near 6
SMOOTH_WEIGHT = 0.1    # action-rate penalty, used by all cited papers


def stand_reward(upright, pelvis_z, effort):
    """Alive bonus + upright body + good height - motor effort."""
    height = float(np.clip((pelvis_z - 0.5) / 0.45, 0.0, 1.0))
    return 0.5 + max(upright, 0.0) + 0.5 * height - 0.3 * effort


def approach_reward(prev_dist, dist, dt):
    """Points for getting closer to the ball (speed in m/s, clipped)."""
    return 2.0 * float(np.clip((prev_dist - dist) / dt, -1.0, 2.0))


def kick_reward(ball_vel, ball_pos, goal_pos):
    """Points for ball speed toward the goal (m/s, clipped)."""
    direction = np.asarray(goal_pos) - np.asarray(ball_pos)
    direction = direction / (np.linalg.norm(direction) + 1e-8)
    return 0.5 * float(np.clip(np.dot(ball_vel, direction), 0.0, KICK_SPEED_CAP))


def smoothness_penalty(action, last_action):
    """Cost of changing motor targets abruptly (smooth = real-robot friendly)."""
    diff = np.asarray(action) - np.asarray(last_action)
    return SMOOTH_WEIGHT * float(np.mean(diff ** 2))


def step_reward(stage, stand, approach, kick, smooth):
    """Add up the rules active in this stage."""
    total = stand - smooth
    if stage >= 1:
        total += approach
    if stage >= 2:
        total += kick
    return total
