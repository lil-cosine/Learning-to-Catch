"""Shared constants.

No Isaac Sim imports in this file, so behaviour-cloning training can run in any PyTorch environment.
If you change the image size you must re-collect demonstrations.
"""

IMG_H = 120      # 160x120 (4:3), a downsized version of a 640x480 camera
IMG_W = 160
IMG_C = 3

ACT_DIM = 4      # [vx, vy, vz, yaw_rate], all in [-1, 1]  (stick-style velocity command)
STATE_DIM = 14   # proprioceptive part of the actor observation (layout below)
PRIV_DIM = 5     # critic-only information (never shown to the actor)
OBS_DIM = STATE_DIM + IMG_C * IMG_H * IMG_W   # flat policy observation = [state | image(CHW, 0..1)]

# ---- grasp task (drone with arm): the flight part is IDENTICAL to the layout below, extras are appended at the end,
# so a trained flight policy can be widened without moving any existing input/output.
GRASP_ACT_DIM = ACT_DIM + 1        # [vx, vy, vz, yaw_rate, grip]   grip: -1 = open ... +1 = fully closed
GRASP_STATE_DIM = STATE_DIM + 2    # + previous grip command, + measured gripper closure (0 open ... 1 closed)
GRASP_PRIV_DIM = PRIV_DIM + 5      # + crab position relative to the gripper (3), crab lift height (1), grasped flag (1)
GRASP_OBS_DIM = GRASP_STATE_DIM + IMG_C * IMG_H * IMG_W

# ---- grasp task: where the gripper entries sit (the actor's grip output is a BINARY open/close decision)
GRIP_ACT_IDX = ACT_DIM             # the grip is the LAST action: index 4 of [vx, vy, vz, yaw_rate, grip]
GRIP_PREV_IDX = STATE_DIM          # state[14] = previous grip command (-1 open ... +1 closed)
GRIP_CLOSURE_IDX = STATE_DIM + 1   # state[15] = measured gripper closure (0 open ... 1 closed)

# State layout (what the ACTOR sees besides the image):
#   0:4    previous action (the last stick command that was applied)
#   4:7    linear velocity, body frame        (scaled /2)
#   7:10   angular velocity, body frame       (scaled /3)
#   10     roll  (rad)
#   11     pitch (rad)
#   12     sin(yaw)
#   13     cos(yaw)
#   14     previous grip command   (grasp task only)
#   15     measured gripper closure (grasp task only)
#
# Privileged layout (CRITIC only):
#   0:3    crab target position in the drone heading frame (scaled /5)
#   3      height above ground (scaled /5)
#   4      distance to target (scaled /5)
#   5:8    crab position relative to the gripper (grasp task only)
#   8      crab lift height / lift_target (grasp task only)
#   9      grasped flag (grasp task only)