"""Environments for the STAGED (multi-model) grasp pipeline.

    FLY DOWN  (flight actor)   spawn pose -> right above the crab. Ends at the FLIGHT ENV'S GOAL: the manipulator tip within
                               success_radius of the target point (the crab's xy, ~1 mm above the ground).
    GRAB      (learned actor)  starts at that goal (tip a few cm above the target, small xy error, still sinking). Makes small
                               xy corrections while flying slightly down, then closes the gripper. Ends when the crab is
                               GRABBED: crab xy = gripper xy (within grab_xy_tol), the tip down at crab level (grab_max_z) and
                               the gripper closed (grab_closure), held for hold_time_s.
    FLY UP    (scripted)       gripper stays closed, climb until the crab is lift_target above the ground and held.

Two environments, same observation / action layout as GraspEnv (every actor sees the same inputs):

PipelineEnv       the FULL task. Starts like env.py (0.5 m above the crab) and ends at the grasp env's goal (crab lifted
                  lift_target and held). Exposes stage_signals() for the stage machine (stages.py).
GraspStageEnv     ONLY the grab stage, with its OWN reward and success (it is no longer the lift task with a shorter horizon):
                    start    tip 2-6 cm above the target point, <= 4 cm off in xy, small residual velocity ("direct"), or the
                             normal full-task spawn ("full": the demo collector lets the flight actor fly down and hands the
                             sticks to the pilot at the goal)
                    reward   progress of the tip toward the target + progress of the xy error + a potential-based gripper term
                             that pays for closing only when the tip is on the target; small time / smoothness costs
                    success  grabbed (see above) held for hold_time_s
                    failure  crash, drifting more than leave_dist from the target (direct mode), time limit

IMPORTANT: import this only AFTER AppLauncher has started the app.
"""
from __future__ import annotations

import math
import os

import torch

from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_conjugate, quat_from_euler_xyz

from drone_crab.env import _DECIMATION, _SIM_DT
from drone_crab.grasp_env import GRASP_FPV_CAMERA_PRIM, GraspEnv, GraspEnvCfg  # noqa: F401  (re-exported)


# ======================================================================================================================
# Full task
# ======================================================================================================================
@configclass
class PipelineEnvCfg(GraspEnvCfg):
    # Longer window than the single-stage env: fly down + grab + fly up (+ a retry or two).
    max_episode_steps: int = 1500
    episode_length_s = (max_episode_steps - 0.5) * _SIM_DT * _DECIMATION

    # start exactly like env.py (DroneCrabEnvCfg), not like GraspEnvCfg (which uses a wider xy range)
    spawn_xy_range: float = 0.015
    spawn_z_range: tuple = (0.5, 0.5)

    # ---- what "grabbed" means (privileged check, used by the grab stage's success and by the stage machine)
    # crab x,y = gripper x,y  AND  the tip is down at crab level  AND  the gripper is closed.
    # CALIBRATE in --practice mode: put the gripper around the crab, close it, and read xy error / tip height / closure.
    grab_xy_tol: float = 0.03        # |crab xy - tip xy| below this (m)
    grab_max_z: float = 0.04         # tip height above the target point below this (m): the tip must be down at the crab
    grab_closure: float = 0.5        # closure fraction that counts as "closed" (a crab between the fingers may stop them early)
    held_xy_tol: float = 0.06        # while LIFTING the crab hangs in the fingers: looser xy tolerance for "still held"

    # ---- stage switching (read by stages.StageMachine; the scripts can override them on the command line)
    handoff_dist: float = 0.1        # FLY DOWN -> GRAB when |tip - target| < this. 0 = the flight env's goal (success_radius)
    handoff_time_s: float = 0.05     # ... for this long
    leave_dist: float = 0.20         # GRAB -> FLY DOWN when |tip - target| > this (m) ...
    leave_time_s: float = 0.50       # ... for this long
    secure_time_s: float = 0.30      # GRAB -> FLY UP when "grabbed" has held for this long
    lost_time_s: float = 0.40        # FLY UP -> GRAB when the crab is no longer held (or not rising with the drone) for this long
    grasp_timeout_s: float = 6.0     # GRAB -> FLY DOWN after this long without a secure grab (start over)
    verify_climb: float = 0.05       # FLY UP slip check: once the tip has risen this far (m) ...
    verify_ratio: float = 0.5        # ... the crab must have risen at least this fraction of it, else it slipped out
    # ---- scripted FLY UP stage
    lift_vz: float = 0.35            # climb stick command (x max_vel_z = 1.5 m/s -> ~0.5 m/s)
    lift_ramp_s: float = 0.5         # ramp the climb command up over this long (avoids snatching the crab out of the fingers)


class PipelineEnv(GraspEnv):
    """Full task: env.py start, ends at the grasp env's goal (crab lifted lift_target and held)."""

    cfg: PipelineEnvCfg

    def __init__(self, cfg: PipelineEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        n, dev = self.num_envs, self.device
        self.goal_dist = torch.ones(n, device=dev)          # |tip - target point|: the flight env's own goal metric
        self.xy_err = torch.ones(n, device=dev)             # |crab xy - tip xy|
        self.tip_h = torch.ones(n, device=dev)              # tip height above the target point
        self.grabbed = torch.zeros(n, dtype=torch.bool, device=dev)   # crab xy = tip xy, tip down, gripper closed
        self.held = torch.zeros(n, dtype=torch.bool, device=dev)      # crab in the closed gripper (any height)

    def _update_grasp_state(self):
        super()._update_grasp_state()
        c = self.cfg
        tip, tgt = self._grip_pos, self._target_w           # _target_w: the crab's xy, ground level (updated in _get_dones)
        self.goal_dist = torch.linalg.norm(tgt - tip, dim=1)
        self.xy_err = torch.linalg.norm(tgt[:, :2] - tip[:, :2], dim=1)
        self.tip_h = tip[:, 2] - tgt[:, 2]
        self.grabbed = (self._closure_v > c.grab_closure) & (self.xy_err < c.grab_xy_tol) & (self.tip_h < c.grab_max_z)
        self.held = self.grasp_buf & (self.xy_err < c.held_xy_tol)

    def stage_signals(self) -> dict:
        """Privileged per-env signals for the stage machine. Valid right after env.step() for every env that did NOT just
        terminate (for a terminated env they describe its last step, before the automatic reset)."""
        return {
            "goal_dist": self.goal_dist,            # tip -> target point (m): the fly-down goal
            "xy_err": self.xy_err,
            "tip_h": self.tip_h,
            "tip_z": self._grip_pos[:, 2] - self._terrain.env_origins[:, 2],   # tip height above the ground (m)
            "closure": self._closure_v,             # 0 open ... 1 closed
            "grabbed": self.grabbed,                # the grab condition (needs the tip down at the crab)
            "held": self.held,                      # crab in the closed gripper, at any height (used while lifting)
            "lift": self.crab_lift,                 # crab height above where it stood (m)
            "dist": self._grip_dist,                # tip -> crab ROOT distance (m)
            "speed": torch.linalg.norm(self._robot.data.root_lin_vel_w, dim=1),
        }


# ======================================================================================================================
# Grab stage only
# ======================================================================================================================
@configclass
class GraspStageEnvCfg(PipelineEnvCfg):
    max_episode_steps: int = 150
    episode_length_s = (max_episode_steps - 0.5) * _SIM_DT * _DECIMATION

    # "direct": spawn at a hand-off pose.   "full": spawn like PipelineEnv (the fly-down is flown first).
    start_mode: str = "direct"
    # Hand-off pose = just inside the flight goal. Heights are of the TIP above the target point (which sits ~1 mm above the
    # ground); offsets are xy errors. After the real hand-off (play_pipeline prints it) match these to what you see.
    start_height_range: tuple = (0.1, 0.05)
    start_xy_range: float = 0.08                          # tip xy error, radius of a disk (m)
    start_vel_xy: float = 0.10                            # residual horizontal speed (m/s)
    start_vel_z: tuple = (-0.3, 0.0)                      # residual vertical speed (m/s): still sinking, never rising

    hold_time_s: float = 0.3                              # "grabbed" must hold this long for success

    # ---- reward (own reward, see GraspStageEnv._get_rewards)
    goal_progress_scale: float = 40.0                     # per metre the tip gets closer to the target point
    xy_progress_scale: float = 40.0                       # per metre the xy error shrinks
    grab_zone_near: float = 0.03                          # (training log only: "zone" / "near" columns of train_rl.py)
    grab_zone_far: float = 0.08
    # ---- closing reward. Closing is rewarded ONLY at the grab pose, and success needs the claw to have been OPEN on arrival, so
    # "close at once, then fly down and touch the crab" earns nothing (see GraspStageEnv._update_grasp_state / _get_rewards).
    # The grab pose is "ready" = ready_xy * ready_z, each fading from 1 (inside grab_xy_tol / below grab_max_z) to 0.
    ready_xy_far: float = 0.06                            # ready_xy is 0 at this xy error (m)
    ready_z_margin: float = 0.02                          # ready_z is 0 this far (m) above grab_max_z
    close_reward_scale: float = 4.0                       # closing 0 -> 1 while ready pays this; OPENING while ready costs the same
    early_close_penalty: float = 0.1                      # per step: x closure x (1 - ready), i.e. the claw is closed away from the pose
    require_open_arrival: bool = True                     # success only counts if the pose was reached with the claw open ...
    open_closure: float = 0.2                             # ... "open" = closure below this
    time_ramp_steps: int = 150                            # the time-cost ramp runs over this many steps of the GRAB stage
    success_bonus: float = 20.0
    crash_penalty: float = 10.0                           # keep > timeout_penalty
    timeout_penalty: float = 5.0
    # drift = failure: |tip - target| > leave_dist (inherited, 0.20 m) ends the episode; only in start_mode "direct"


class GraspStageEnv(PipelineEnv):
    cfg: GraspStageEnvCfg

    def __init__(self, cfg: GraspStageEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        n, dev = self.num_envs, self.device
        self.drift_buf = torch.zeros(n, dtype=torch.bool, device=dev)
        self._grab_count = torch.zeros(n, dtype=torch.long, device=dev)
        self.ready = torch.zeros(n, device=dev)                            # 0..1: how much the tip is at the grab pose
        self._armed = torch.zeros(n, dtype=torch.bool, device=dev)         # the grab pose was reached with the claw OPEN
        self._prev_closure = torch.zeros(n, device=dev)
        self._prev_goal = -torch.ones(n, device=dev)       # previous |tip - target| (-1 = none yet)
        self._prev_xy = -torch.ones(n, device=dev)
        self._stage_t = torch.zeros(n, dtype=torch.long, device=dev)       # steps since the grab stage began
        self._entered = torch.zeros(n, dtype=torch.bool, device=dev)       # "full" start: the tip has reached the flight goal
        self._tip_b = self._measure_tip_b()                 # tip position in the drone BODY frame (x fwd, y left, z up)

    # ------------------------------------------------------------------ geometry
    def _measure_tip_b(self) -> torch.Tensor:
        """Where the manipulator tip hangs relative to the drone body, level attitude. Used to place the drone so that the
        TIP (not the body) starts at the wanted point. Override with DRONE_TIP_B="x,y,z" if it is wrong."""
        override = os.environ.get("DRONE_TIP_B", "")
        if override:
            v = torch.tensor([float(x) for x in override.split(",")], dtype=torch.float32, device=self.device)
            print(f"[GraspStageEnv] tip in body frame (DRONE_TIP_B): {v.tolist()}")
            return v
        try:
            d = self._robot.data
            rel = quat_apply(quat_conjugate(d.root_quat_w[:1]), self._tip_pos()[:1] - d.root_pos_w[:1])[0]
            if (not bool(torch.isfinite(rel).all())) or float(rel[2]) > -0.01:
                raise ValueError(f"implausible tip offset {rel.tolist()} (the tip should hang below the body)")
            print(f"[GraspStageEnv] tip in body frame: x {rel[0]:+.3f} y {rel[1]:+.3f} z {rel[2]:+.3f} m")
            return rel.clone().to(self.device)
        except Exception as exc:  # noqa: BLE001
            guess = torch.tensor([0.0, 0.0, -0.25], dtype=torch.float32, device=self.device)
            print(f"[GraspStageEnv] WARNING: could not measure the tip offset ({exc}); assuming {guess.tolist()}. "
                  f"Set DRONE_TIP_B=x,y,z (test_env prints it as tip_forward / tip_below_body).")
            return guess

    # ------------------------------------------------------------------ success = grabbed and held
    def _update_grasp_state(self):
        super()._update_grasp_state()
        c = self.cfg
        # "ready" = the tip is at the grab pose (centred over the crab AND down at crab level), fading in over a margin
        ready_xy = ((c.ready_xy_far - self.xy_err) / max(c.ready_xy_far - c.grab_xy_tol, 1e-3)).clamp(0.0, 1.0)
        ready_z = ((c.grab_max_z + c.ready_z_margin - self.tip_h) / max(c.ready_z_margin, 1e-3)).clamp(0.0, 1.0)
        self.ready = ready_xy * ready_z
        # Latch: the grab pose was reached while the claw was OPEN. A claw that is already closed on arrival (it was closed
        # up high and flown down onto the crab) never arms, so it cannot succeed: it has to open and close AT the pose.
        at_pose = (self.xy_err < c.grab_xy_tol) & (self.tip_h < c.grab_max_z)
        self._armed = self._armed | (at_pose & (self._closure_v < c.open_closure))
        if c.require_open_arrival:
            self.grabbed = self.grabbed & self._armed
        # GraspEnv._get_dones turns _hold_count into `success`. Here "holding" means GRABBED (crab xy = tip xy, tip down,
        # gripper closed, closed AT the pose), not "crab lifted": the lift is the next stage's job.
        self._grab_count = torch.where(self.grabbed, self._grab_count + 1, torch.zeros_like(self._grab_count))
        self._hold_count = self._grab_count.clone()

    def _get_dones(self):
        _, time_out = super()._get_dones()
        drift = torch.zeros_like(self.success_buf)
        if self.cfg.start_mode == "direct":
            drift = (self.goal_dist > self.cfg.leave_dist) & ~self.success_buf & ~self.crash_buf
        self.drift_buf = drift
        self.crash_buf = self.crash_buf | drift                      # a drift ends the episode and is penalised like a crash
        self.timeout_buf = time_out & ~self.success_buf & ~self.crash_buf
        return self.success_buf | self.crash_buf, time_out

    # ------------------------------------------------------------------ reward
    def _get_rewards(self) -> torch.Tensor:
        c = self.cfg
        d = self._robot.data

        # fly slightly down onto the target point, and centre over the crab (both measured exactly like the flight goal)
        prog = torch.where(self._prev_goal < 0, torch.zeros_like(self.goal_dist), self._prev_goal - self.goal_dist)
        self._prev_goal = self.goal_dist.clone()
        xy_prog = torch.where(self._prev_xy < 0, torch.zeros_like(self.xy_err), self._prev_xy - self.xy_err)
        self._prev_xy = self.xy_err.clone()

        # gripper. A potential on the tip's distance is PATH-INDEPENDENT (closing first and descending closed earns the same
        # total as descending first, and discounting even prefers the early reward), and starts 2-7 cm from the target were
        # already inside its zone. So instead:
        #   close_r  the closing MOTION pays only while the tip is at the grab pose (ready); opening there costs the same, so
        #            open/close cycles at the pose net zero. Closing anywhere else pays nothing.
        #   early_r  every step the claw is closed while NOT ready costs a little, so "close at once, then fly down" bleeds
        #            reward the whole way and, with the open-arrival latch, can never reach success.
        d_closure = self._closure_v - self._prev_closure
        self._prev_closure = self._closure_v.clone()
        close_r = c.close_reward_scale * self.ready * d_closure
        early_r = -c.early_close_penalty * self._closure_v * (1.0 - self.ready)
        grip_r = close_r + early_r

        action_rate = torch.sum(torch.square(self._actions - self._prev_actions), dim=1) \
            + torch.square(self._grip_cmd - self._prev_grip).squeeze(-1)
        ang_vel = torch.sum(torch.square(d.root_ang_vel_b), dim=1).clamp(max=100.0)
        # Time cost: ramps over time_ramp_steps counted from the START OF THE GRAB STAGE. In "direct" mode that is the episode
        # start; in "full" mode (fly-down first) it is the moment the tip reaches the flight goal. So a demo recorded after a
        # flown approach gets exactly the rewards it would get in a direct-start training episode (SILfD compares them).
        if c.start_mode == "direct":
            in_stage = torch.ones_like(self._entered)
        else:
            self._entered = self._entered | (self.goal_dist < (c.handoff_dist if c.handoff_dist > 0 else c.success_radius))
            in_stage = self._entered
        self._stage_t = torch.where(in_stage, self._stage_t + 1, torch.zeros_like(self._stage_t))
        t_frac = (self._stage_t.float() / c.time_ramp_steps).clamp(max=1.0)
        timeout_r = c.timeout_penalty * self.timeout_buf.float()

        visible, _, _, _ = self._detect_crab()                       # kept for the training log (the crab may leave the view)
        self.crab_visible_buf = visible

        return (
            c.goal_progress_scale * prog
            + c.xy_progress_scale * xy_prog
            + grip_r
            - c.time_penalty * (1.0 + c.time_ramp * t_frac)
            - c.action_rate_scale * action_rate
            - c.ang_vel_scale * ang_vel
            + c.success_bonus * self.success_buf.float()
            - c.crash_penalty * self.crash_buf.float()
            - timeout_r
        )

    # ------------------------------------------------------------------ reset
    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)                                   # full-task reset: drone 0.5 m up, crab at its origin
        ids = self._all_ids if (env_ids is None or len(env_ids) == self.num_envs) else env_ids
        self._grab_count[ids] = 0
        self._armed[ids] = False
        self._prev_closure[ids] = 0.0
        self._prev_goal[ids] = -1.0
        self._prev_xy[ids] = -1.0
        self._stage_t[ids] = 0
        self._entered[ids] = False
        if self.cfg.start_mode != "direct":
            return

        n, dev, c = len(ids), self.device, self.cfg
        tgt = self._target_w[ids]                                     # crab xy, target height (set by the base reset)
        h = c.start_height_range[0] + torch.rand(n, device=dev) * (c.start_height_range[1] - c.start_height_range[0])
        rho = c.start_xy_range * torch.sqrt(torch.rand(n, device=dev))
        phi = torch.rand(n, device=dev) * 2.0 * math.pi
        tip_xy = tgt[:, :2] + torch.stack([rho * torch.cos(phi), rho * torch.sin(phi)], dim=-1)
        tip_z = tgt[:, 2] + h
        yaw = (torch.rand(n, device=dev) * 2.0 - 1.0) * math.pi

        # place the BODY so that the TIP lands on the wanted point:  body = tip - Rz(yaw) @ tip_in_body
        tb = self._tip_b
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        body_xy = tip_xy - torch.stack([cy * tb[0] - sy * tb[1], sy * tb[0] + cy * tb[1]], dim=-1)
        body_z = tip_z - tb[2]

        state = self._robot.data.default_root_state[ids].clone()
        state[:, 0:2] = body_xy
        state[:, 2] = body_z
        state[:, 3:7] = quat_from_euler_xyz(torch.zeros(n, device=dev), torch.zeros(n, device=dev), yaw)
        state[:, 7:] = 0.0
        state[:, 7:9] = (torch.rand(n, 2, device=dev) * 2.0 - 1.0) * c.start_vel_xy
        state[:, 9] = c.start_vel_z[0] + torch.rand(n, device=dev) * (c.start_vel_z[1] - c.start_vel_z[0])
        self._robot.write_root_pose_to_sim(state[:, :7], ids)
        self._robot.write_root_velocity_to_sim(state[:, 7:], ids)