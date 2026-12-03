"""Stage logic for the staged grasp pipeline. Pure torch: no Isaac Sim imports.

    FLY DOWN --(|tip - target| < handoff_dist: the flight env's goal)---------------------------> GRAB
    GRAB     --(GRABBED = crab xy = gripper xy, tip down at the crab, gripper closed; held)--------> FLY UP
    GRAB     --(|tip - target| > leave_dist for a while, or grasp_timeout_s)-----------------------> FLY DOWN  (start over)
    FLY UP   --(crab no longer held, or not rising with the drone)-------------------------------> GRAB      (re-grab)

(internally the stages are called APPROACH, GRASP, LIFT.)

Every switch needs its condition to hold for several CONSECUTIVE steps (hysteresis), and a switch clears all counters, so a
single noisy step cannot flip the stage back and forth. The signals come from the simulator (PipelineEnv.stage_signals()),
i.e. they are privileged: fine for training and evaluation in the sim, but a real drone needs its own detector for
"at the goal" and "crab grabbed" (the grab-stage demos contain the same quantities, so a classifier can be trained on them).
"""
from __future__ import annotations

import torch

APPROACH, GRASP, LIFT = 0, 1, 2
STAGE_NAMES = ("approach", "grasp", "lift")


class StageMachine:
    def __init__(self, num_envs: int, device, step_dt: float, cfg, **override):
        """cfg: any object with the PipelineEnvCfg stage fields. override: same names, None = keep the cfg value."""
        def g(name):
            v = override.get(name)
            return float(getattr(cfg, name) if v is None else v)

        def steps(seconds):
            return max(1, int(round(seconds / step_dt)))

        hd = g("handoff_dist")
        self.handoff_dist = hd if hd > 0 else float(cfg.success_radius)     # 0 = the flight env's own goal radius
        self.leave_dist = g("leave_dist")
        self.verify_climb, self.verify_ratio = g("verify_climb"), g("verify_ratio")
        self.handoff_steps = steps(g("handoff_time_s"))
        self.leave_steps = steps(g("leave_time_s"))
        self.secure_steps = steps(g("secure_time_s"))
        self.lost_steps = steps(g("lost_time_s"))
        self.grasp_timeout_steps = steps(g("grasp_timeout_s"))

        z = lambda: torch.zeros(num_envs, dtype=torch.long, device=device)  # noqa: E731
        self.stage = z()
        self.dwell = z()          # steps spent in the current stage
        self.retries = z()        # how often this episode had to start a stage over
        self._ca, self._cs, self._cf, self._cl = z(), z(), z(), z()   # consecutive-step counters of the four switches
        self._z0 = torch.zeros(num_envs, device=device)               # tip height when the FLY UP stage began

    # ------------------------------------------------------------------
    def _clear(self, mask: torch.Tensor):
        self.dwell = torch.where(mask, torch.zeros_like(self.dwell), self.dwell)
        for name in ("_ca", "_cs", "_cf", "_cl"):
            c = getattr(self, name)
            setattr(self, name, torch.where(mask, torch.zeros_like(c), c))

    def reset(self, mask: torch.Tensor, stage: int = APPROACH):
        """New episode for the envs in mask (bool [N])."""
        self.stage = torch.where(mask, torch.full_like(self.stage, stage), self.stage)
        self.retries = torch.where(mask, torch.zeros_like(self.retries), self.retries)
        self._z0 = torch.where(mask, torch.zeros_like(self._z0), self._z0)
        self._clear(mask)

    def update(self, sig: dict, active: torch.Tensor | None = None) -> dict:
        """Advance every env by one step. sig = PipelineEnv.stage_signals(); active = bool [N] (False = ignore this env,
        e.g. it just terminated). Returns bool masks of the switches that happened."""
        zero = torch.zeros_like(self.stage)
        act = torch.ones_like(self.stage, dtype=torch.bool) if active is None else active
        s = self.stage
        self.dwell = torch.where(act, self.dwell + 1, self.dwell)

        # FLY DOWN -> GRAB: the tip reached the flight goal
        in_a = (s == APPROACH) & act
        self._ca = torch.where(in_a & (sig["goal_dist"] < self.handoff_dist), self._ca + 1, zero)
        to_grasp = in_a & (self._ca >= self.handoff_steps)

        # GRAB -> FLY UP (grabbed and held)   /   GRAB -> FLY DOWN (lost the crab, or took too long)
        in_g = (s == GRASP) & act
        self._cs = torch.where(in_g & sig["grabbed"], self._cs + 1, zero)
        to_lift = in_g & (self._cs >= self.secure_steps)
        self._cf = torch.where(in_g & (sig["goal_dist"] > self.leave_dist), self._cf + 1, zero)
        to_app = in_g & ~to_lift & ((self._cf >= self.leave_steps) | (self.dwell >= self.grasp_timeout_steps))

        # FLY UP -> GRAB: the crab left the gripper, or it is not rising with the drone (it slipped out of the fingers)
        in_l = (s == LIFT) & act
        climbed = sig["tip_z"] - self._z0
        slipped = (climbed > self.verify_climb) & (sig["lift"] < self.verify_ratio * climbed)
        self._cl = torch.where(in_l & (~sig["held"] | slipped), self._cl + 1, zero)
        to_regrasp = in_l & (self._cl >= self.lost_steps)

        new = s.clone()
        new[to_grasp] = GRASP
        new[to_lift] = LIFT
        new[to_app] = APPROACH
        new[to_regrasp] = GRASP
        moved = new != s
        self._z0 = torch.where(to_lift, sig["tip_z"], self._z0)
        self.retries = self.retries + (to_app | to_regrasp).long()
        self.stage = new
        self._clear(moved)
        return {"to_grasp": to_grasp, "to_lift": to_lift, "to_approach": to_app, "to_regrasp": to_regrasp}


class ScriptedLift:
    """FLY UP stage without a network: gripper held closed, climb straight up with a ramped stick command.

    Returns actions in the grasp layout [vx, vy, vz, yaw_rate, grip]. The velocity loop of the drone holds x/y still, and
    its integral terms (ki_z) compensate the weight of the crab."""

    def __init__(self, vz: float, ramp_steps: int):
        self.vz = float(vz)
        self.ramp_steps = max(1, int(ramp_steps))

    def act(self, dwell: torch.Tensor) -> torch.Tensor:
        a = torch.zeros(dwell.shape[0], 5, device=dwell.device)
        a[:, 2] = self.vz * (dwell.float() / self.ramp_steps).clamp(max=1.0)
        a[:, 4] = 1.0
        return a