"""Walking crab controller.

Re-uses the SAME Isaac Lab code the crab was trained with (isaaclab_tasks.direct.crab -> LocomotionEnv), exactly like
your RlAnimalController does, instead of re-implementing it:

    observations : CrabEnv._compute_intermediate_values  +  CrabEnv._get_observations
    actions      : CrabEnv._apply_action      ->   effort = action_scale * joint_gears * action

    action_scale = CrabEnvCfg.action_scale * cfg.crab_action_scale_multiply        (x100 in your setup)

A plain "shim" object carries the attributes those methods read (robot, targets, inv_start_rot, basis vectors, ...),
the same attributes RlAnimalController sets up. The crab's heading axis is +Y, as in your controller.

The walking policy is loaded from cfg.crab_policy_path. Supported files:
  * TorchScript module              (obs [N, D] -> actions [N, J])
  * rl_games checkpoint (.pth)      (continuous A2C MLP; observation normalisation is applied if it was trained with it)
Anything else is reported with the checkpoint's keys so the loader can be extended.
No policy -> the crab is passive (zero joint effort).
"""
from __future__ import annotations

import math
import os

import torch
import torch.nn as nn

from isaaclab.utils.math import quat_conjugate
from isaaclab_tasks.direct.crab.crab_env import CrabEnv, CrabEnvCfg


# ----------------------------------------------------------------------------- policy loading
def _activation(name: str) -> nn.Module:
    table = {"elu": nn.ELU, "relu": nn.ReLU, "tanh": nn.Tanh, "selu": nn.SELU, "lrelu": nn.LeakyReLU}
    if name.lower() not in table:
        raise ValueError(f"unknown activation '{name}' (use one of {list(table)})")
    return table[name.lower()]()


class _RlGamesActor(nn.Module):
    """Deterministic actor of an rl_games continuous A2C MLP (Isaac Lab's default for Ant/Humanoid/Crab)."""

    def __init__(self, sd: dict, activation: str, clip_obs: float):
        super().__init__()
        idx = sorted(
            {int(k.split(".")[2]) for k in sd if k.startswith("a2c_network.actor_mlp.") and k.endswith(".weight")}
        )
        layers = []
        for i in idx:
            w, b = sd[f"a2c_network.actor_mlp.{i}.weight"].float(), sd[f"a2c_network.actor_mlp.{i}.bias"].float()
            lin = nn.Linear(w.shape[1], w.shape[0])
            lin.weight.data.copy_(w)
            lin.bias.data.copy_(b)
            layers += [lin, _activation(activation)]
        self.mlp = nn.Sequential(*layers)
        self.obs_dim = int(sd[f"a2c_network.actor_mlp.{idx[0]}.weight"].shape[1])

        mu_w, mu_b = sd["a2c_network.mu.weight"].float(), sd["a2c_network.mu.bias"].float()
        self.mu = nn.Linear(mu_w.shape[1], mu_w.shape[0])
        self.mu.weight.data.copy_(mu_w)
        self.mu.bias.data.copy_(mu_b)

        self.clip_obs = float(clip_obs)
        self.normalize = "running_mean_std.running_mean" in sd
        if self.normalize:
            self.register_buffer("mean", sd["running_mean_std.running_mean"].float())
            self.register_buffer("var", sd["running_mean_std.running_var"].float())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs.clamp(-self.clip_obs, self.clip_obs) if self.clip_obs > 0 else obs
        if self.normalize:
            x = ((x - self.mean) / torch.sqrt(self.var + 1e-5)).clamp(-5.0, 5.0)
        return self.mu(self.mlp(x))


def _load_policy(path: str, device, activation: str, clip_obs: float):
    try:
        return torch.jit.load(path, map_location=device).eval(), "torchscript"
    except Exception:  # noqa: BLE001
        pass
    ckpt = torch.load(path, map_location=device, weights_only=False)
    sd = ckpt.get("model") if isinstance(ckpt, dict) else None
    if isinstance(sd, dict) and any(k.startswith("a2c_network.actor_mlp.") for k in sd):
        return _RlGamesActor(sd, activation, clip_obs).to(device).eval(), "rl_games"
    keys = list(ckpt.keys()) if isinstance(ckpt, dict) else type(ckpt).__name__
    inner = list(sd.keys())[:12] if isinstance(sd, dict) else None
    raise RuntimeError(f"unrecognised policy file format. top-level keys: {keys}; 'model' keys: {inner}")


# ----------------------------------------------------------------------------- the walker
class _Shim:
    """Plain attribute holder; LocomotionEnv's methods only need attributes, not a real env."""


class CrabWalker:
    def __init__(self, robot, env_origins: torch.Tensor, cfg, device):
        self.robot = robot
        self.origins = env_origins
        self.cfg = cfg
        self.device = device
        n = env_origins.shape[0]
        J = robot.num_joints
        self.num_joints = J

        crab_cfg = CrabEnvCfg()          # the constants the crab was trained with (gears, scales, ...)
        gears = torch.tensor(crab_cfg.joint_gears, dtype=torch.float32, device=device)
        if gears.numel() != J:
            raise RuntimeError(f"CrabEnvCfg.joint_gears has {gears.numel()} entries but the crab has {J} joints")

        sh = _Shim()
        sh.robot = robot
        sh.cfg = crab_cfg
        sh.actions = torch.zeros(n, J, device=device)
        sh.action_scale = crab_cfg.action_scale * cfg.crab_action_scale_multiply * 0.25
        sh.joint_gears = gears
        sh.motor_effort_ratio = torch.ones_like(gears)
        sh.potentials = torch.zeros(n, device=device)
        sh.prev_potentials = torch.zeros(n, device=device)
        sh.targets = env_origins.clone()
        start_rotation = torch.tensor([1, 0, 0, 0], device=device, dtype=torch.float32)
        sh.inv_start_rot = quat_conjugate(start_rotation).repeat((n, 1))
        sh.basis_vec0 = torch.tensor(cfg.crab_heading_axis, dtype=torch.float32, device=device).repeat((n, 1))
        sh.basis_vec1 = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32, device=device).repeat((n, 1))
        sh._joint_dof_idx, _ = robot.find_joints(".*")
        self.sh = sh

        self.timer = torch.zeros(n, device=device)
        self.policy = self._init_policy(cfg.crab_policy_path)
        self._sample_targets(torch.arange(n, device=device))
        self._print_summary(crab_cfg)

    # ------------------------------------------------------------------ setup
    def _init_policy(self, path: str):
        if not path:
            return None
        if not self.cfg.crab_walk:
            print("[CrabWalker] crab_walk is off: the crab is stationary, the walking policy is not loaded")
            return None
        if not os.path.isfile(path):
            print(f"[CrabWalker] WARNING: walking policy not found: {path} -> the crab will be passive")
            return None
        try:
            policy, kind = _load_policy(path, self.device, self.cfg.crab_policy_activation, self.cfg.crab_clip_obs)
            # dry run on the current state to catch observation/action size mismatches right away
            CrabEnv._compute_intermediate_values(self.sh)
            obs = CrabEnv._get_observations(self.sh)["policy"]
            with torch.no_grad():
                out = policy(obs)
            if out.shape[-1] != self.num_joints:
                raise RuntimeError(f"policy outputs {out.shape[-1]} actions but the crab has {self.num_joints} joints")
            print(f"[CrabWalker] loaded {kind} walking policy {path} (obs dim {obs.shape[-1]} -> {out.shape[-1]} actions)")
            return policy
        except Exception as exc:  # noqa: BLE001
            print(f"[CrabWalker] WARNING: could not use {path}:\n    {exc}\n    -> the crab will be passive until this is fixed")
            return None

    def _print_summary(self, crab_cfg):
        try:
            mass = float(self.robot.data.default_mass[0].sum())
        except Exception:  # noqa: BLE001
            mass = float("nan")
        print(f"[CrabWalker] {self.num_joints} joints: {list(self.robot.joint_names)}")
        print(
            f"[CrabWalker] mass={mass:.4f} kg | geometry scale={tuple(self.cfg.crab_scale)} | "
            f"action_scale = {crab_cfg.action_scale} x {self.cfg.crab_action_scale_multiply} = {self.sh.action_scale} | "
            f"heading axis={tuple(self.cfg.crab_heading_axis)}"
        )

    # ------------------------------------------------------------------ targets
    def _sample_targets(self, ids: torch.Tensor):
        k = len(ids)
        angle = torch.rand(k, device=self.device) * 2.0 * math.pi
        radius = self.cfg.crab_walk_radius * (0.5 + 0.5 * torch.rand(k, device=self.device))
        self.sh.targets[ids, 0] = self.origins[ids, 0] + radius * torch.cos(angle)
        self.sh.targets[ids, 1] = self.origins[ids, 1] + radius * torch.sin(angle)
        self.sh.targets[ids, 2] = self.origins[ids, 2]
        self.timer[ids] = 0.0

    def reset(self, env_ids: torch.Tensor):
        self.sh.actions[env_ids] = 0.0
        self._sample_targets(env_ids)

    # ------------------------------------------------------------------ per-step API
    @torch.no_grad()
    def update(self, dt: float):
        """Pick actions with the walking policy. Call once per env step."""
        sh = self.sh
        self.timer += dt
        reached = (sh.targets - self.robot.data.root_pos_w)[:, :2].norm(dim=-1) < self.cfg.crab_reach_dist
        stale = self.timer > self.cfg.crab_retarget_s
        need = (reached | stale).nonzero(as_tuple=False).squeeze(-1)
        if len(need) > 0:
            self._sample_targets(need)

        if self.policy is None or not self.cfg.crab_walk:
            sh.actions.zero_()
            return
        CrabEnv._compute_intermediate_values(sh)
        obs = CrabEnv._get_observations(sh)["policy"]
        actions = self.policy(obs)
        if self.cfg.crab_clip_actions > 0.0:
            actions = actions.clamp(-self.cfg.crab_clip_actions, self.cfg.crab_clip_actions)
        sh.actions = actions

    def apply(self):
        """Write joint efforts (call at every physics step, like LocomotionEnv does)."""
        walking = self.policy is not None and self.cfg.crab_walk
        if getattr(self.cfg, "crab_hold_pose", False) and not walking:
            # stationary crab: the actuators are position controllers (see env._setup_scene), hold the default pose
            self.robot.set_joint_position_target(self.robot.data.default_joint_pos)
            return
        CrabEnv._apply_action(self.sh)

    @torch.no_grad()
    def stats(self) -> dict:
        """Diagnostics for env 0 (printed by test_env.py). Tells you if the policy is active and the crab upright."""
        d = self.robot.data
        a = self.sh.actions
        up = getattr(self.sh, "up_proj", None)
        return {
            "crab_policy": "active" if (self.policy is not None and self.cfg.crab_walk) else "NONE (crab is passive/limp)",
            "crab_|action|": float(a.abs().mean()),
            "crab_action>1": float((a.abs() > 1.0).float().mean()),
            "crab_speed": float(d.root_lin_vel_w[0, :2].norm()),
            "crab_height": float(d.root_pos_w[0, 2] - self.origins[0, 2]),
            "crab_upright": float(up[0]) if up is not None else float("nan"),   # 1 = upright, <0.5 = flopped over
        }