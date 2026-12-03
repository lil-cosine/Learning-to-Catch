"""Evaluate a trained policy (BC or PPO checkpoint) in the simulator.

    python scripts/play.py --checkpoint runs/bc/bc_actor.pt            # behaviour-cloned policy alone
    python scripts/play.py --checkpoint runs/ppo/best_actor.pt         # after RL fine-tuning
    python scripts/play.py --checkpoint runs/ppo/best_actor.pt --headless --num_envs 64 --episodes 200

Uses the deterministic policy (mean action) unless --stochastic is given.
Run without --headless to watch; --fpv looks through the drone's bottom camera (env 0).
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Evaluate a drone-crab policy.")
parser.add_argument("--task", type=str, default="flight", choices=["flight", "grasp"])
parser.add_argument("--checkpoint", type=str, default="")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--episodes", type=int, default=1000, help="stop after this many finished episodes")
parser.add_argument("--stochastic", action="store_true", help="sample actions instead of using the mean")
parser.add_argument("--fpv", action="store_true", help="GUI: look through the drone camera of env 0")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if not args.checkpoint:
    args.checkpoint = os.path.join(ROOT, "runs", "grasp_ppo" if args.task == "grasp" else "ppo", "best_actor.pt")
args.enable_cameras = True
simulation_app = AppLauncher(args).app

import torch

from drone_crab.consts import ACT_DIM, GRASP_ACT_DIM, GRASP_STATE_DIM, STATE_DIM
from drone_crab.data import split_obs
from drone_crab.env import FPV_CAMERA_PRIM, DroneCrabEnv, DroneCrabEnvCfg, set_viewport_camera
from drone_crab.grasp_env import GRASP_FPV_CAMERA_PRIM, GraspEnv, GraspEnvCfg
from drone_crab.models import load_actor

if args.task == "grasp":
    EnvCls, EnvCfgCls, FPV_PRIM = GraspEnv, GraspEnvCfg, GRASP_FPV_CAMERA_PRIM
    S_DIM, A_DIM = GRASP_STATE_DIM, GRASP_ACT_DIM
else:
    EnvCls, EnvCfgCls, FPV_PRIM = DroneCrabEnv, DroneCrabEnvCfg, FPV_CAMERA_PRIM
    S_DIM, A_DIM = STATE_DIM, ACT_DIM


def main():
    cfg = EnvCfgCls()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.stagger_resets = False
    env = EnvCls(cfg)
    dev = env.device

    actor, _ = load_actor(args.checkpoint, dev, S_DIM, A_DIM)
    actor.eval()
    print(f"Loaded {args.checkpoint}")

    if env.sim.has_gui() and args.fpv:
        set_viewport_camera(FPV_PRIM)

    obs, _ = env.reset()
    ep_len = torch.zeros(args.num_envs, device=dev)
    n_eps = n_succ = n_crash = 0
    succ_steps = 0.0

    while simulation_app.is_running() and n_eps < args.episodes:
        state, img, _ = split_obs(obs, S_DIM)
        with torch.no_grad():
            action = actor.dist(state, img).sample() if args.stochastic else actor.mean(state, img)
        obs, _, term, trunc, _ = env.step(action.clamp(-1.0, 1.0))
        ep_len += 1
        done = term | trunc
        if done.any():
            succ = env.success_buf & done
            n_eps += int(done.sum())
            n_succ += int(succ.sum())
            n_crash += int((env.crash_buf & done).sum())
            succ_steps += float(ep_len[succ].sum())
            ep_len[done] = 0.0
            print(f"episodes {n_eps:4d} | success {n_succ / n_eps:5.2f} | crash {n_crash / n_eps:5.2f}")

    n = max(1, n_eps)
    mean_time = (succ_steps / max(1, n_succ)) * env.step_dt
    print(f"\nFinished {n_eps} episodes: success {n_succ / n:.2%}, crash {n_crash / n:.2%}, "
          f"timeout {(n_eps - n_succ - n_crash) / n:.2%}, mean time-to-success {mean_time:.1f}s")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()