"""Test the environment. Two modes.

FLY MODE (default): fly the drone yourself with the PS5 controller. Nothing is recorded.
    python scripts/test_env.py
    python scripts/test_env.py --view fpv --layout sdl

AUTO MODE: scripted smoke test (hover, each stick direction, camera frame), no controller needed.
    python scripts/test_env.py --auto --headless
Expected: hover keeps altitude (small drift is fine); +vx -> forward body velocity ~ +2 m/s; +vz -> ~ +1.5 m/s;
+yaw -> ~ +1.5 rad/s. If the drone tumbles or oscillates, tune the controller gains in drone_crab/env.py.

Fly-mode controls (same as collect_demos.py):
    right stick: forward/back + strafe | left stick: climb/descend + yaw
    Square   : respawn the drone      | Triangle: save the camera frame (debug_frame.png) and the crab-detection mask
                                        (debug_mask.png) -- use these to tune the HSV colour range
    Options  : quit
The episode also restarts by itself when you reach the crab (success), crash, or the time limit is hit.
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Fly / smoke-test the drone-crab env.")
parser.add_argument("--auto", action="store_true", help="run the scripted smoke test instead of flying")
parser.add_argument("--num_envs", type=int, default=4, help="--auto only (fly mode always uses 1 env)")
parser.add_argument("--layout", type=str, default="linux", choices=["linux", "sdl"], help="gamepad axis layout")
parser.add_argument("--view", type=str, default="chase", choices=["chase", "fpv"],
                    help="chase = third-person camera, fpv = the drone's bottom camera")
parser.add_argument("--episode_time", type=float, default=120.0, help="fly mode: time limit per episode (s)")
parser.add_argument("--no_realtime", action="store_true", help="do not throttle to real time")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
simulation_app = AppLauncher(args).app

import numpy as np
import torch

from drone_crab.consts import OBS_DIM
from drone_crab.data import split_obs
from drone_crab.env import FPV_CAMERA_PRIM, DroneCrabEnv, DroneCrabEnvCfg, set_viewport_camera
from drone_crab.gamepad import Gamepad


def run(env, action_vec, steps):
    act = torch.zeros(env.num_envs, 4, device=env.device)
    act[:] = torch.tensor(action_vec, device=env.device)
    obs = None
    for _ in range(steps):
        obs, rew, term, trunc, _ = env.step(act)
    return obs


def save_frame(frame, mask=None):
    """Save an HxWx3 uint8 camera frame (upscaled) to debug_frame.png, and the crab-detection mask to debug_mask.png."""
    out = os.path.join(ROOT, "debug_frame.png")
    try:
        from PIL import Image

        h, w = frame.shape[:2]
        Image.fromarray(frame).resize((w * 3, h * 3), Image.NEAREST).save(out)
        msg = f"saved {out}"
        if mask is not None:
            m = os.path.join(ROOT, "debug_mask.png")
            Image.fromarray((mask.astype(np.uint8) * 255)).resize((w * 3, h * 3), Image.NEAREST).save(m)
            msg += f" and {m} (white = pixels the HSV detector calls 'crab')"
        print(msg + "  -> the crab should be a clear blob in the frame and white in the mask")
    except ImportError:
        np.save(os.path.join(ROOT, "debug_frame.npy"), frame)
        print("Pillow not installed; saved debug_frame.npy instead")


def run_auto_checks():
    cfg = DroneCrabEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.stagger_resets = False
    env = DroneCrabEnv(cfg)
    obs, _ = env.reset()
    print(f"policy obs shape {tuple(obs['policy'].shape)} (expected [{args.num_envs}, {OBS_DIM}]), "
          f"critic obs shape {tuple(obs['critic'].shape)}")

    d = env.robot.data
    origin_z = env._terrain.env_origins[0, 2].item()
    print(f"start height (env 0): {d.root_pos_w[0, 2].item() - origin_z:.2f} m")

    run(env, [0, 0, 0, 0], 100)
    print(f"[hover  ] height {d.root_pos_w[0, 2].item() - origin_z:.2f} m | |v| {d.root_lin_vel_w[0].norm().item():.3f} m/s "
          f"| roll/pitch rate {d.root_ang_vel_b[0, :2].norm().item():.3f} rad/s")

    env.reset()
    run(env, [1, 0, 0, 0], 60)
    print(f"[+vx    ] body velocity {d.root_lin_vel_b[0].tolist()}  (expect x ~ +2)")

    env.reset()
    run(env, [0, 1, 0, 0], 60)
    print(f"[+vy    ] body velocity {d.root_lin_vel_b[0].tolist()}  (expect y ~ +2, i.e. LEFT)")

    env.reset()
    run(env, [0, 0, 1, 0], 60)
    print(f"[+vz    ] body velocity {d.root_lin_vel_b[0].tolist()}  (expect z ~ +1.5)")

    env.reset()
    run(env, [0, 0, 0, 1], 60)
    print(f"[+yaw   ] body angular velocity {d.root_ang_vel_b[0].tolist()}  (expect z ~ +1.5)")

    obs, _ = env.reset()
    obs = run(env, [0, 0, 0, 0], 5)
    _, img, _ = split_obs(obs)
    frame = img[0].permute(1, 2, 0).cpu().numpy()
    print(f"camera frame: shape {frame.shape}, mean {frame.mean():.1f}, min {frame.min()}, max {frame.max()} "
          "(all zeros / constant = camera problem)")
    save_frame(frame)
    env.close()


def fly():
    """Fly the drone with the PS5 controller. Nothing is recorded."""
    cfg = DroneCrabEnvCfg()
    cfg.scene.num_envs = 1
    cfg.episode_length_s = args.episode_time
    cfg.stagger_resets = False
    cfg.sim.device = args.device
    env = DroneCrabEnv(cfg)

    try:
        pad = Gamepad(layout=args.layout)
    except RuntimeError as exc:
        print(f"\n[ERROR] {exc}\nRun: python drone_crab/gamepad.py --check  to debug the controller.")
        env.close()
        return

    gui = env.sim.has_gui()
    if gui and args.view == "fpv":
        ok = set_viewport_camera(FPV_CAMERA_PRIM)
        print("Viewport is now the drone's bottom camera." if ok else "Could not switch viewport; use --view chase.")

    print("\nFly mode (nothing is recorded).")
    print("Right stick: forward/strafe | Left stick: climb/yaw | Square: respawn | Triangle: save camera frame | "
          "Options: quit\n")

    obs, _ = env.reset()
    step_dt = env.step_dt
    origin_z = env._terrain.env_origins[0, 2].item()
    d = env.robot.data
    step = 0

    while simulation_app.is_running():
        t0 = time.time()
        cmd, pressed = pad.poll()
        if "options" in pressed:
            print("Options pressed -> quitting.")
            break
        if "square" in pressed:
            print("Respawned.")
            obs, _ = env.reset()
            continue
        if "triangle" in pressed:
            _, img, _ = split_obs(obs)
            save_frame(img[0].permute(1, 2, 0).cpu().numpy(), env.crab_mask[0].cpu().numpy())

        obs, _, term, trunc, _ = env.step(torch.from_numpy(cmd).to(env.device).unsqueeze(0))
        step += 1

        if gui and args.view == "chase":
            pos = d.root_pos_w[0].cpu().numpy()
            env.sim.set_camera_view(eye=(pos + np.array([-2.5, -2.5, 1.5])).tolist(), target=pos.tolist())

        if bool(term[0]) or bool(trunc[0]):
            reason = "REACHED THE CRAB" if bool(env.success_buf[0]) else ("crashed" if bool(env.crash_buf[0]) else "time limit")
            print(f"Episode over: {reason}. Respawning...")
            time.sleep(1.0)
            pad.poll()
            continue

        if step % max(1, int(round(1.0 / step_dt))) == 0:   # ~once per second
            pos = d.root_pos_w[0]
            dist = torch.linalg.norm(env._target_w[0] - pos).item()
            cs = env.crab_stats()
            print(f"height {pos[2].item() - origin_z:5.2f} m | distance to crab {dist:5.2f} m | "
                  f"speed {d.root_lin_vel_w[0].norm().item():4.2f} m/s | "
                  f"cmd [vx {cmd[0]:+.2f} vy {cmd[1]:+.2f} vz {cmd[2]:+.2f} yaw {cmd[3]:+.2f}]")
            print(f"    crab: policy {cs.get('crab_policy', 'n/a')} | |action| {cs.get('crab_|action|', float('nan')):.2f} "
                  f"(>1: {cs.get('crab_action>1', float('nan')):.0%}) | speed {cs.get('crab_speed', float('nan')):.2f} m/s | "
                  f"height {cs.get('crab_height', float('nan')):.3f} m | upright {cs.get('crab_upright', float('nan')):+.2f} "
                  f"| IN FRAME: {'yes' if cs['in_frame'] else 'NO'} (centred {cs['centeredness']:.2f})")

        if not args.no_realtime:
            elapsed = time.time() - t0
            if elapsed < step_dt:
                time.sleep(step_dt - elapsed)

    pad.close()
    env.close()


def main():
    if args.auto:
        run_auto_checks()
    else:
        fly()


if __name__ == "__main__":
    main()
    simulation_app.close()