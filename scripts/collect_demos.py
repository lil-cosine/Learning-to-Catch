"""Record teleoperated demonstrations with a PS5 DualSense controller.

    ./isaaclab.sh -p scripts/collect_demos.py --num_episodes 50 --layout linux

The GUI viewport shows the drone's BOTTOM CAMERA (image up = drone nose) so you only use the information the
policy will have. Use --view chase for a third-person view while debugging (demos recorded that way are
easier to fly but harder for the policy to imitate).

Only successful episodes (reached the crab) are saved unless --keep_failed is given.
Controls: see drone_crab/gamepad.py. Square = discard + restart, Options = quit.
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Collect PS5 teleop demonstrations.")
parser.add_argument("--out", type=str, default=os.path.join(ROOT, "data", "demos.h5"))
parser.add_argument("--num_episodes", type=int, default=50, help="number of episodes to SAVE this session")
parser.add_argument("--episode_time", type=float, default=30.0, help="time limit per episode (s)")
parser.add_argument("--layout", type=str, default="linux", choices=["linux", "sdl"], help="gamepad axis layout")
parser.add_argument("--view", type=str, default="fpv", choices=["fpv", "chase"])
parser.add_argument("--pause", type=float, default=1.5, help="seconds to wait after each episode")
parser.add_argument("--keep_failed", action="store_true", help="also save crashed / timed-out episodes")
parser.add_argument("--no_realtime", action="store_true", help="do not throttle to real time")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
simulation_app = AppLauncher(args).app

import numpy as np
import torch

from drone_crab.data import DemoWriter, split_obs
from drone_crab.env import FPV_CAMERA_PRIM, DroneCrabEnv, DroneCrabEnvCfg, set_viewport_camera
from drone_crab.gamepad import Gamepad


def first_active_index(cmds: np.ndarray, thresh: float = 0.05) -> int:
    """Index of the first frame where the pilot touched the sticks (idle frames at the start are dropped)."""
    moving = np.nonzero(np.abs(cmds).max(axis=1) > thresh)[0]
    return int(moving[0]) if len(moving) else len(cmds)


def main():
    cfg = DroneCrabEnvCfg()
    cfg.scene.num_envs = 1
    cfg.episode_length_s = args.episode_time
    cfg.stagger_resets = False
    cfg.sim.device = args.device
    env = DroneCrabEnv(cfg)

    try:
        pad = Gamepad(layout=args.layout)
    except RuntimeError as exc:
        print(f"\n[ERROR] {exc}\nRun: ./isaaclab.sh -p drone_crab/gamepad.py --check  to debug the controller.")
        env.close()
        return
    writer = DemoWriter(args.out)

    gui = env.sim.has_gui()
    if gui and args.view == "fpv":
        ok = set_viewport_camera(FPV_CAMERA_PRIM)
        print("Viewport is now the drone's bottom camera." if ok else "Could not switch viewport; use --view chase.")

    print("\nReady. Left stick: climb/yaw | Right stick: forward/strafe | Square: discard | Options: quit")
    print(f"Saving to {args.out}  (already contains {writer.n} episodes)\n")

    states, images, actions, privs = [], [], [], []

    def clear():
        states.clear(), images.clear(), actions.clear(), privs.clear()

    obs, _ = env.reset()
    saved = 0
    step_dt = env.step_dt

    while simulation_app.is_running() and saved < args.num_episodes:
        t0 = time.time()
        cmd, pressed = pad.poll()
        if "options" in pressed:
            print("Options pressed -> quitting.")
            break
        if "square" in pressed:
            print("Episode discarded.")
            clear()
            obs, _ = env.reset()
            continue

        state, img, priv = split_obs(obs)
        states.append(state[0].cpu().numpy())
        images.append(img[0].permute(1, 2, 0).cpu().numpy())
        actions.append(cmd.copy())
        privs.append(priv[0].cpu().numpy())

        action = torch.from_numpy(cmd).to(env.device).unsqueeze(0)
        obs, _, term, trunc, _ = env.step(action)

        if gui and args.view == "chase":
            pos = env.robot.data.root_pos_w[0].cpu().numpy()
            env.sim.set_camera_view(eye=(pos + np.array([-2.5, -2.5, 1.5])).tolist(), target=pos.tolist())

        if bool(term[0]) or bool(trunc[0]):
            success = bool(env.success_buf[0])
            reason = "success" if success else ("crash" if bool(env.crash_buf[0]) else "timeout")
            if success or args.keep_failed:
                start = first_active_index(np.stack(actions))
                n_keep = len(states) - start
                if n_keep >= 20:
                    writer.add_episode(
                        np.stack(states[start:]), np.stack(images[start:]),
                        np.stack(actions[start:]), np.stack(privs[start:]), success,
                    )
                    saved += 1
                    print(f"[{saved}/{args.num_episodes}] saved {n_keep} steps ({reason})")
                else:
                    print(f"too short ({n_keep} active steps), not saved")
            else:
                print(f"discarded ({reason})")
            clear()
            time.sleep(args.pause)       # the sim is paused here; get your sticks centred
            pad.poll()                   # drop any button events that happened meanwhile
            continue

        if not args.no_realtime:
            elapsed = time.time() - t0
            if elapsed < step_dt:
                time.sleep(step_dt - elapsed)

    writer.close()
    pad.close()
    env.close()
    print(f"Done. {saved} episodes saved to {args.out}")


if __name__ == "__main__":
    main()
    simulation_app.close()
