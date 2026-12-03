"""Record teleoperated GRASP demonstrations: fly the drone with the arm to the crab, grab it and lift it.

    python scripts/collect_grasp_demos.py --practice          # fly and test the gripper, nothing is recorded
    python scripts/collect_grasp_demos.py --num_episodes 40   # record

PS5 controls (same flight sticks as before, plus the gripper):
    right stick up/down, left/right : forward/back, strafe
    left  stick up/down, left/right : climb/descend, yaw
    R2 (trigger)  : squeeze = CLOSE the gripper (release = open)       L2 : force open
    Square  : discard the episode and restart     Triangle : save the camera frame + crab-detection mask
    Options : stop and quit

An episode is a SUCCESS when the crab has been lifted `lift_target` (0.30 m) above where it stood, inside the closed
gripper, and held for `hold_time_s` (0.5 s). Only successful episodes are saved (--keep_failed to keep all).
The crab is stationary and holds its standing pose. The viewport shows the drone's bottom camera (--view chase for a
third-person view). Run scripts/inspect_drone_usd.py first if the arm joints are not detected correctly.
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Collect PS5 teleop demonstrations for the grasp task.")
parser.add_argument("--out", type=str, default=os.path.join(ROOT, "data", "grasp_demos.h5"))
parser.add_argument("--num_episodes", type=int, default=40, help="number of episodes to SAVE this session")
parser.add_argument("--episode_time", type=float, default=60.0, help="time limit per episode (s)")
parser.add_argument("--layout", type=str, default="linux", choices=["linux", "sdl"], help="gamepad axis layout")
parser.add_argument("--view", type=str, default="fpv", choices=["fpv", "chase"])
parser.add_argument("--pause", type=float, default=1.5, help="seconds to wait after each episode")
parser.add_argument("--practice", action="store_true", help="fly and test the gripper; nothing is saved")
parser.add_argument("--keep_failed", action="store_true", help="also save crashed / timed-out episodes")
parser.add_argument("--no_realtime", action="store_true", help="do not throttle to real time")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
simulation_app = AppLauncher(args).app

import numpy as np
import torch

from drone_crab.consts import GRASP_STATE_DIM
from drone_crab.data import DemoWriter, split_obs
from drone_crab.env import set_viewport_camera
from drone_crab.gamepad import Gamepad
from drone_crab.grasp_env import GRASP_FPV_CAMERA_PRIM, GraspEnv, GraspEnvCfg


def first_active_index(actions: np.ndarray, thresh: float = 0.05) -> int:
    """First frame where the pilot touched the sticks or the gripper (idle frames at the start are dropped)."""
    flight = np.abs(actions[:, :4]).max(axis=1) > thresh
    grip = actions[:, 4] > -0.9
    moving = np.nonzero(flight | grip)[0]
    return int(moving[0]) if len(moving) else len(actions)


def save_debug(img_u8, mask):
    try:
        from PIL import Image

        h, w = img_u8.shape[:2]
        Image.fromarray(img_u8).resize((w * 3, h * 3), Image.NEAREST).save(os.path.join(ROOT, "debug_frame.png"))
        Image.fromarray(mask.astype(np.uint8) * 255).resize((w * 3, h * 3), Image.NEAREST).save(os.path.join(ROOT, "debug_mask.png"))
        print("saved debug_frame.png and debug_mask.png")
    except ImportError:
        print("Pillow not installed, cannot save the debug images")


def main():
    cfg = GraspEnvCfg()
    cfg.scene.num_envs = 1
    cfg.episode_length_s = args.episode_time
    cfg.stagger_resets = False
    cfg.sim.device = args.device
    env = GraspEnv(cfg)

    try:
        pad = Gamepad(layout=args.layout)
    except RuntimeError as exc:
        print(f"\n[ERROR] {exc}\nRun: python drone_crab/gamepad.py --check  to debug the controller.")
        env.close()
        return
    writer = None if args.practice else DemoWriter(args.out)

    gui = env.sim.has_gui()
    if gui and args.view == "fpv":
        ok = set_viewport_camera(GRASP_FPV_CAMERA_PRIM)
        print("Viewport is now the drone's bottom camera." if ok else "Could not switch viewport; use --view chase.")

    mode = "PRACTICE (nothing is recorded)" if args.practice else f"RECORDING to {args.out} ({writer.n} episodes already there)"
    print(f"\n{mode}")
    print("Right stick: forward/strafe | Left stick: climb/yaw | R2: close gripper | L2: open | "
          "Square: discard | Triangle: save frame | Options: quit\n")

    states, images, actions, privs = [], [], [], []

    def clear():
        states.clear(), images.clear(), actions.clear(), privs.clear()

    obs, _ = env.reset()
    saved = 0
    step = 0
    step_dt = env.step_dt
    d = env.robot.data
    origin_z = env._terrain.env_origins[0, 2].item()

    while simulation_app.is_running() and (args.practice or saved < args.num_episodes):
        t0 = time.time()
        cmd, pressed = pad.poll()
        grip = pad.grip
        if "options" in pressed:
            print("Options pressed -> quitting.")
            break
        if "square" in pressed:
            print("Episode discarded.")
            clear()
            obs, _ = env.reset()
            continue

        state, img, priv = split_obs(obs, GRASP_STATE_DIM)
        if "triangle" in pressed:
            save_debug(img[0].permute(1, 2, 0).cpu().numpy(), env.crab_mask[0].cpu().numpy())

        action = np.concatenate([cmd, [grip]]).astype(np.float32)
        if not args.practice:
            states.append(state[0].cpu().numpy())
            images.append(img[0].permute(1, 2, 0).cpu().numpy())
            actions.append(action.copy())
            privs.append(priv[0].cpu().numpy())

        obs, _, term, trunc, _ = env.step(torch.from_numpy(action).to(env.device).unsqueeze(0))
        step += 1

        if gui and args.view == "chase":
            pos = d.root_pos_w[0].cpu().numpy()
            env.sim.set_camera_view(eye=(pos + np.array([-2.5, -2.5, 1.5])).tolist(), target=pos.tolist())

        if step % max(1, int(round(1.0 / step_dt))) == 0:
            cs = env.crab_stats()
            print(f"height {d.root_pos_w[0, 2].item() - origin_z:5.2f} m | gripper->crab {cs['gripper_to_crab']:5.2f} m | "
                  f"closure {cs['closure']:4.2f} (cmd {grip:+.2f}) | crab lift {cs['crab_lift']:5.2f} m | "
                  f"grasped {'YES' if cs['grasped'] else 'no '} | hold {cs['hold_steps']:3d} | "
                  f"in frame {'yes' if cs['in_frame'] else 'NO'}")

        if bool(term[0]) or bool(trunc[0]):
            success = bool(env.success_buf[0])
            reason = "SUCCESS - crab lifted and held" if success else ("crash" if bool(env.crash_buf[0]) else "timeout")
            if args.practice:
                print(f"Episode over: {reason}. Respawning...")
            elif success or args.keep_failed:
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
            pad.poll()
            continue

        if not args.no_realtime:
            elapsed = time.time() - t0
            if elapsed < step_dt:
                time.sleep(step_dt - elapsed)

    if writer is not None:
        writer.close()
    pad.close()
    env.close()
    print(f"Done. {saved} episodes saved to {args.out}" if not args.practice else "Done.")


if __name__ == "__main__":
    main()
    simulation_app.close()
