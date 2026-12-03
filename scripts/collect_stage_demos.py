"""Record teleoperated demonstrations for the GRASP STAGE only (close the gripper on the crab and lift it a few cm).

    python scripts/collect_stage_demos.py --practice                      # fly and test, nothing is recorded
    python scripts/collect_stage_demos.py --num_episodes 40               # approach actor flies, YOU grasp (recommended)
    python scripts/collect_stage_demos.py --start direct --num_episodes 40  # start at a random hand-off pose, no approach

--start approach (default)  The trained flight actor (runs/ppo/best_actor.pt) flies from the normal spawn down to the crab.
                            When the gripper tip reaches the FLIGHT ENV'S GOAL (|tip - target| < success_radius, i.e. right
                            above the crab, a few cm from the ground) the console says HAND-OFF and YOU get the sticks;
                            recording starts at that moment. The demos therefore begin in exactly the states the fly-down
                            actor really produces. Without a flight actor you fly down yourself and the recording still only
                            starts at the hand-off.
--start direct              The drone is spawned at a hand-off pose (tip 2-6 cm above the target point, up to 4 cm off in xy,
                            still sinking slowly) and you are in control from the first frame.

What to do once you have the sticks: make SMALL corrections so the gripper is centred on the crab, sink slightly, then squeeze R2.

PS5 controls (same as collect_grasp_demos.py):
    right stick: forward/back, strafe      left stick: climb/descend, yaw
    R2: squeeze = CLOSE the gripper (release = open)      L2: force open
    Square: discard the episode      Triangle: save camera frame + crab mask      Options: stop and quit

An episode is a SUCCESS when the crab is GRABBED: crab xy = gripper xy (within grab_xy_tol), the tip down at the crab
(below grab_max_z) and the gripper closed (above grab_closure), held for 0.3 s. The episode ends right there; flying up with
the crab is a separate (scripted) stage. The thresholds are in PipelineEnvCfg: calibrate them first with --practice (the status
line prints the xy error, tip height and closure). Only successes are saved (--keep_failed keeps all).
Train on them with:   python scripts/train_bc.py --task grasp_stage
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Collect PS5 teleop demonstrations for the grasp stage.")
parser.add_argument("--out", type=str, default=os.path.join(ROOT, "data", "grasp_stage_demos.h5"))
parser.add_argument("--num_episodes", type=int, default=40, help="number of episodes to SAVE this session")
parser.add_argument("--start", type=str, default="approach", choices=["approach", "direct"])
parser.add_argument("--approach_actor", type=str, default=os.path.join(ROOT, "runs", "ppo", "best_actor.pt"),
                    help="flight actor that flies the approach in --start approach ('' = you fly it)")
parser.add_argument("--handoff_dist", type=float, default=None,
                    help="hand-off when |tip - target| is below this (m); default = the flight env's success_radius")
parser.add_argument("--episode_time", type=float, default=None, help="time limit per episode (s); default 40 (approach) / 20 (direct)")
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

from drone_crab.consts import ACT_DIM, GRASP_ACT_DIM, GRASP_STATE_DIM, STATE_DIM
from drone_crab.data import DemoWriter, split_obs
from drone_crab.env import set_viewport_camera
from drone_crab.gamepad import Gamepad
from drone_crab.models import load_actor
from drone_crab.pipeline_env import GRASP_FPV_CAMERA_PRIM, GraspStageEnv, GraspStageEnvCfg
from drone_crab.stages import APPROACH, StageMachine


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
    approach_mode = args.start == "approach"
    cfg = GraspStageEnvCfg()
    cfg.scene.num_envs = 1
    cfg.stagger_resets = False
    cfg.sim.device = args.device
    cfg.start_mode = "full" if approach_mode else "direct"
    cfg.episode_length_s = args.episode_time or (40.0 if approach_mode else 20.0)
    env = GraspStageEnv(cfg)
    dev = env.device

    approach_actor = None
    if approach_mode and args.approach_actor:
        if os.path.isfile(args.approach_actor):
            approach_actor, _ = load_actor(args.approach_actor, dev, STATE_DIM, ACT_DIM)
            approach_actor.eval()
            print(f"[approach] flight actor loaded: {args.approach_actor}")
        else:
            print(f"[approach] WARNING: {args.approach_actor} not found - YOU fly the approach "
                  f"(recording still starts at the hand-off).")

    try:
        pad = Gamepad(layout=args.layout)
    except RuntimeError as exc:
        print(f"\n[ERROR] {exc}\nRun: python drone_crab/gamepad.py --check  to debug the controller.")
        env.close()
        return
    writer = None if args.practice else DemoWriter(args.out)

    if env.sim.has_gui() and args.view == "fpv":
        ok = set_viewport_camera(GRASP_FPV_CAMERA_PRIM)
        print("Viewport is now the drone's bottom camera." if ok else "Could not switch viewport; use --view chase.")

    mode = "PRACTICE (nothing is recorded)" if args.practice else f"RECORDING to {args.out} ({writer.n} episodes already there)"
    print(f"\n{mode} | start: {args.start}")
    print("Right stick: forward/strafe | Left stick: climb/yaw | R2: close gripper | L2: open | "
          "Square: discard | Triangle: save frame | Options: quit\n")

    sm = StageMachine(1, dev, env.step_dt, cfg, handoff_dist=args.handoff_dist)
    states, images, actions, privs = [], [], [], []

    def clear():
        states.clear(), images.clear(), actions.clear(), privs.clear()

    def new_episode():
        """Reset the bookkeeping. Direct starts are already at the hand-off, so the pilot has the sticks from frame 0."""
        sm.reset(torch.ones(1, dtype=torch.bool, device=dev), stage=APPROACH)
        clear()
        return not approach_mode          # handed_off

    obs, _ = env.reset()
    handed_off = new_episode()
    saved, step = 0, 0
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
            obs, _ = env.reset()
            handed_off = new_episode()
            continue

        state, img, priv = split_obs(obs, GRASP_STATE_DIM)
        if "triangle" in pressed:
            save_debug(img[0].permute(1, 2, 0).cpu().numpy(), env.crab_mask[0].cpu().numpy())

        pilot_action = np.concatenate([cmd, [grip]]).astype(np.float32)
        if handed_off or approach_actor is None:
            action = torch.from_numpy(pilot_action).to(dev).unsqueeze(0)       # the pilot flies
        else:
            with torch.no_grad():                                              # the approach actor flies, gripper open
                a = approach_actor.mean(state[:, :STATE_DIM], img)
            action = torch.cat([a, -torch.ones(1, 1, device=dev)], dim=-1)

        if handed_off and not args.practice:
            states.append(state[0].cpu().numpy())
            images.append(img[0].permute(1, 2, 0).cpu().numpy())
            actions.append(action[0].cpu().numpy().copy())
            privs.append(priv[0].cpu().numpy())

        obs, _, term, trunc, _ = env.step(action)
        step += 1
        done = bool(term[0]) or bool(trunc[0])

        if not done and not handed_off:
            sm.update(env.stage_signals())
            if int(sm.stage[0]) != APPROACH:
                handed_off = True
                print(f"\n>>> HAND-OFF at the fly-down goal: tip is {float(env.goal_dist[0]):.3f} m from the target "
                      f"(xy {float(env.xy_err[0]):.3f}, height {float(env.tip_h[0]):.3f}). YOU have the sticks"
                      f"{'' if args.practice else ' - recording'}. <<<\n")

        if env.sim.has_gui() and args.view == "chase":
            pos = d.root_pos_w[0].cpu().numpy()
            env.sim.set_camera_view(eye=(pos + np.array([-2.5, -2.5, 1.5])).tolist(), target=pos.tolist())

        if step % max(1, int(round(1.0 / step_dt))) == 0:
            cs = env.crab_stats()
            print(f"[{'PILOT   ' if handed_off else 'APPROACH'}] tip->target {cs['tip_to_target']:5.3f} m "
                  f"(xy {float(env.xy_err[0]):5.3f}, height {float(env.tip_h[0]):5.3f}) | "
                  f"closure {cs['closure']:4.2f} (cmd {grip:+.2f}) | "
                  f"GRABBED {'YES' if bool(env.grabbed[0]) else 'no '} (hold {cs['hold_steps']:3d}) | "
                  f"crab lift {cs['crab_lift']:5.3f} m")

        if done:
            success = bool(env.success_buf[0])
            if success:
                reason = "SUCCESS - crab grabbed (centred in the closed gripper) and held"
            elif bool(env.crash_buf[0]):
                reason = "crash"
            else:
                reason = "timeout"
            if not handed_off:
                print(f"Episode over before the hand-off ({reason}); nothing to save.")
            elif args.practice:
                print(f"Episode over: {reason}. Respawning...")
            elif success or args.keep_failed:
                start = first_active_index(np.stack(actions)) if actions else 0
                n_keep = len(states) - start
                if n_keep >= 15:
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
            handed_off = new_episode()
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