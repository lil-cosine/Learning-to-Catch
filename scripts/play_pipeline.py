"""Run the full staged pipeline: approach (flight actor) -> grasp (learned actor) -> lift (scripted, or a learned actor).

    ./isaaclab.sh -p scripts/play_pipeline.py                                  # 1 env, GUI, 20 episodes
    ./isaaclab.sh -p scripts/play_pipeline.py --headless --num_envs 16 --episodes 100 --no_realtime   # success statistics

The environment (PipelineEnv) starts exactly like env.py (0.5 m above the crab) and ends at the goal of the grasp env: the crab
lifted lift_target (0.30 m) and held for hold_time_s. A StageMachine (drone_crab/stages.py) decides, per environment and per
step, which model is in control:

    FLY DOWN (approach) -> GRAB (grasp)  the tip reached the FLIGHT ENV'S GOAL: |tip - target| < success_radius
    GRAB                -> FLY UP (lift) GRABBED: crab xy = gripper xy, tip down at the crab, gripper closed (held 0.3 s)
    GRAB                -> FLY DOWN      the gripper drifted away (leave_dist) or the grab stage timed out
    FLY UP              -> GRAB          the crab is no longer held, or is not rising with the drone (it slipped out)

All switches need their condition for several consecutive steps. The signals are read from the simulator (privileged), which
is fine for evaluation; see stages.py for what a real deployment needs instead.

Actors:  --approach_actor   flight actor (default runs/ppo/best_actor.pt)
         --grasp_actor      grasp-stage actor (default runs/grasp_stage_ppo/best_actor.pt, else runs/grasp_stage_bc/bc_actor.pt)
         --lift_actor       optional: a grasp-format actor for the lift stage instead of the scripted climb
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Staged pipeline orchestrator.")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--episodes", type=int, default=100, help="stop after this many finished episodes")
parser.add_argument("--episode_time", type=float, default=40.0, help="time limit per episode (s)")
parser.add_argument("--approach_actor", type=str, default=os.path.join(ROOT, "runs", "ppo", "best_actor.pt"))
parser.add_argument("--grasp_actor", type=str, default="")
parser.add_argument("--lift_actor", type=str, default="", help="learned lift actor (grasp format); default = scripted climb")
parser.add_argument("--sample", action="store_true", help="sample the grasp actor's actions instead of using its mean")
# stage-switch overrides (default = PipelineEnvCfg)
parser.add_argument("--handoff_dist", type=float, default=0.1, help="tip->target distance (m) that ends the fly-down; "
                                                                   "default = the flight env's success_radius")
parser.add_argument("--leave_dist", type=float, default=None)
parser.add_argument("--secure_time_s", type=float, default=None, help="how long 'grabbed' must hold before flying up")
parser.add_argument("--lost_time_s", type=float, default=None)
parser.add_argument("--grasp_timeout_s", type=float, default=None)
parser.add_argument("--lift_vz", type=float, default=None)
parser.add_argument("--view", type=str, default="fpv", choices=["fpv", "chase"])
parser.add_argument("--no_realtime", action="store_true")
parser.add_argument("--seed", type=int, default=1)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
if not args.grasp_actor:
    for cand in (os.path.join(ROOT, "runs", "grasp_stage_ppo", "best_actor.pt"),
                 os.path.join(ROOT, "runs", "grasp_stage_bc", "bc_actor.pt")):
        if os.path.isfile(cand):
            args.grasp_actor = cand
            break
for label, path in (("approach", args.approach_actor), ("grasp", args.grasp_actor)):
    if not path or not os.path.isfile(path):
        sys.exit(f"[ERROR] {label} actor not found: '{path}'. Pass --{label}_actor PATH "
                 f"(grasp stage: train_bc.py --task grasp_stage, then train_rl.py --task grasp_stage).")
simulation_app = AppLauncher(args).app

import torch

from drone_crab.consts import ACT_DIM, GRASP_ACT_DIM, GRASP_STATE_DIM, STATE_DIM
from drone_crab.data import split_obs
from drone_crab.env import set_viewport_camera
from drone_crab.models import load_actor
from drone_crab.pipeline_env import GRASP_FPV_CAMERA_PRIM, PipelineEnv, PipelineEnvCfg
from drone_crab.stages import APPROACH, GRASP, LIFT, STAGE_NAMES, ScriptedLift, StageMachine


def main():
    torch.manual_seed(args.seed)
    cfg = PipelineEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.stagger_resets = False
    cfg.sim.device = args.device
    cfg.seed = args.seed
    cfg.episode_length_s = args.episode_time
    if args.lift_vz is not None:
        cfg.lift_vz = args.lift_vz
    env = PipelineEnv(cfg)
    dev, N = env.device, env.num_envs

    approach, _ = load_actor(args.approach_actor, dev, STATE_DIM, ACT_DIM)
    grasp, _ = load_actor(args.grasp_actor, dev, GRASP_STATE_DIM, GRASP_ACT_DIM)
    approach.eval(), grasp.eval()
    print(f"[pipeline] approach: {args.approach_actor}\n[pipeline] grasp:    {args.grasp_actor}"
          f"{' (sampling)' if args.sample else ''}")
    lift_actor = None
    if args.lift_actor:
        lift_actor, _ = load_actor(args.lift_actor, dev, GRASP_STATE_DIM, GRASP_ACT_DIM)
        lift_actor.eval()
        print(f"[pipeline] lift:     {args.lift_actor}")
    else:
        print(f"[pipeline] lift:     scripted climb (vz {cfg.lift_vz:.2f} stick, ramp {cfg.lift_ramp_s:.1f} s)")
    scripted = ScriptedLift(cfg.lift_vz, round(cfg.lift_ramp_s / env.step_dt))

    sm = StageMachine(
        N, dev, env.step_dt, cfg,
        handoff_dist=args.handoff_dist, leave_dist=args.leave_dist,
        secure_time_s=args.secure_time_s, lost_time_s=args.lost_time_s, grasp_timeout_s=args.grasp_timeout_s,
    )
    print(f"[pipeline] switches: fly-down ends at |tip-target| < {sm.handoff_dist:.3f} m | grab restarts beyond "
          f"{sm.leave_dist:.2f} m | steps (handoff/secure/lost) {sm.handoff_steps}/{sm.secure_steps}/{sm.lost_steps}")
    print(f"[pipeline] grabbed = xy error < {cfg.grab_xy_tol:.3f} m, tip height < {cfg.grab_max_z:.3f} m, "
          f"closure > {cfg.grab_closure:.2f}")

    gui = env.sim.has_gui()
    if gui and args.view == "fpv":
        ok = set_viewport_camera(GRASP_FPV_CAMERA_PRIM)
        print("Viewport is now the drone's bottom camera." if ok else "Could not switch viewport; use --view chase.")

    obs, _ = env.reset()
    state, img, _ = split_obs(obs, GRASP_STATE_DIM)
    d = env.robot.data
    stage_steps = torch.zeros(N, 3, device=dev)
    ep_steps = torch.zeros(N, device=dev)
    all_idx = torch.arange(N, device=dev)
    tot = {"n": 0, "success": 0, "crash": 0, "timeout": 0, "retries": 0.0, "time": 0.0}
    per_stage = torch.zeros(3, device=dev)
    per_stage_n = 0
    step = 0
    last_stage0 = int(sm.stage[0])

    while simulation_app.is_running() and tot["n"] < args.episodes:
        t0 = time.time()
        with torch.no_grad():
            a_app = torch.cat([approach.mean(state[:, :STATE_DIM], img), -torch.ones(N, 1, device=dev)], dim=-1)
            a_grasp = grasp.dist(state, img).sample() if args.sample else grasp.mean(state, img)
            if lift_actor is not None:
                a_lift = lift_actor.mean(state, img)
            else:
                a_lift = scripted.act(sm.dwell)
            st = sm.stage.unsqueeze(-1)
            action = torch.where(st == APPROACH, a_app, torch.where(st == GRASP, a_grasp, a_lift))
        stage_steps[all_idx, sm.stage] += 1
        ep_steps += 1

        obs, _, term, trunc, _ = env.step(action.clamp(-1.0, 1.0))
        done = term | trunc
        state, img, _ = split_obs(obs, GRASP_STATE_DIM)
        step += 1

        if bool(done.any()):
            for i in torch.nonzero(done).flatten().tolist():
                ok = bool(env.success_buf[i])
                why = "SUCCESS" if ok else ("crash" if bool(env.crash_buf[i]) else "timeout")
                tot["n"] += 1
                tot["success" if ok else ("crash" if bool(env.crash_buf[i]) else "timeout")] += 1
                tot["retries"] += float(sm.retries[i])
                tot["time"] += float(ep_steps[i]) * env.step_dt
                per_stage += stage_steps[i] * env.step_dt
                per_stage_n += 1
                t = (stage_steps[i] * env.step_dt).tolist()
                print(f"episode {tot['n']:3d} | {why:7s} | {ep_steps[i] * env.step_dt:5.1f} s "
                      f"(approach {t[0]:4.1f} | grasp {t[1]:4.1f} | lift {t[2]:4.1f}) | "
                      f"ended in {STAGE_NAMES[int(sm.stage[i])]} | retries {int(sm.retries[i])} | "
                      f"success so far {tot['success']}/{tot['n']}")
            sm.reset(done)
            stage_steps[done] = 0.0
            ep_steps[done] = 0.0

        moved = sm.update(env.stage_signals(), active=~done)
        if (not bool(done[0])) and int(sm.stage[0]) != last_stage0:
            print(f"   env 0: {STAGE_NAMES[last_stage0]} -> {STAGE_NAMES[int(sm.stage[0])]} "
                  f"| tip->target {float(env.goal_dist[0]):.3f} m (xy {float(env.xy_err[0]):.3f}, "
                  f"height {float(env.tip_h[0]):.3f}) | speed {float(env.stage_signals()['speed'][0]):.2f} m/s "
                  f"| closure {float(env._closure_v[0]):.2f} | crab lift {float(env.crab_lift[0]):.3f} m")
        last_stage0 = int(sm.stage[0])

        if gui and args.view == "chase":
            import numpy as np

            pos = d.root_pos_w[0].cpu().numpy()
            env.sim.set_camera_view(eye=(pos + np.array([-2.5, -2.5, 1.5])).tolist(), target=pos.tolist())

        if not args.no_realtime and gui:
            elapsed = time.time() - t0
            if elapsed < env.step_dt:
                time.sleep(env.step_dt - elapsed)

    n = max(1, tot["n"])
    print("\n================ pipeline summary ================")
    print(f"episodes {tot['n']} | success {tot['success']} ({100.0 * tot['success'] / n:.0f}%) | "
          f"crash {tot['crash']} | timeout {tot['timeout']}")
    print(f"mean episode time {tot['time'] / n:.1f} s | mean retries {tot['retries'] / n:.2f}")
    if per_stage_n:
        m = (per_stage / per_stage_n).tolist()
        print(f"mean time per stage: approach {m[0]:.1f} s | grasp {m[1]:.1f} s | lift {m[2]:.1f} s")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()