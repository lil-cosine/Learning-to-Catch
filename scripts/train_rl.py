"""Stage 2: PPO fine-tuning of the behaviour-cloned policy, with a decaying demonstration loss (DAPG-style).

    ./isaaclab.sh -p scripts/train_rl.py --headless --num_envs 32

GRASP task (--task grasp): PPO starts from the actor that train_bc.py --task grasp produced by fine-tuning the flight PPO
actor on the grasp demos (default runs/grasp_bc/bc_actor.pt). Order: train flight PPO -> train_bc.py --task grasp ->
train_rl.py --task grasp. The critic is always new (the grasp critic has more privileged inputs).

RL-from-demonstration recipe used here:
  1. the actor is initialised from the BC checkpoint (so the very first rollouts already do something sensible),
  2. the critic (which sees privileged crab position) is trained alone for --critic_warmup iterations so a random
     critic cannot wreck the BC policy,
  3. PPO then improves the policy, while an auxiliary BC loss on the demos keeps it anchored; its weight decays
     linearly to --bc_floor over --bc_anneal iterations (the floor stays > 0 so the grasp is never forgotten).

GRASP specifics:
  * the gripper is a BINARY open/close head (Bernoulli). PPO explores it by sampling the Bernoulli; --grip_p_min keeps
    the probability inside [p_min, 1 - p_min] and --grip_ent_coef adds an entropy bonus on the grip only.
  * the demonstration loss is the hybrid BC loss (flight MSE + class/transition-weighted grip BCE) with the same
    previous-grip / closure dropout as train_bc.py.
  * start-height curriculum: episodes start between --spawn_z_start and the normal spawn height, and the lower bound
    ramps up to the normal height over --z_curr_iters iterations, so early episodes begin close to the crab and the
    policy sees the close/lift reward before it has learned the long approach.
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="PPO + demonstrations for the drone-crab task.")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--iterations", type=int, default=600)
parser.add_argument("--horizon", type=int, default=64, help="rollout length per env per iteration")
parser.add_argument("--task", type=str, default="flight", choices=["flight", "grasp", "grasp_stage"],
                    help="grasp = drone with arm: the whole grasp-and-lift task. grasp_stage = ONLY the grasp stage of the "
                         "staged pipeline (starts at a hand-off pose, ends when the crab is lifted a few cm in the gripper)")
parser.add_argument("--demos", type=str, default="")
parser.add_argument("--bc_checkpoint", type=str, default="",
                    help="actor to start from; grasp default = runs/grasp_bc/bc_actor.pt (the BC fine-tune of the flight actor)")
parser.add_argument("--from_scratch", action="store_true",
                    help="grasp only: allow training without a BC checkpoint (otherwise a missing one is an error)")
parser.add_argument("--out", type=str, default="")
parser.add_argument("--lr", type=float, default=1e-3, help="actor learning rate")
parser.add_argument("--critic_lr", type=float, default=3e-3)
parser.add_argument("--gamma", type=float, default=0.99, help="keep equal to GraspEnvCfg.shaping_gamma")
parser.add_argument("--lam", type=float, default=0.95)
parser.add_argument("--clip", type=float, default=0.2)
parser.add_argument("--ppo_epochs", type=int, default=4)
parser.add_argument("--minibatches", type=int, default=4)
parser.add_argument("--vf_coef", type=float, default=0.5)
parser.add_argument("--ent_coef", type=float, default=0.0, help="entropy bonus on the continuous flight dims")
parser.add_argument("--init_log_std", type=float, default=-1.5, help="exploration noise at the start (std = e^x)")
parser.add_argument("--min_log_std", type=float, default=-2.0,
                    help="floor for the flight log-std (std = e^x). With no success reward the action-rate penalty "
                         "shrinks the noise to this floor, so keep it well above -3 (std 0.05) while still searching.")
parser.add_argument("--critic_warmup", type=int, default=40, help="iterations where only the critic learns")
parser.add_argument("--bc_coef", type=float, default=1.0, help="initial weight of the demonstration loss")
parser.add_argument("--bc_anneal", type=int, default=300, help="iterations to decay the BC weight")
parser.add_argument("--bc_floor", type=float, default=0.05, help="final BC weight (keep > 0 for the grasp task)")
parser.add_argument("--bc_batch", type=int, default=256)
parser.add_argument("--shift", type=int, default=2, help="random-shift augmentation for the BC loss only")
# ---- grasp: binary grip head
parser.add_argument("--grip_ent_coef", type=float, default=0.005, help="entropy bonus on the Bernoulli grip only")
parser.add_argument("--grip_p_min", type=float, default=0.01, help="sampled grip probability is kept in [p_min, 1-p_min]")
parser.add_argument("--grip_loss_w", type=float, default=0.5, help="weight of the grip BCE inside the demonstration loss")
parser.add_argument("--grip_trans_weight", type=float, default=10.0)
parser.add_argument("--grip_state_dropout", type=float, default=0.5)
parser.add_argument("--prev_action_dropout", type=float, default=0.25)
# ---- grasp: start-height curriculum
parser.add_argument("--spawn_z_start", type=float, default=0.35,
                    help="lowest start height (m) at iteration 0; the allowed start range is [z, normal max]. "
                         "<= 0 disables the curriculum. Keep it high enough that the arm/tip starts above the ground.")
parser.add_argument("--z_curr_iters", type=int, default=300, help="iterations to ramp the lowest start height up to normal")
parser.add_argument("--save_every", type=int, default=20)
parser.add_argument("--seed", type=int, default=1)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
_stage = args.task == "grasp_stage"
_grasp = args.task in ("grasp", "grasp_stage")
_DEMOS = {"flight": "demos.h5", "grasp": "grasp_demos.h5", "grasp_stage": "grasp_stage_demos.h5"}
_BC = {"flight": "bc", "grasp": "grasp_bc", "grasp_stage": "grasp_stage_bc"}
_PPO = {"flight": "ppo", "grasp": "grasp_ppo", "grasp_stage": "grasp_stage_ppo"}
if not args.demos:
    args.demos = os.path.join(ROOT, "data", _DEMOS[args.task])
if not args.bc_checkpoint:
    args.bc_checkpoint = os.path.join(ROOT, "runs", _BC[args.task], "bc_actor.pt")
if not args.out:
    args.out = os.path.join(ROOT, "runs", _PPO[args.task])
if _grasp and not args.from_scratch and not os.path.isfile(args.bc_checkpoint):
    sys.exit(f"[ERROR] grasp BC checkpoint not found: {args.bc_checkpoint}\n"
             f"Run first: python scripts/train_bc.py --task {args.task}   (fine-tunes the flight PPO actor on the demos)\n"
             f"or pass --bc_checkpoint PATH, or --from_scratch to train PPO without BC.")
args.enable_cameras = True
simulation_app = AppLauncher(args).app

import torch
import torch.nn.functional as F

from drone_crab.consts import (ACT_DIM, GRASP_ACT_DIM, GRASP_PRIV_DIM, GRASP_STATE_DIM, GRIP_PREV_IDX, IMG_C, IMG_H,
                               IMG_W, PRIV_DIM, STATE_DIM)
from drone_crab.data import load_demos, split_obs
from drone_crab.env import DroneCrabEnv, DroneCrabEnvCfg
from drone_crab.grasp_env import GraspEnv, GraspEnvCfg
from drone_crab.pipeline_env import GraspStageEnv, GraspStageEnvCfg

if _grasp:
    EnvCls, EnvCfgCls = (GraspStageEnv, GraspStageEnvCfg) if _stage else (GraspEnv, GraspEnvCfg)
    STATE_DIM, ACT_DIM, PRIV_DIM = GRASP_STATE_DIM, GRASP_ACT_DIM, GRASP_PRIV_DIM   # task-specific sizes
else:
    EnvCls, EnvCfgCls = DroneCrabEnv, DroneCrabEnvCfg
from drone_crab.models import Actor, Critic, augment_state, bc_loss, grip_class_weight, random_shift


def main():
    torch.manual_seed(args.seed)
    cfg = EnvCfgCls()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.seed = args.seed
    env = EnvCls(cfg)
    dev = env.device
    N, T = args.num_envs, args.horizon
    os.makedirs(args.out, exist_ok=True)

    # ------------------------------------------------------------------ models
    actor = Actor(STATE_DIM, ACT_DIM, binary_grip=_grasp, grip_p_min=args.grip_p_min).to(dev)
    critic = Critic(STATE_DIM, PRIV_DIM).to(dev)
    if os.path.isfile(args.bc_checkpoint):
        try:
            actor.load_state_dict(torch.load(args.bc_checkpoint, map_location=dev)["actor"])
        except RuntimeError as exc:
            sys.exit(f"[ERROR] {args.bc_checkpoint} does not match the actor architecture ({exc}).\n"
                     f"It was probably trained with the old continuous grip output. "
                     f"Re-run: python scripts/train_bc.py --task grasp")
        print(f"[init] actor initialised from BC checkpoint {args.bc_checkpoint}")
    else:
        print("[init] WARNING: no BC checkpoint found - training the actor from scratch (RL only)")
    actor.log_std.data.fill_(args.init_log_std)

    demos = None
    if os.path.isfile(args.demos):
        demos = load_demos(args.demos, success_only=True, device=dev)
    else:
        print("[init] WARNING: no demos found - the demonstration loss is disabled")
    grip_pos_w = 1.0
    if demos is not None and _grasp:
        grip_pos_w = grip_class_weight(demos, dev)
        print(f"[init] demo grip pos_weight {grip_pos_w:.2f}")

    # start-height curriculum (assumes the env reads cfg.spawn_z_range at every reset)
    z_orig = tuple(getattr(cfg, "spawn_z_range", ()))
    use_curr = (args.task == "grasp") and args.spawn_z_start > 0 and len(z_orig) == 2 and args.spawn_z_start < z_orig[0]
    if use_curr:
        print(f"[curriculum] start height range {args.spawn_z_start:.2f}..{z_orig[1]:.2f} -> {z_orig[0]:.2f}..{z_orig[1]:.2f} "
              f"over {args.z_curr_iters} iterations")

    opt = torch.optim.Adam(
        [{"params": actor.parameters(), "lr": args.lr}, {"params": critic.parameters(), "lr": args.critic_lr}]
    )

    # ------------------------------------------------------------------ rollout buffers (images stored as uint8)
    img_buf = torch.zeros(T, N, IMG_C, IMG_H, IMG_W, dtype=torch.uint8, device=dev)
    st_buf = torch.zeros(T, N, STATE_DIM, device=dev)
    pr_buf = torch.zeros(T, N, PRIV_DIM, device=dev)
    act_buf = torch.zeros(T, N, ACT_DIM, device=dev)
    logp_buf = torch.zeros(T, N, device=dev)
    val_buf = torch.zeros(T, N, device=dev)
    rew_buf = torch.zeros(T, N, device=dev)
    done_buf = torch.zeros(T, N, device=dev)

    obs, _ = env.reset()
    state, img, priv = split_obs(obs, STATE_DIM)
    ep_ret = torch.zeros(N, device=dev)
    ep_len = torch.zeros(N, device=dev)
    best_success = -1.0
    start = time.time()
    total_steps = 0

    def save(path, it):
        torch.save(
            {"actor": actor.state_dict(), "critic": critic.state_dict(), "iteration": it,
             "meta": {**{k: v for k, v in vars(args).items() if isinstance(v, (int, float, str, bool))},
                      "binary_grip": _grasp}},
            path,
        )

    for it in range(args.iterations):
        stats = {"n": 0, "succ": 0, "ret": 0.0, "len": 0.0, "vis": 0.0, "crash": 0, "ground": 0, "high": 0,
                 "grasp": 0.0, "closed": 0.0, "dist": 0.0, "near": 0.0, "zone": 0.0, "drift": 0}

        if use_curr:
            prog = min(1.0, it / max(1, args.z_curr_iters))
            z_lo = args.spawn_z_start + (z_orig[0] - args.spawn_z_start) * prog
            env.cfg.spawn_z_range = (z_lo, z_orig[1])
        else:
            z_lo = z_orig[0] if z_orig else float("nan")

        # ------------------------------------------------------------ collect experience
        for t in range(T):
            with torch.no_grad():
                dist = actor.dist(state, img)
                action = dist.sample()
                logp = dist.log_prob(action).sum(-1)
                value = critic(state, priv)

            img_buf[t], st_buf[t], pr_buf[t] = img, state, priv
            act_buf[t], logp_buf[t], val_buf[t] = action, logp, value

            obs, rew, term, trunc, _ = env.step(action.clamp(-1.0, 1.0))
            done = term | trunc
            timeout = trunc & ~term
            stats["vis"] += float(env.crab_visible_buf.float().mean())
            if _grasp:
                stats["closed"] += float((action[:, ACT_DIM - 1] > 0).float().mean())   # fraction of envs commanding "close"
                if _stage:
                    # grab stage: distances are measured like the flight goal (tip -> target point on the ground at the crab)
                    gd = env.goal_dist
                    stats["grasp"] += float(env.grabbed.float().mean())                 # fraction GRABBED (centred, down, closed)
                    stats["near"] += float((gd < env.cfg.grab_zone_far).float().mean())     # inside the closing-potential zone
                    stats["zone"] += float((gd < env.cfg.grab_zone_near).float().mean())    # inside the full-credit zone
                else:
                    gd = env._grip_dist                                                 # gripper tip -> crab distance (m)
                    stats["grasp"] += float(env.grasp_buf.float().mean())               # fraction holding the crab in the gripper
                    stats["near"] += float((gd < env.cfg.close_dist).float().mean())    # inside the closing zone
                    stats["zone"] += float((gd < env.cfg.grasp_dist).float().mean())    # inside the grasp zone
                stats["dist"] += float(gd.mean())
            # bootstrap through time-outs (value of the state we were in, as in rsl_rl)
            rew_buf[t] = rew + args.gamma * value * timeout.float()
            done_buf[t] = done.float()

            ep_ret += rew
            ep_len += 1
            if done.any():
                stats["n"] += int(done.sum())
                stats["succ"] += int((env.success_buf & done).sum())
                stats["crash"] += int((env.crash_buf & done).sum())
                if hasattr(env, "ground_hit_buf"):      # grasp env only
                    stats["ground"] += int((env.ground_hit_buf & done).sum())
                    stats["high"] += int((env.too_high_buf & done).sum())
                if hasattr(env, "drift_buf"):           # grasp-stage env only: the gripper wandered away from the crab
                    stats["drift"] += int((env.drift_buf & done).sum())
                stats["ret"] += float(ep_ret[done].sum())
                stats["len"] += float(ep_len[done].sum())
                ep_ret[done] = 0.0
                ep_len[done] = 0.0

            state, img, priv = split_obs(obs, STATE_DIM)
        total_steps += T * N

        # ------------------------------------------------------------ GAE
        with torch.no_grad():
            last_value = critic(state, priv)
        adv = torch.zeros(T, N, device=dev)
        last_gae = torch.zeros(N, device=dev)
        for t in reversed(range(T)):
            next_value = last_value if t == T - 1 else val_buf[t + 1]
            nonterminal = 1.0 - done_buf[t]
            delta = rew_buf[t] + args.gamma * next_value * nonterminal - val_buf[t]
            last_gae = delta + args.gamma * args.lam * nonterminal * last_gae
            adv[t] = last_gae
        ret = adv + val_buf

        B = T * N
        img_f = img_buf.reshape(B, IMG_C, IMG_H, IMG_W)
        st_f, pr_f = st_buf.reshape(B, -1), pr_buf.reshape(B, -1)
        act_f, logp_f = act_buf.reshape(B, -1), logp_buf.reshape(B)
        adv_f, ret_f = adv.reshape(B), ret.reshape(B)
        adv_f = (adv_f - adv_f.mean()) / (adv_f.std() + 1e-8)

        # ------------------------------------------------------------ PPO update (+ demonstration loss)
        policy_weight = 0.0 if it < args.critic_warmup else 1.0
        bc_w = args.bc_floor + (args.bc_coef - args.bc_floor) * max(0.0, 1.0 - it / max(1, args.bc_anneal))
        if demos is None:
            bc_w = 0.0
        mb = B // args.minibatches
        m_pg = m_vf = m_bc = m_ge = 0.0
        n_upd = 0
        for _ in range(args.ppo_epochs):
            perm = torch.randperm(B, device=dev)
            for k in range(args.minibatches):
                idx = perm[k * mb:(k + 1) * mb]
                dist = actor.dist(st_f[idx], img_f[idx])
                new_logp = dist.log_prob(act_f[idx]).sum(-1)
                ent = dist.entropy()                                         # [mb, ACT_DIM] per-dim
                ent_cont = ent[:, :actor.n_cont].sum(-1).mean()              # continuous flight dims
                ent_grip = ent[:, actor.n_cont:].sum(-1).mean() if actor.binary_grip else torch.zeros((), device=dev)
                ratio = torch.exp(new_logp - logp_f[idx])
                surr = torch.min(ratio * adv_f[idx], torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * adv_f[idx])
                pg_loss = -surr.mean()
                vf_loss = F.mse_loss(critic(st_f[idx], pr_f[idx]), ret_f[idx])

                loss = args.vf_coef * vf_loss + policy_weight * (
                    pg_loss - args.ent_coef * ent_cont - args.grip_ent_coef * ent_grip)
                bc_val = torch.zeros((), device=dev)
                if bc_w > 0.0:
                    d = demos.sample(args.bc_batch)
                    d_img = random_shift(d["image"].float() / 255.0, args.shift)
                    if _grasp:
                        d_state = augment_state(d["state"], args.prev_action_dropout, args.grip_state_dropout)
                        prev_grip = d["state"][:, GRIP_PREV_IDX]
                    else:
                        d_state, prev_grip = d["state"], None
                    bc_val, _, _ = bc_loss(actor, d_state, d_img, d["action"], prev_grip, grip_pos_w,
                                           args.grip_trans_weight, args.grip_loss_w)
                    loss = loss + bc_w * bc_val

                opt.zero_grad()
                loss.backward()
                # clip actor and critic SEPARATELY: the critic's large gradients (returns reach ~100) must not
                # shrink the actor's update
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                opt.step()
                actor.log_std.data.clamp_(args.min_log_std, 0.0)

                m_pg += pg_loss.item()
                m_vf += vf_loss.item()
                m_bc += bc_val.item()
                m_ge += ent_grip.item()
                n_upd += 1

        # ------------------------------------------------------------ logging / checkpoints
        n = max(1, stats["n"])
        success_rate = stats["succ"] / n if stats["n"] > 0 else float("nan")
        fps = total_steps / (time.time() - start)
        grasp_txt = ""
        if _grasp:
            grasp_txt = (f"| d {stats['dist'] / T:4.2f}m near {stats['near'] / T:4.2f} zone {stats['zone'] / T:4.2f} "
                         f"| grasped {stats['grasp'] / T:4.2f} close-cmd {stats['closed'] / T:4.2f} "
                         f"grip-ent {m_ge / n_upd:.2f} z0 {z_lo:.2f} ")
        print(
            f"it {it:4d} | eps {stats['n']:3d} | success {success_rate:5.2f} | ret {stats['ret'] / n:7.2f} "
            f"| len {stats['len'] / n:6.1f} | in-frame {stats['vis'] / T:4.2f} "
            f"| crash {stats['crash']:2d} (ground {stats['ground']:2d} high {stats['high']:2d} drift {stats['drift']:2d}) {grasp_txt}"
            f"| pg {m_pg / n_upd:+.4f} vf {m_vf / n_upd:8.3f} bc {m_bc / n_upd:.4f} "
            f"| bc_w {bc_w:.2f} std {actor.log_std.exp().mean().item():.2f} | {fps:.0f} steps/s"
            + ("  [critic warm-up]" if policy_weight == 0.0 else "")
        )
        if stats["n"] >= max(4, N // 2) and success_rate > best_success and it >= args.critic_warmup:
            best_success = success_rate
            save(os.path.join(args.out, "best_actor.pt"), it)
        if (it + 1) % args.save_every == 0:
            save(os.path.join(args.out, "latest.pt"), it)

    save(os.path.join(args.out, "latest.pt"), args.iterations - 1)
    print(f"Done. Best success rate seen: {best_success:.2f}. Checkpoints in {args.out}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()