"""Stage 1: behaviour cloning from the teleop demonstrations.

    python scripts/train_bc.py            (any Python env with torch + h5py; Isaac Sim is NOT needed)
    ./isaaclab.sh -p scripts/train_bc.py  (also works)

GRASP pipeline (flight PPO -> BC fine-tune on the grasp demos -> PPO on the fine-tuned actor):
    python scripts/train_bc.py --task grasp        # starts from runs/ppo/best_actor.pt (the trained flight PPO actor),
                                                   # widened for the gripper, and fine-tunes it on data/grasp_demos.h5
    python scripts/train_rl.py --task grasp        # PPO, starting from runs/grasp_bc/bc_actor.pt
Use --init_actor PATH to start from a different flight actor, or --init_actor "" to train from scratch.

Trains the actor (CNN on the bottom image + state MLP) to reproduce the pilot's stick commands.
GRASP: the gripper is a BINARY open/close head (Bernoulli logit). It is trained with a class-balanced BCE that also
up-weights the frames where the pilot changed the grip, because the grip flips only once per episode and a plain loss
is happily minimised by "never close" / "copy the previous grip".
Regularisers: DrQ random-shift image augmentation, prev-action dropout (fights the "copycat" problem where the
net just repeats its previous input), joint dropout of the previous-grip + closure inputs, and small state noise.
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch
import torch.nn.functional as F

from drone_crab.consts import ACT_DIM, GRASP_ACT_DIM, GRASP_STATE_DIM, GRIP_PREV_IDX, STATE_DIM
from drone_crab.data import load_demos
from drone_crab.models import (Actor, augment_state, bc_loss, expand_actor, grip_class_weight, grip_weights,
                               random_shift)

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="flight", choices=["flight", "grasp", "grasp_stage"],
                    help="grasp = drone with arm: 16 state inputs, 4 continuous flight actions + a binary grip head. "
                         "grasp_stage = the same actor, trained on the grasp-stage demos (collect_stage_demos.py)")
parser.add_argument("--init_actor", type=str, default=None,
                    help="grasp only: the trained FLIGHT actor to fine-tune. Default: runs/ppo/best_actor.pt (the flight "
                         "PPO result). It is widened with expand_actor so it initially flies exactly as before and keeps "
                         "the gripper open. Pass \"\" to train the grasp actor from scratch instead.")
parser.add_argument("--demos", type=str, default="")
parser.add_argument("--out", type=str, default="")
parser.add_argument("--epochs", type=int, default=1000)
parser.add_argument("--patience", type=int, default=10000,
                    help="stop when the validation loss has not improved for this many epochs (0 = never)")
parser.add_argument("--batch", type=int, default=256)
parser.add_argument("--lr", type=float, default=None,
                    help="default 3e-4 from scratch, 1e-4 when fine-tuning a pretrained flight actor")
parser.add_argument("--val_frac", type=float, default=0.1)
parser.add_argument("--shift", type=int, default=2, help="random-shift augmentation in pixels (0 = off)")
parser.add_argument("--prev_action_dropout", type=float, default=0.25)
parser.add_argument("--state_noise", type=float, default=0.01)
# ---- grasp: binary grip head
parser.add_argument("--grip_loss_w", type=float, default=0.5, help="weight of the grip BCE relative to the flight MSE")
parser.add_argument("--grip_pos_weight", type=float, default=0.0,
                    help="BCE weight of 'closed' frames; 0 = automatic (open/closed frame ratio, at most 10)")
parser.add_argument("--grip_trans_weight", type=float, default=10.0,
                    help="extra weight (x1+w) on frames where the pilot changed the grip (open->close or close->open)")
parser.add_argument("--grip_state_dropout", type=float, default=0.5,
                    help="probability of zeroing the previous-grip AND measured-closure inputs together")
parser.add_argument("--use_failed", action="store_true", help="also train on non-successful episodes")
parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
_DEMOS = {"flight": "demos.h5", "grasp": "grasp_demos.h5", "grasp_stage": "grasp_stage_demos.h5"}
_RUNS = {"flight": "bc", "grasp": "grasp_bc", "grasp_stage": "grasp_stage_bc"}
if not args.demos:
    args.demos = os.path.join(ROOT, "data", _DEMOS[args.task])
if not args.out:
    args.out = os.path.join(ROOT, "runs", _RUNS[args.task], "bc_actor.pt")
if args.init_actor is None:      # not given: the grasp tasks fine-tune the flight PPO actor, flight trains from scratch
    args.init_actor = os.path.join(ROOT, "runs", "ppo", "best_actor.pt") if args.task != "flight" else ""
if args.init_actor and not os.path.isfile(args.init_actor):
    sys.exit(f"[ERROR] flight actor to fine-tune not found: {args.init_actor}\n"
             f"Train the flight policy first (train_rl.py), or pass --init_actor PATH, "
             f"or --init_actor \"\" to train the grasp actor from scratch.")
if args.lr is None:
    args.lr = 1e-4 if args.init_actor else 3e-4


def _mean(x: torch.Tensor) -> float:
    return float(x.float().mean()) if x.numel() else float("nan")


def main():
    torch.manual_seed(args.seed)
    dev = args.device
    grasp = args.task in ("grasp", "grasp_stage")
    demos = load_demos(args.demos, success_only=not args.use_failed, device=dev)
    train, val = demos.split(args.val_frac, seed=args.seed)
    print(f"train frames {len(train)} | val frames {len(val)}")

    state_dim, act_dim = (GRASP_STATE_DIM, GRASP_ACT_DIM) if grasp else (STATE_DIM, ACT_DIM)
    if args.init_actor:
        old = Actor(STATE_DIM, ACT_DIM).to(dev)
        old.load_state_dict(torch.load(args.init_actor, map_location=dev)["actor"])
        actor = expand_actor(old, state_dim, act_dim, binary_grip=grasp)
        print(f"[init] widened the flight actor {args.init_actor}: state {STATE_DIM}->{state_dim}, actions {ACT_DIM}->{act_dim}")
    else:
        actor = Actor(state_dim, act_dim, binary_grip=grasp).to(dev)

    pos_w = 1.0
    if grasp:
        pos_w = args.grip_pos_weight if args.grip_pos_weight > 0 else grip_class_weight(train, dev)
        print(f"[grip] binary head | pos_weight (closed frames) {pos_w:.2f} | transition weight x{1 + args.grip_trans_weight:.0f} "
              f"| grip-state dropout {args.grip_state_dropout}")

    opt = torch.optim.AdamW(actor.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = max(1, len(train) // args.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_epoch)
    best, best_epoch = float("inf"), 0
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        actor.train()
        perm = torch.randperm(len(train), device=dev)
        t0, running = time.time(), 0.0
        for i in range(steps_per_epoch):
            b = train.get(perm[i * args.batch:(i + 1) * args.batch])
            img = random_shift(b["image"].float() / 255.0, args.shift)
            state = augment_state(b["state"], args.prev_action_dropout, args.grip_state_dropout, args.state_noise)
            prev_grip = b["state"][:, GRIP_PREV_IDX] if grasp else None     # RAW value: finds the transition frames

            loss, _, _ = bc_loss(actor, state, img, b["action"], prev_grip, pos_w, args.grip_trans_weight, args.grip_loss_w)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt.step()
            sched.step()
            running += loss.item()

        # ---------------------------------------------------------------- validation (no augmentation)
        actor.eval()
        with torch.no_grad():
            sq, n_fr = 0.0, 0
            logits, targets, prevs = [], [], []
            for j in range(0, len(val), 512):
                b = val.get(torch.arange(j, min(j + 512, len(val)), device=dev))
                cont, logit = actor.parts(b["state"], b["image"])
                n = cont.shape[-1]
                sq = sq + ((cont - b["action"][:, :n]) ** 2).sum(dim=0)
                n_fr += cont.shape[0]
                if logit is not None:
                    logits.append(logit)
                    targets.append((b["action"][:, n] > 0).float())
                    prevs.append(b["state"][:, GRIP_PREV_IDX])
            per_dim = sq / n_fr
            val_loss = per_dim.mean().item()
            grip_txt = ""
            if logits:
                gl, gt, gp = torch.cat(logits), torch.cat(targets), torch.cat(prevs)
                bce = F.binary_cross_entropy_with_logits(gl, gt, reduction="none")
                w = grip_weights(gt, gp, pos_w, args.grip_trans_weight)
                grip_bce = ((w * bce).sum() / w.sum()).item()
                pred = (gl > 0).float()
                trans = (gp > 0).float() != gt
                val_loss = val_loss + args.grip_loss_w * grip_bce
                grip_txt = (f" | grip bce {grip_bce:.3f} acc {_mean(pred == gt):.3f} "
                            f"close-recall {_mean(pred[gt == 1] == 1):.2f} close-prec {_mean(gt[pred == 1]):.2f} "
                            f"flip-acc {_mean((pred == gt)[trans]):.2f}")
        print(f"epoch {epoch:3d}/{args.epochs} | train {running / steps_per_epoch:.4f} | val {val_loss:.4f} "
              f"| flight val [vx vy vz yaw] {[round(v, 4) for v in per_dim.tolist()]}{grip_txt} | {time.time() - t0:.1f}s")

        if val_loss < best:
            best, best_epoch = val_loss, epoch
            torch.save({"actor": actor.state_dict(),
                        "meta": {"val_loss": float(val_loss), "epoch": epoch, "task": args.task,
                                 "init_actor": args.init_actor, "lr": args.lr, "binary_grip": grasp,
                                 "grip_pos_weight": pos_w}}, args.out)
        elif args.patience > 0 and epoch - best_epoch >= args.patience:
            print(f"[early stop] no validation improvement for {args.patience} epochs (best at epoch {best_epoch}).")
            break

    print(f"Best val loss {best:.4f} (epoch {best_epoch}). Saved {args.out}")
    print("Val loss is only a proxy: test the policy in the sim with scripts/play.py.")
    if grasp:
        print("Check 'close-recall' and 'flip-acc': if they are near 0 the policy has learned 'never close'.")


if __name__ == "__main__":
    main()