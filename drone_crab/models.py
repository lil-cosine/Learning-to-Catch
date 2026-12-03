"""Networks: image+state actor, privileged critic, and image augmentation. No Isaac Sim imports.

GRASP actor (binary_grip=True): the first ACT_DIM outputs are the continuous flight commands (tanh mean + learned
log-std, as before); the LAST output is a LOGIT for a Bernoulli open/close decision. The grip action that goes to the
environment is therefore exactly -1 (open) or +1 (close). Exploration on the gripper is the Bernoulli itself, so it no
longer depends on a Gaussian std that BC has shrunk to nothing.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from drone_crab.consts import ACT_DIM, GRIP_CLOSURE_IDX, GRIP_PREV_IDX, IMG_C, IMG_H, IMG_W, PRIV_DIM, STATE_DIM


def preprocess_image(img: torch.Tensor) -> torch.Tensor:
    """uint8 [0,255] or float [0,1]  ->  float centred around 0."""
    if img.dtype == torch.uint8:
        img = img.float() / 255.0
    return img - 0.5


class ConvEncoder(nn.Module):
    def __init__(self, in_ch: int, h: int, w: int, out_dim: int = 128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 32, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1, padding=1), nn.ReLU(),
            nn.Flatten(),   # flatten (not global pooling) so the position of the crab in the image is preserved
        )
        with torch.no_grad():
            n_flat = self.conv(torch.zeros(1, in_ch, h, w)).shape[1]
        self.fc = nn.Sequential(nn.Linear(n_flat, out_dim), nn.LayerNorm(out_dim), nn.Tanh())

    def forward(self, x):
        return self.fc(self.conv(x))


class HybridDist:
    """Normal over the continuous (flight) dims + Bernoulli over the binary grip.

    log_prob / entropy return PER-DIM tensors [B, act_dim] (so `.sum(-1)` works exactly like with a Normal).
    The grip entry of an action is +1 (close) or -1 (open).
    """

    def __init__(self, mean: torch.Tensor, std: torch.Tensor, grip_logit: torch.Tensor, p_min: float = 0.01):
        self.normal = torch.distributions.Normal(mean, std)
        self.grip_logit = grip_logit               # [B] raw logit (kept for regularisation / diagnostics)
        # soft floor: p stays in [p_min, 1 - p_min] but, unlike clamping the logit, the gradient never becomes exactly 0
        self.p_close = p_min + (1.0 - 2.0 * p_min) * torch.sigmoid(grip_logit)
        self.n = mean.shape[-1]

    @property
    def mean(self) -> torch.Tensor:                # deterministic action (grip = sign of the logit)
        grip = torch.where(self.grip_logit > 0, torch.ones_like(self.grip_logit), -torch.ones_like(self.grip_logit))
        return torch.cat([self.normal.mean, grip.unsqueeze(-1)], dim=-1)

    def sample(self) -> torch.Tensor:
        cont = self.normal.sample()
        closed = torch.bernoulli(self.p_close)
        return torch.cat([cont, (closed * 2.0 - 1.0).unsqueeze(-1)], dim=-1)

    def log_prob(self, action: torch.Tensor) -> torch.Tensor:
        lp_cont = self.normal.log_prob(action[..., :self.n])
        closed = action[..., self.n] > 0
        lp_grip = torch.where(closed, self.p_close.log(), (1.0 - self.p_close).log())
        return torch.cat([lp_cont, lp_grip.unsqueeze(-1)], dim=-1)

    def entropy(self) -> torch.Tensor:
        p = self.p_close
        ent_grip = -(p * p.log() + (1.0 - p) * (1.0 - p).log())     # binary entropy in nats
        return torch.cat([self.normal.entropy(), ent_grip.unsqueeze(-1)], dim=-1)


class Actor(nn.Module):
    """pi(a | image, state). Flight mean is tanh-bounded with a state-independent learned log-std.

    binary_grip=True (grasp task): the last of `act_dim` outputs is a Bernoulli logit instead of a Gaussian mean, and
    log_std only covers the act_dim - 1 continuous outputs. grip_p_min keeps the sampled grip probability inside
    [p_min, 1 - p_min] so exploration on the gripper can never switch off completely.
    """

    def __init__(self, state_dim: int = STATE_DIM, act_dim: int = ACT_DIM, hidden: int = 256,
                 binary_grip: bool = False, grip_p_min: float = 0.01):
        super().__init__()
        self.binary_grip = binary_grip
        self.n_cont = act_dim - 1 if binary_grip else act_dim
        self.grip_p_min = grip_p_min
        self.encoder = ConvEncoder(IMG_C, IMG_H, IMG_W, 128)
        self.state_mlp = nn.Sequential(nn.Linear(state_dim, 64), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(128 + 64, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, act_dim),
        )
        self.log_std = nn.Parameter(torch.full((self.n_cont,), -1.0))

    def parts(self, state: torch.Tensor, image: torch.Tensor):
        """(continuous means in [-1, 1], grip logit or None). Use the logit for the BC / BCE loss."""
        feat = torch.cat([self.encoder(preprocess_image(image)), self.state_mlp(state)], dim=-1)
        out = self.head(feat)
        if not self.binary_grip:
            return torch.tanh(out), None
        return torch.tanh(out[..., :self.n_cont]), out[..., self.n_cont]

    def mean(self, state: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        """Deterministic action [B, act_dim]; the grip entry is exactly -1 or +1 for a binary-grip actor."""
        cont, logit = self.parts(state, image)
        if logit is None:
            return cont
        grip = torch.where(logit > 0, torch.ones_like(logit), -torch.ones_like(logit))
        return torch.cat([cont, grip.unsqueeze(-1)], dim=-1)

    def dist(self, state: torch.Tensor, image: torch.Tensor):
        cont, logit = self.parts(state, image)
        std = self.log_std.clamp(-5.0, 1.0).exp().expand_as(cont)
        if logit is None:
            return torch.distributions.Normal(cont, std)
        return HybridDist(cont, std, logit, self.grip_p_min)


class Critic(nn.Module):
    """V(state, privileged). Asymmetric actor-critic: the critic may see the crab position, the actor may not."""

    def __init__(self, state_dim: int = STATE_DIM, priv_dim: int = PRIV_DIM, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + priv_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, state: torch.Tensor, priv: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([state, priv], dim=-1)).squeeze(-1)


def random_shift(x: torch.Tensor, pad: int = 2) -> torch.Tensor:
    """DrQ-style random shift augmentation. x: float [N,C,H,W]."""
    if pad <= 0:
        return x
    n, c, h, w = x.shape
    x = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    eps_x, eps_y = 1.0 / (w + 2 * pad), 1.0 / (h + 2 * pad)
    xs = torch.linspace(-1.0 + eps_x, 1.0 - eps_x, w + 2 * pad, device=x.device, dtype=x.dtype)[:w]
    ys = torch.linspace(-1.0 + eps_y, 1.0 - eps_y, h + 2 * pad, device=x.device, dtype=x.dtype)[:h]
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")                  # [h, w] each
    base_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).repeat(n, 1, 1, 1)   # [n, h, w, 2] (x, y)
    shift = torch.randint(0, 2 * pad + 1, size=(n, 1, 1, 2), device=x.device, dtype=x.dtype)
    shift[..., 0] *= 2.0 / (w + 2 * pad)
    shift[..., 1] *= 2.0 / (h + 2 * pad)
    return F.grid_sample(x, base_grid + shift, padding_mode="zeros", align_corners=False)


# ---------------------------------------------------------------------------------------------------------------
# Behaviour-cloning helpers (shared by train_bc.py and the demonstration loss in train_rl.py)
# ---------------------------------------------------------------------------------------------------------------
def augment_state(state: torch.Tensor, prev_action_dropout: float = 0.25, grip_state_dropout: float = 0.5,
                  noise: float = 0.01) -> torch.Tensor:
    """Regularise the proprioceptive input against the "copycat" shortcut.

    * the previous flight command is zeroed with prob prev_action_dropout;
    * for the grasp task, the previous GRIP command and the measured closure (state[14:16]) are zeroed TOGETHER with
      prob grip_state_dropout. Otherwise "grip = whatever the gripper is doing now" fits the demos almost perfectly
      (the grip only flips once per episode) and the network never learns when to start closing.
    """
    state = state.clone()
    keep = (torch.rand(state.shape[0], 1, device=state.device) >= prev_action_dropout).float()
    state[:, :ACT_DIM] = state[:, :ACT_DIM] * keep
    if state.shape[1] > STATE_DIM:
        keep_g = (torch.rand(state.shape[0], 1, device=state.device) >= grip_state_dropout).float()
        state[:, GRIP_PREV_IDX:GRIP_CLOSURE_IDX + 1] = state[:, GRIP_PREV_IDX:GRIP_CLOSURE_IDX + 1] * keep_g
    return state + noise * torch.randn_like(state)


def grip_weights(target: torch.Tensor, prev_grip: torch.Tensor | None, pos_weight: float, trans_weight: float):
    """Per-frame weights for the grip BCE: closed frames x pos_weight (class balance), and the frames where the pilot
    CHANGED the grip (target differs from the previous command) x (1 + trans_weight)."""
    w = 1.0 + (pos_weight - 1.0) * target
    if prev_grip is not None and trans_weight > 0.0:
        trans = ((prev_grip > 0).float() != target).float()
        w = w * (1.0 + trans_weight * trans)
    return w


@torch.no_grad()
def grip_class_weight(dataset, device, chunk: int = 1024, max_w: float = 10.0) -> float:
    """open/closed frame ratio of the demos (clipped): the pos_weight that balances the grip BCE."""
    n_closed = n_open = 0
    for j in range(0, len(dataset), chunk):
        b = dataset.get(torch.arange(j, min(j + chunk, len(dataset)), device=device))
        closed = int((b["action"][:, ACT_DIM] > 0).sum())
        n_closed += closed
        n_open += b["action"].shape[0] - closed
    if n_closed == 0:
        print("[bc] WARNING: no 'closed' grip frames in the demos - the policy can never learn to close.")
        return 1.0
    return float(min(max_w, max(1.0, n_open / n_closed)))


def bc_loss(actor: "Actor", state: torch.Tensor, image: torch.Tensor, action: torch.Tensor,
            prev_grip: torch.Tensor | None = None, grip_pos_weight: float = 1.0, grip_trans_weight: float = 10.0,
            grip_loss_w: float = 0.5):
    """Hybrid behaviour-cloning loss -> (total, flight_mse, grip_bce).

    Flight dims: MSE on the tanh mean. Grip (binary actor): the pilot's grip is thresholded at 0 (closed = trigger past
    half-squeeze) and fitted with a class- and transition-weighted BCE on the logit.
    prev_grip = the RAW (un-augmented) previous grip command of each frame, used only to find the transition frames.
    """
    cont, logit = actor.parts(state, image)
    n = cont.shape[-1]
    flight = F.mse_loss(cont, action[..., :n])
    if logit is None:
        return flight, flight, torch.zeros_like(flight)
    target = (action[..., n] > 0).float()
    bce = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    w = grip_weights(target, prev_grip, grip_pos_weight, grip_trans_weight)
    grip = (w * bce).sum() / w.sum()
    return flight + grip_loss_w * grip, flight, grip


# ---------------------------------------------------------------------------------------------------------------
# Loading / widening
# ---------------------------------------------------------------------------------------------------------------
def load_actor(path: str, device: str, state_dim: int = STATE_DIM, act_dim: int = ACT_DIM):
    """Load an actor checkpoint. A binary-grip actor is recognised by its log_std having act_dim - 1 entries."""
    ckpt = torch.load(path, map_location=device)
    sd = ckpt["actor"]
    binary = act_dim > ACT_DIM and sd["log_std"].numel() == act_dim - 1
    actor = Actor(state_dim, act_dim, binary_grip=binary).to(device)
    actor.load_state_dict(sd)
    return actor, ckpt


def expand_actor(old: "Actor", new_state_dim: int, new_act_dim: int, new_action_bias: float = -2.0,
                 binary_grip: bool = False, grip_logit_bias: float = -4.0) -> "Actor":
    """Widen a trained actor for a task with extra state inputs and extra action outputs.

    * the image encoder and all hidden layers are copied unchanged;
    * the new state inputs get ZERO weights, so at first they have no influence;
    * the old action outputs are copied; the new outputs start with zero weights and a constant bias, so the widened
      policy initially flies exactly like the old one:
        - continuous new output: bias new_action_bias (-2 -> tanh = -0.96 = "gripper open");
        - binary grip (binary_grip=True): bias grip_logit_bias (-4 -> p(close) = 1.8%).
    """
    device = next(old.parameters()).device
    new = Actor(new_state_dim, new_act_dim, binary_grip=binary_grip).to(device)
    old_in = old.state_mlp[0].weight.shape[1]
    old_act = old.head[4].weight.shape[0]
    with torch.no_grad():
        new.encoder.load_state_dict(old.encoder.state_dict())
        new.state_mlp[0].weight.zero_()
        new.state_mlp[0].weight[:, :old_in] = old.state_mlp[0].weight
        new.state_mlp[0].bias.copy_(old.state_mlp[0].bias)
        for i in (0, 2):
            new.head[i].weight.copy_(old.head[i].weight)
            new.head[i].bias.copy_(old.head[i].bias)
        new.head[4].weight.zero_()
        new.head[4].weight[:old_act] = old.head[4].weight
        new.head[4].bias.fill_(grip_logit_bias if binary_grip else new_action_bias)
        new.head[4].bias[:old_act] = old.head[4].bias
        new.log_std.fill_(float(old.log_std.mean()))
        new.log_std[:old_act] = old.log_std
    return new