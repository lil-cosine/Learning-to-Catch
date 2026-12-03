"""Demonstration storage (HDF5) and helpers. No Isaac Sim imports."""
from __future__ import annotations

import os

import numpy as np
import torch

from drone_crab.consts import IMG_C, IMG_H, IMG_W, STATE_DIM


def split_obs(obs: dict, state_dim: int = STATE_DIM):
    """Split the env observation dict into (state float, image uint8 [N,3,H,W], privileged float).

    state_dim: STATE_DIM (14) for the flight task, GRASP_STATE_DIM (16) for the grasp task.
    """
    pol = obs["policy"]
    state = pol[:, :state_dim]
    img = pol[:, state_dim:].reshape(-1, IMG_C, IMG_H, IMG_W)
    img = (img * 255.0).round().clamp(0, 255).to(torch.uint8)
    return state, img, obs["critic"]


class DemoWriter:
    """Appends episodes to an HDF5 file (one group per episode). Safe to reuse across sessions."""

    def __init__(self, path: str):
        import h5py

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path
        self.f = h5py.File(path, "a")
        self.n = len(self.f.keys())

    def add_episode(self, state, image, action, priv, success: bool):
        g = self.f.create_group(f"ep_{self.n:05d}")
        g.create_dataset("state", data=np.asarray(state, dtype=np.float32))
        g.create_dataset("action", data=np.asarray(action, dtype=np.float32))
        g.create_dataset("priv", data=np.asarray(priv, dtype=np.float32))
        g.create_dataset("image", data=np.asarray(image, dtype=np.uint8), compression="gzip", compression_opts=4)
        g.attrs["success"] = bool(success)
        g.attrs["length"] = int(len(state))
        self.f.flush()
        self.n += 1

    def close(self):
        self.f.close()


class DemoBuffer:
    """All demonstration frames as tensors on one device (images stay uint8)."""

    def __init__(self, state, image, action, priv, episode):
        self.state, self.image, self.action, self.priv, self.episode = state, image, action, priv, episode

    def __len__(self):
        return self.state.shape[0]

    def get(self, idx) -> dict:
        return {
            "state": self.state[idx],
            "image": self.image[idx],
            "action": self.action[idx],
            "priv": self.priv[idx],
        }

    def sample(self, n: int) -> dict:
        idx = torch.randint(0, len(self), (n,), device=self.state.device)
        return self.get(idx)

    def _subset(self, mask):
        return DemoBuffer(
            self.state[mask], self.image[mask], self.action[mask], self.priv[mask], self.episode[mask]
        )

    def split(self, val_frac: float = 0.1, seed: int = 0):
        """Split by EPISODE (never by frame) into (train, val)."""
        eps = torch.unique(self.episode).cpu()
        if len(eps) < 2:
            return self, self
        gen = torch.Generator().manual_seed(seed)
        perm = eps[torch.randperm(len(eps), generator=gen)]
        n_val = max(1, int(round(len(eps) * val_frac)))
        val_eps = perm[:n_val].to(self.episode.device)
        is_val = torch.isin(self.episode, val_eps)
        return self._subset(~is_val), self._subset(is_val)


def load_demos(path: str, success_only: bool = True, device: str = "cpu") -> DemoBuffer:
    import h5py

    S, I, A, P, E = [], [], [], [], []
    n_total = n_used = 0
    with h5py.File(path, "r") as f:
        for k, name in enumerate(sorted(f.keys())):
            g = f[name]
            n_total += 1
            if success_only and not bool(g.attrs.get("success", False)):
                continue
            img = g["image"][()]
            if tuple(img.shape[1:]) != (IMG_H, IMG_W, IMG_C):
                raise ValueError(
                    f"{name}: image shape {img.shape[1:]} does not match consts.py ({IMG_H},{IMG_W},{IMG_C}). "
                    "Re-collect the demos or change consts.py."
                )
            S.append(g["state"][()])
            I.append(img)
            A.append(g["action"][()])
            P.append(g["priv"][()])
            E.append(np.full(len(img), k, dtype=np.int64))
            n_used += 1
    if not S:
        raise RuntimeError(f"No usable episodes in {path} (success_only={success_only}).")

    state = torch.from_numpy(np.concatenate(S)).float()
    image = torch.from_numpy(np.concatenate(I)).permute(0, 3, 1, 2).contiguous()
    action = torch.from_numpy(np.concatenate(A)).float().clamp(-1.0, 1.0)
    priv = torch.from_numpy(np.concatenate(P)).float()
    episode = torch.from_numpy(np.concatenate(E))
    print(f"[data] loaded {n_used}/{n_total} episodes, {state.shape[0]} frames from {path}")
    return DemoBuffer(state.to(device), image.to(device), action.to(device), priv.to(device), episode.to(device))