"""Small numpy neural network policy for after-flop decisions (v7).

Weights live in weights.npz next to this file (small: ~40 KB). The network maps
a hand-built feature vector to 3 action scores:
    0 = passive (fold when facing a bet, check when checked to)
    1 = call    (only legal when facing a bet)
    2 = aggressive (bet or raise)
Illegal actions are masked out before the choice.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

# Street one-hot, board and hand state, pot math, position, opponent reads.
FEATURE_DIM = 38

STREET_IDX = {"flop": 0, "turn": 1, "river": 2}


def build_features(
    s,
    bb: float,
    hinfo: dict,
    binfo: dict,
    eq: float,
    hu: bool,
    ip: bool,
    spr: float,
    hsum: dict,
    is_pfa: bool,
    opp_st,
    prof: dict,
    n_opp: int,
    pct: float,
) -> np.ndarray:
    st = s.street
    facing = s.to_call > 0
    pot_odds = s.to_call / max(1.0, s.pot + s.to_call) if facing else 0.0
    bet_frac = hsum.get("bet_frac", 0.0) if facing else 0.0
    facing_raise = bool(facing and (hsum.get("hero_was_raised_cur") or hsum.get("cur_bets", 0) >= 2))
    f = np.zeros(FEATURE_DIM, dtype=np.float32)
    f[0] = 1.0
    f[1 + STREET_IDX.get(st, 0)] = 1.0
    f[4] = 1.0 if hu else 0.0
    f[5] = 1.0 if ip else 0.0
    f[6] = min(2.0, n_opp / 3.0)
    f[7] = min(1.5, s.pot / bb / 20.0)
    f[8] = pot_odds
    f[9] = min(2.0, bet_frac) / 2.0
    f[10] = 1.0 if facing_raise else 0.0
    f[11] = 1.0 if facing else 0.0
    f[12] = eq
    f[13] = eq - pot_odds
    f[14] = min(1.0, spr / 10.0)
    cat = hinfo.get("cat", 0)
    is_monster = (
        cat >= 6
        or hinfo.get("nut_flush", False)
        or (cat == 5 and not binfo.get("four_flush", False))
        or (cat == 4 and not binfo.get("four_flush", False) and not binfo.get("paired", False))
        or hinfo.get("is_set", False)
    )
    is_strong = (
        is_monster
        or hinfo.get("is_two_pair", False)
        or hinfo.get("is_overpair", False)
        or (hinfo.get("is_top_pair", False) and hinfo.get("tp_kicker", 0) >= 10)
        or hinfo.get("is_trips", False)
    )
    f[15] = 1.0 if is_monster else 0.0
    f[16] = 1.0 if is_strong else 0.0
    f[17] = 1.0 if hinfo.get("is_top_pair", False) else 0.0
    f[18] = 1.0 if hinfo.get("strong_draw", False) else 0.0
    f[19] = 1.0 if hinfo.get("fd", False) else 0.0
    f[20] = 1.0 if hinfo.get("oesd", False) else 0.0
    f[21] = 1.0 if hinfo.get("is_two_pair", False) else 0.0
    f[22] = 1.0 if hinfo.get("is_overpair", False) else 0.0
    f[23] = float(binfo.get("wet", 0.0))
    f[24] = 1.0 if is_pfa else 0.0
    f[25] = 1.0 if opp_st.is_nit else 0.0
    f[26] = 1.0 if opp_st.is_maniac else 0.0
    f[27] = 1.0 if opp_st.is_station else 0.0
    f[28] = 1.0 if opp_st.is_tag else 0.0
    f[29] = 1.0 if opp_st.is_random_like else 0.0
    f[30] = float(opp_st.vpip_r)
    f[31] = float(opp_st.pfr_r)
    f[32] = min(3.0, float(opp_st.af)) / 3.0
    f[33] = float(opp_st.fold_to_cbet_r)
    f[34] = min(1.0, float(opp_st.river_bluff_r))
    f[35] = s.seat / 5.0
    f[36] = 1.0 if s.can_check and not facing else 0.0
    f[37] = pct / 100.0
    return f


def legal_mask(s) -> np.ndarray:
    facing = s.to_call > 0
    can_raise = s.can_raise
    if facing:
        return np.array([1.0, 1.0, 1.0 if can_raise else 0.0], dtype=np.float32)
    return np.array([1.0, 0.0, 1.0 if can_raise else 0.0], dtype=np.float32)


class PolicyNet:
    """2 hidden layers with tanh; output layer gives 3 action scores."""

    def __init__(self, w0, b0, w1, b1, w2, b2, mean=None, std=None):
        self.w0, self.b0 = w0.astype(np.float32), b0.astype(np.float32)
        self.w1, self.b1 = w1.astype(np.float32), b1.astype(np.float32)
        self.w2, self.b2 = w2.astype(np.float32), b2.astype(np.float32)
        self.mean = np.zeros(FEATURE_DIM, dtype=np.float32) if mean is None else mean.astype(np.float32)
        self.std = np.ones(FEATURE_DIM, dtype=np.float32) if std is None else std.astype(np.float32)

    @staticmethod
    def init(dim: int = FEATURE_DIM, h1: int = 64, h2: int = 64, seed: int = 7) -> "PolicyNet":
        rng = np.random.default_rng(seed)
        w0 = (rng.standard_normal((dim, h1)) * np.sqrt(2.0 / dim)).astype(np.float32)
        b0 = np.zeros(h1, dtype=np.float32)
        w1 = (rng.standard_normal((h1, h2)) * np.sqrt(2.0 / h1)).astype(np.float32)
        b1 = np.zeros(h2, dtype=np.float32)
        w2 = (rng.standard_normal((h2, 3)) * np.sqrt(1.0 / h2)).astype(np.float32)
        b2 = np.zeros(3, dtype=np.float32)
        net = PolicyNet(w0, b0, w1, b1, w2, b2)
        net.mean = np.zeros(dim, dtype=np.float32)
        net.std = np.ones(dim, dtype=np.float32)
        return net

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """x: (D,) or (N, D). Returns (logits, h2 activation)."""
        x = (x - self.mean) / self.std
        z0 = x @ self.w0 + self.b0
        a0 = np.tanh(z0)
        z1 = a0 @ self.w1 + self.b1
        a1 = np.tanh(z1)
        logits = a1 @ self.w2 + self.b2
        return logits, a1

    def probs(self, x: np.ndarray) -> np.ndarray:
        logits, _ = self.forward(x)
        z = logits - logits.max(axis=-1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=-1, keepdims=True)

    def choose(self, x: np.ndarray, mask: np.ndarray) -> tuple[int, np.ndarray]:
        p = self.probs(x) * mask
        total = float(p.sum())
        if total <= 0.0:
            return 0, np.ones(3, dtype=np.float32) / 3.0
        p = p / total
        return int(np.argmax(p)), p

    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path,
            w0=self.w0, b0=self.b0, w1=self.w1, b1=self.b1, w2=self.w2, b2=self.b2,
            mean=self.mean, std=self.std,
        )

    @staticmethod
    def load(path: str | Path) -> "PolicyNet | None":
        p = Path(path)
        if not p.exists():
            return None
        try:
            d = np.load(p)
            mean = d["mean"] if "mean" in d.files else None
            std = d["std"] if "std" in d.files else None
            net = PolicyNet(d["w0"], d["b0"], d["w1"], d["b1"], d["w2"], d["b2"], mean, std)
            if net.w0.shape[0] != FEATURE_DIM:
                return None
            return net
        except Exception:
            return None
