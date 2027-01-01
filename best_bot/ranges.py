"""6-max 100bb No-Limit Hold'em preflop hand rankings, charts, and dynamic opponent ranges."""
from __future__ import annotations

RANKS = "23456789TJQKA"
RANK_VAL = {r: i for i, r in enumerate(RANKS)}

# All 169 canonical hands ordered roughly from strongest (AA) to weakest (32o)
# calibrated for 6-max 100bb NLHE playability & equity realization.
HAND_ORDER_169 = [
    "AA", "KK", "QQ", "JJ", "AKs", "TT", "AQs", "AJs", "KQs", "AKo",
    "99", "ATs", "KJs", "QJs", "JTs", "AQo", "88", "KTs", "QTs", "AJo",
    "A9s", "KQo", "T9s", "77", "A8s", "A5s", "K9s", "J9s", "98s", "ATo",
    "A4s", "A7s", "Q9s", "KJo", "66", "A6s", "A3s", "T8s", "87s", "QJo",
    "A2s", "K8s", "76s", "JTo", "KTo", "55", "K7s", "K6s", "97s", "65s",
    "Q8s", "QTo", "J8s", "A9o", "54s", "K5s", "44", "T9o", "86s", "K4s",
    "A8o", "75s", "K3s", "Q7s", "98o", "T7s", "64s", "K2s", "Q6s", "J7s",
    "33", "A7o", "A5o", "53s", "K9o", "Q5s", "85s", "J9o", "43s", "Q9o",
    "A6o", "A4o", "22", "87o", "Q4s", "T8o", "74s", "96s", "63s", "Q3s",
    "A3o", "76o", "J6s", "Q2s", "52s", "A2o", "J5s", "T6s", "84s", "97o",
    "65o", "42s", "J4s", "54o", "K8o", "J3s", "73s", "95s", "J2s", "T5s",
    "32s", "62s", "86o", "K7o", "T4s", "83s", "Q8o", "K6o", "T3s", "94s",
    "75o", "T2s", "K5o", "82s", "93s", "J8o", "64o", "K4o", "92s", "72s",
    "53o", "T7o", "K3o", "Q7o", "43o", "85o", "K2o", "Q6o", "74o", "J7o",
    "96o", "63o", "Q5o", "52o", "Q4o", "84o", "J6o", "Q3o", "42o", "T6o",
    "Q2o", "73o", "J5o", "95o", "62o", "J4o", "32o", "83o", "T5o", "J3o",
    "94o", "T4o", "82o", "J2o", "93o", "T3o", "72o", "92o", "T2o",
]

# Rank index 0 (AA) .. 168 (32o)
HAND_RANK = {h: i for i, h in enumerate(HAND_ORDER_169)}

# Combo count per canonical hand (sum = 1326)
_CUM_COMBOS = []
_COMBO_CACHE: dict[str, list[tuple[int, int]]] = {}


def _build_combos() -> None:
    cum = 0
    for h in HAND_ORDER_169:
        r0 = RANK_VAL[h[0]]
        r1 = RANK_VAL[h[1]]
        combos = []
        if len(h) == 2:  # pocket pair (6 combos)
            for s0 in range(4):
                for s1 in range(s0 + 1, 4):
                    combos.append(((r0 << 2) | s0, (r1 << 2) | s1))
        elif h[2] == "s":  # suited (4 combos)
            for s in range(4):
                combos.append(((r0 << 2) | s, (r1 << 2) | s))
        else:  # offsuit (12 combos)
            for s0 in range(4):
                for s1 in range(4):
                    if s0 != s1:
                        combos.append(((r0 << 2) | s0, (r1 << 2) | s1))
        _COMBO_CACHE[h] = combos
        cum += len(combos)
        _CUM_COMBOS.append(cum)


_build_combos()

# All 1326 combos sorted by hand order
ALL_COMBOS_SORTED: list[tuple[int, int]] = []
for _h in HAND_ORDER_169:
    ALL_COMBOS_SORTED.extend(_COMBO_CACHE[_h])

# Range slice cache keyed by top-fraction percentile (1..100)
_RANGE_CACHE: dict[tuple[int, int], list[tuple[int, int]]] = {}


def get_range_combos(low_pct: float, high_pct: float) -> list[tuple[int, int]]:
    """Return combos between top low_pct% and high_pct% of HAND_ORDER_169.
    E.g., (0, 15) = top 15% of all 1326 combos; (10, 45) = middle-strong capped range.
    """
    lp = max(0, min(98, int(round(low_pct))))
    hp = max(lp + 2, min(100, int(round(high_pct))))
    key = (lp, hp)
    if key not in _RANGE_CACHE:
        lo = (1326 * lp) // 100
        hi = max(lo + 6, (1326 * hp) // 100)
        _RANGE_CACHE[key] = ALL_COMBOS_SORTED[lo:hi]
    return _RANGE_CACHE[key]


def hand_key(hole_cards: list[str]) -> str:
    """Convert ['As', 'Kd'] -> 'AKo'."""
    r0 = RANK_VAL[hole_cards[0][0]]
    r1 = RANK_VAL[hole_cards[1][0]]
    s0 = hole_cards[0][1]
    s1 = hole_cards[1][1]
    if r0 == r1:
        return hole_cards[0][0] + hole_cards[1][0]
    if r0 < r1:
        r0, r1 = r1, r0
    return RANKS[r0] + RANKS[r1] + ("s" if s0 == s1 else "o")


def hand_percentile(key: str) -> float:
    """Return cumulative percentage (0..100) of combos stronger than or equal to `key`."""
    idx = HAND_RANK[key]
    return (_CUM_COMBOS[idx] / 1326.0) * 100.0


# Position mapping for 6-max seats:
# 0 = SB, 1 = BB, 2 = UTG, 3 = HJ, 4 = CO, 5 = BTN
POS_NAME = {0: "SB", 1: "BB", 2: "UTG", 3: "HJ", 4: "CO", 5: "BTN"}
# RFI open-raise percentages (top X% of 1326 combos) — solid 6-max 100bb baseline
RFI_PCT = {
    2: 18.0,  # UTG
    3: 24.5,  # HJ
    4: 32.5,  # CO
    5: 48.0,  # BTN
    0: 44.0,  # SB (folded to SB)
}

# Position index for postflop IP/OOP comparison (higher acts later postflop)
POSTFLOP_ORDER = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}


# Specific hand sets for cleaner polarized 3-bet / 4-bet / bluff-jam decisions
FOUR_BET_VALUE = {"AA", "KK", "QQ", "AKs", "AKo"}
FOUR_BET_BLUFF = {"A5s", "A4s", "K5s", "A3s"}
THREE_BET_VALUE = {"AA", "KK", "QQ", "JJ", "AKs", "AKo", "AQs", "TT"}
THREE_BET_BLUFF_IP = {"A5s", "A4s", "A3s", "A2s", "K9s", "Q9s", "76s", "65s", "54s", "K5s"}
THREE_BET_BLUFF_OOP = {"A5s", "A4s", "A3s", "KTs", "QJs", "JTs", "AJo", "KQo", "87s", "76s"}

# Hands that play great as calls vs opens (implied odds / playability)
SPECULATIVE_CALL = {
    "22", "33", "44", "55", "66", "77", "88", "99",
    "65s", "76s", "87s", "98s", "T9s", "JTs", "QJs", "54s",
    "A2s", "A3s", "A4s", "A5s", "A6s", "A7s", "A8s", "A9s",
    "K9s", "KTs", "QTs", "J9s", "T8s", "97s", "86s", "75s",
}

# Extra wide hands to defend in BB vs small BTN/CO/SB opens
BB_DEFEND_EXTRA = {
    "K6s", "K5s", "K4s", "K3s", "K2s", "Q6s", "Q5s", "Q4s", "Q3s", "Q2s",
    "J7s", "J6s", "J5s", "T7s", "T6s", "96s", "85s", "74s", "64s", "53s", "43s",
    "K9o", "Q9o", "J9o", "T9o", "98o", "87o", "76o", "A8o", "A7o", "A5o", "A4o", "A3o", "A2o",
    "K8o", "Q8o",
}


def estimate_preflop_range(
    opp_seat: int,
    history: list[dict],
    opp_vpip: float,
    opp_pfr: float,
    opp_3bet: float,
    bb: int,
) -> tuple[float, float]:
    """Estimate (low_pct, high_pct) preflop range for an opponent based on preflop action
    and observed player stats.
    """
    raises = 0
    opp_action = None
    opp_amt = 0
    opp_raise_num = 0
    for h in history:
        if h["street"] != "preflop":
            break
        act = h["action"]
        if act == "raise":
            raises += 1
        if h["seat"] == opp_seat:
            opp_action = act
            opp_amt = h.get("amount", 0)
            if act == "raise":
                opp_raise_num = raises

    # Base looseness factor relative to ~26% typical VPIP
    looseness = max(0.55, min(2.2, opp_vpip / 0.27))

    if opp_action == "raise":
        if opp_raise_num >= 3:
            # 4-bet+ range: very tight & polarized
            hi = min(14.0, 4.5 + opp_3bet * 35.0)
            return 0.0, hi
        if opp_raise_num == 2:
            # 3-bet range: ~6-15% depending on player
            hi = max(5.0, min(22.0, max(7.0, opp_3bet * 110.0 + 3.0) * (0.85 + 0.15 * looseness)))
            return 0.0, hi
        # First open raise (RFI / iso)
        base = RFI_PCT.get(opp_seat, 26.0)
        pfr_scale = max(0.60, min(1.85, opp_pfr / 0.21))
        hi = max(10.0, min(72.0, base * (0.55 + 0.45 * pfr_scale)))
        # Very large open sizes tighten slightly unless maniac
        if opp_amt >= 5 * bb and opp_pfr < 0.28:
            hi *= 0.80
        return 0.0, hi

    if opp_action == "call":
        if raises == 0:
            # Open limp: capped weak-to-medium range, occasionally slowplayed monsters
            hi = max(35.0, min(92.0, 48.0 * looseness))
            return 4.0, hi
        if raises == 1:
            # Cold call / BB defend vs single raise
            lo = 2.0 if opp_pfr < 0.20 else 3.5
            if opp_seat == 1:  # BB defends wider
                hi = max(25.0, min(88.0, 46.0 * looseness))
            else:
                hi = max(16.0, min(75.0, 28.0 * looseness))
            return lo, hi
        # Call vs 3-bet / 4-bet: condensed strong hands
        lo = 1.5
        hi = max(10.0, min(32.0, 14.0 * looseness))
        return lo, hi

    # BB checked option in limped pot: very wide / random minus top raises
    if opp_seat == 1 and raises == 0:
        return 6.0, 95.0

    # Fallback: general VPIP range
    hi = max(18.0, min(95.0, opp_vpip * 120.0))
    return 0.0, hi
