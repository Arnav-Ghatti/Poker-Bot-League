"""Ultra-fast pure-Python 5/6/7-card hand evaluator, draw & texture analyzer,
range-weighted Monte Carlo equity, and Bayesian likelihood-weighted exact river equity.

Card encoding: c = (rank << 2) | suit, rank in 0..12 (2..A), suit in 0..3 (cdhs).
Score encoding: (category << 20) | packed_kickers, strictly comparable as ints.
  0: High card    1: Pair         2: Two pair     3: Trips
  4: Straight     5: Flush        6: Full house   7: Quads     8: Straight flush
"""
from __future__ import annotations

import random

RANKS = "23456789TJQKA"
SUITS = "cdhs"
RANK_VAL = {r: i for i, r in enumerate(RANKS)}
SUIT_VAL = {s: i for i, s in enumerate(SUITS)}

STR_TO_INT = {r + s: (RANK_VAL[r] << 2) | SUIT_VAL[s] for r in RANKS for s in SUITS}
INT_TO_STR = [r + s for r in RANKS for s in SUITS]
CARD_RBIT = [1 << (c >> 2) for c in range(52)]
CARD_SUIT = [c & 3 for c in range(52)]
CARD_RANK = [c >> 2 for c in range(52)]

# Precompute 13-bit mask lookup tables (8192 entries)
_SIZE = 1 << 13
_POP = [0] * _SIZE
_HIGH = [-1] * _SIZE
_STRAIGHT = [-1] * _SIZE
_TOP5 = [0] * _SIZE
_TOP3 = [0] * _SIZE
_TOP2 = [0] * _SIZE

_WHEEL = (1 << 12) | 0b1111  # A-2-3-4-5

for _m in range(_SIZE):
    _bits = []
    for _r in range(12, -1, -1):
        if _m & (1 << _r):
            _bits.append(_r)
    _POP[_m] = len(_bits)
    if _bits:
        _HIGH[_m] = _bits[0]
    if len(_bits) >= 2:
        _TOP2[_m] = (_bits[0] << 4) | _bits[1]
    if len(_bits) >= 3:
        _TOP3[_m] = (_bits[0] << 8) | (_bits[1] << 4) | _bits[2]
    if len(_bits) >= 5:
        _TOP5[_m] = (
            (_bits[0] << 16)
            | (_bits[1] << 12)
            | (_bits[2] << 8)
            | (_bits[3] << 4)
            | _bits[4]
        )
    elif _bits:
        _v = 0
        for _i, _r in enumerate(_bits):
            _v |= _r << (16 - 4 * _i)
        _TOP5[_m] = _v

    _sh = -1
    for _hi in range(12, 3, -1):
        _stm = 0b11111 << (_hi - 4)
        if (_m & _stm) == _stm:
            _sh = _hi
            break
    if _sh < 0 and (_m & _WHEEL) == _WHEEL:
        _sh = 3
    _STRAIGHT[_m] = _sh

_pop = _POP
_high = _HIGH
_straight = _STRAIGHT
_top5 = _TOP5
_top3 = _TOP3
_top2 = _TOP2
_crbit = CARD_RBIT
_csuit = CARD_SUIT


def to_int(card: str) -> int:
    return STR_TO_INT[card]


def to_ints(cards) -> list[int]:
    m = STR_TO_INT
    return [m[c] for c in cards]


def eval_masks(s0: int, s1: int, s2: int, s3: int) -> int:
    """Evaluate 5, 6, or 7 cards given 4 suit bitmasks."""
    if _pop[s0] >= 5:
        fl = s0
    elif _pop[s1] >= 5:
        fl = s1
    elif _pop[s2] >= 5:
        fl = s2
    elif _pop[s3] >= 5:
        fl = s3
    else:
        fl = 0
    if fl:
        sh = _straight[fl]
        if sh >= 0:
            return (8 << 20) | sh
        return (5 << 20) | _top5[fl]

    all_r = s0 | s1 | s2 | s3
    ab = s0 & s1
    cd = s2 & s3
    a_or_b = s0 | s1
    c_or_d = s2 | s3

    quads = ab & cd
    if quads:
        qr = _high[quads]
        return (7 << 20) | (qr << 4) | _high[all_r ^ (1 << qr)]

    trips = (ab & c_or_d) | (cd & a_or_b)
    pairs = ab | cd | (a_or_b & c_or_d)
    if trips:
        tr = _high[trips]
        rem_p = pairs ^ (1 << tr)
        if rem_p:
            return (6 << 20) | (tr << 4) | _high[rem_p]
        sh = _straight[all_r]
        if sh >= 0:
            return (4 << 20) | sh
        return (3 << 20) | (tr << 8) | _top2[all_r ^ (1 << tr)]

    sh = _straight[all_r]
    if sh >= 0:
        return (4 << 20) | sh

    if pairs:
        p1 = _high[pairs]
        p_rest = pairs ^ (1 << p1)
        if p_rest:
            p2 = _high[p_rest]
            return (2 << 20) | (p1 << 8) | (p2 << 4) | _high[all_r ^ (1 << p1) ^ (1 << p2)]
        return (1 << 20) | (p1 << 12) | _top3[all_r ^ (1 << p1)]

    return _top5[all_r]


def eval_cards(cards: list[int]) -> int:
    s0 = s1 = s2 = s3 = 0
    for c in cards:
        s = c & 3
        b = 1 << (c >> 2)
        if s == 0:
            s0 |= b
        elif s == 1:
            s1 |= b
        elif s == 2:
            s2 |= b
        else:
            s3 |= b
    return eval_masks(s0, s1, s2, s3)


def cards_to_masks(cards: list[int]) -> tuple[int, int, int, int]:
    s0 = s1 = s2 = s3 = 0
    for c in cards:
        s = c & 3
        b = 1 << (c >> 2)
        if s == 0:
            s0 |= b
        elif s == 1:
            s1 |= b
        elif s == 2:
            s2 |= b
        else:
            s3 |= b
    return s0, s1, s2, s3


def score_cat(score: int) -> int:
    return score >> 20


def analyze_board(board: list[int]) -> dict:
    """Analyze community board texture (3, 4, or 5 cards)."""
    n = len(board)
    s0 = s1 = s2 = s3 = 0
    rc = [0] * 13
    ranks = []
    for c in board:
        r = c >> 2
        s = c & 3
        b = 1 << r
        rc[r] += 1
        ranks.append(r)
        if s == 0:
            s0 |= b
        elif s == 1:
            s1 |= b
        elif s == 2:
            s2 |= b
        else:
            s3 |= b
    sc = (_POP[s0], _POP[s1], _POP[s2], _POP[s3])
    max_suit = max(sc)
    flush_suit = sc.index(max_suit) if max_suit >= 3 else -1
    max_rc = max(rc)
    paired = max_rc >= 2
    trips_board = max_rc >= 3
    two_pair_board = sum(1 for x in rc if x >= 2) >= 2
    all_r = s0 | s1 | s2 | s3
    uniq_sorted = sorted(set(ranks), reverse=True)
    high_r = uniq_sorted[0]
    low_r = uniq_sorted[-1]

    max_conn = 0
    for lo in range(0, 9):
        w = 0b11111 << lo
        cnt = _POP[all_r & w]
        if cnt > max_conn:
            max_conn = cnt
    wheel_cnt = _POP[all_r & _WHEEL]
    if wheel_cnt > max_conn:
        max_conn = wheel_cnt

    wet = 0.0
    if max_suit == 3:
        wet += 0.35 if n == 3 else 0.25
    elif max_suit == 2:
        wet += 0.18
    elif max_suit >= 4:
        wet += 0.45
    if max_conn >= 4:
        wet += 0.42
    elif max_conn == 3:
        wet += 0.26
    elif max_conn == 2:
        wet += 0.08
    if high_r <= 9 and not paired:
        wet += 0.10
    if paired:
        wet -= 0.15
    if max_suit == 1 and max_conn <= 2 and high_r >= 10:
        wet -= 0.10
    wet = max(0.0, min(1.0, wet))

    return {
        "n": n,
        "s_masks": (s0, s1, s2, s3),
        "all_r": all_r,
        "rc": rc,
        "ranks_desc": uniq_sorted,
        "high": high_r,
        "low": low_r,
        "max_suit": max_suit,
        "flush_suit": flush_suit,
        "monotone": max_suit >= 3 and n == 3,
        "flush_possible": max_suit >= 3,
        "four_flush": max_suit >= 4,
        "two_tone": max_suit == 2,
        "rainbow": max_suit == 1,
        "paired": paired,
        "trips_board": trips_board,
        "two_pair_board": two_pair_board,
        "max_conn": max_conn,
        "straight_possible": max_conn >= 3,
        "four_straight": max_conn >= 4,
        "wet": wet,
    }


def analyze_hand(hole: list[int], board: list[int], binfo: dict | None = None) -> dict:
    """Classify hero's made hand strength and draws relative to the board."""
    if binfo is None:
        binfo = analyze_board(board)
    score = eval_cards(hole + board)
    cat = score >> 20
    hr0, hr1 = sorted((hole[0] >> 2, hole[1] >> 2), reverse=True)
    hs0, hs1 = hole[0] & 3, hole[1] & 3
    pocket = hr0 == hr1
    br = binfo["ranks_desc"]
    bhigh = br[0]
    brc = binfo["rc"]

    board_score = eval_masks(*binfo["s_masks"])
    board_cat = board_score >> 20

    is_overpair = False
    is_top_pair = False
    is_second_pair = False
    is_bottom_or_under_pair = False
    tp_kicker = -1
    if cat == 1 and board_cat == 0:
        pr = (score >> 12) & 0xF
        if pocket and pr > bhigh:
            is_overpair = True
        elif pr == bhigh:
            is_top_pair = True
            tp_kicker = hr1 if hr0 == pr else hr0
        elif len(br) >= 2 and pr == br[1]:
            is_second_pair = True
        else:
            is_bottom_or_under_pair = True
    elif cat == 2 and board_cat == 1:
        if pocket and hr0 > bhigh:
            is_overpair = True
        elif hr0 == bhigh or hr1 == bhigh:
            is_top_pair = True
            tp_kicker = hr1 if hr0 == bhigh else hr0
        else:
            is_second_pair = True

    is_two_pair_real = (cat == 2 and board_cat == 0)
    is_set = (cat == 3 and pocket and brc[hr0] == 1)
    is_trips = (cat == 3 and board_cat == 1 and not pocket and (brc[hr0] == 2 or brc[hr1] == 2))

    fd = False
    nut_fd = False
    bdfd = False
    flush_blocker = False
    if len(board) < 5:
        s_masks = binfo["s_masks"]
        for s in range(4):
            h_in_s = (1 if hs0 == s else 0) + (1 if hs1 == s else 0)
            if h_in_s == 0:
                continue
            total_s = _POP[s_masks[s]] + h_in_s
            if total_s == 4 and cat < 5:
                fd = True
                if (hole[0] >> 2 == 12 and hs0 == s) or (hole[1] >> 2 == 12 and hs1 == s):
                    nut_fd = True
                elif (s_masks[s] & (1 << 12)) and ((hole[0] >> 2 == 11 and hs0 == s) or (hole[1] >> 2 == 11 and hs1 == s)):
                    nut_fd = True
            elif total_s == 3 and len(board) == 3 and cat < 5:
                bdfd = True

    if binfo["flush_possible"] and cat < 5:
        fs = binfo["flush_suit"]
        sm = binfo["s_masks"][fs]
        if (hs0 == fs and hr0 >= 11) or (hs1 == fs and hr1 >= 11):
            flush_blocker = True
        elif (hs0 == fs and hr0 == 10 and (sm & (1 << 12)) and (sm & (1 << 11))):
            flush_blocker = True

    oesd = False
    gutshot = False
    bdsd = False
    if len(board) < 5 and cat < 4:
        all_r = binfo["all_r"] | (1 << hr0) | (1 << hr1)
        str_outs = 0
        for r in range(13):
            if not (all_r & (1 << r)):
                if _STRAIGHT[all_r | (1 << r)] >= 0:
                    str_outs += 1
        if str_outs >= 2:
            oesd = True
        elif str_outs == 1:
            gutshot = True
        elif len(board) == 3:
            b_only = binfo["all_r"]
            for lo in range(0, 9):
                w = 0b11111 << lo
                if _POP[all_r & w] == 3 and _POP[b_only & w] < 3:
                    bdsd = True
                    break

    nut_flush = False
    if cat == 5:
        fl_s = binfo["flush_suit"]
        if fl_s >= 0:
            if (hs0 == fl_s and hr0 == 12) or (hs1 == fl_s and hr1 == 12):
                nut_flush = True
            elif (binfo["s_masks"][fl_s] & (1 << 12)) and (
                (hs0 == fl_s and hr0 == 11) or (hs1 == fl_s and hr1 == 11)
            ):
                nut_flush = True

    overcards = (1 if hr0 > bhigh else 0) + (1 if hr1 > bhigh else 0) if not pocket else (2 if hr0 > bhigh else 0)
    strong_draw = fd and (oesd or gutshot or overcards >= 1 or nut_fd)
    playing_board = (score == board_score)

    return {
        "score": score,
        "cat": cat,
        "board_cat": board_cat,
        "playing_board": playing_board,
        "pocket": pocket,
        "hr0": hr0,
        "hr1": hr1,
        "overcards": overcards,
        "is_overpair": is_overpair,
        "is_top_pair": is_top_pair,
        "tp_kicker": tp_kicker,
        "is_second_pair": is_second_pair,
        "is_bottom_pair": is_bottom_or_under_pair,
        "is_two_pair": is_two_pair_real,
        "is_set": is_set,
        "is_trips": is_trips,
        "nut_flush": nut_flush,
        "fd": fd,
        "nut_fd": nut_fd,
        "bdfd": bdfd,
        "oesd": oesd,
        "gutshot": gutshot,
        "bdsd": bdsd,
        "strong_draw": strong_draw,
        "any_draw": fd or oesd or gutshot,
        "flush_blocker": flush_blocker,
    }


def river_weighted_equity(
    hole: list[int],
    board: list[int],
    opp_combos: list[tuple[int, int]],
    binfo: dict,
    action_type: str = "neutral",
    bluff_w: float = 0.20,
    is_loose: bool = False,
) -> tuple[float, float, float]:
    """Exact heads-up river equity with Bayesian likelihood weighting per combo.

    action_type:
      "raise"     : opponent raised river (highly polarized!)
      "bet_big"   : opponent bet >= 70% pot
      "bet_med"   : opponent bet 35-70% pot
      "bet_small" : opponent bet < 35% pot
      "check"     : opponent checked (capped!)
      "neutral"   : unweighted exact equity

    Returns (equity, strong_frac, air_frac).
    """
    bs0, bs1, bs2, bs3 = binfo["s_masks"]
    board_score = eval_masks(bs0, bs1, bs2, bs3)
    board_cat = board_score >> 20
    bhigh = binfo["high"]
    dead = (1 << hole[0]) | (1 << hole[1])
    for c in board:
        dead |= 1 << c

    ms0, ms1, ms2, ms3 = bs0, bs1, bs2, bs3
    for c in hole:
        s = c & 3
        b = 1 << (c >> 2)
        if s == 0:
            ms0 |= b
        elif s == 1:
            ms1 |= b
        elif s == 2:
            ms2 |= b
        else:
            ms3 |= b
    me = eval_masks(ms0, ms1, ms2, ms3)

    crbit = _crbit
    csuit = _csuit
    ev = eval_masks
    wins = 0.0
    ties = 0.0
    tot = 0.0
    strong_w = 0.0
    air_w = 0.0

    # Fast weight table selection
    use_bayes = (action_type != "neutral") and not is_loose

    for i in range(len(opp_combos)):
        c0, c1 = opp_combos[i]
        if dead & ((1 << c0) | (1 << c1)):
            continue
        os0, os1, os2, os3 = bs0, bs1, bs2, bs3
        s = csuit[c0]
        b = crbit[c0]
        if s == 0:
            os0 |= b
        elif s == 1:
            os1 |= b
        elif s == 2:
            os2 |= b
        else:
            os3 |= b
        s = csuit[c1]
        b = crbit[c1]
        if s == 0:
            os0 |= b
        elif s == 1:
            os1 |= b
        elif s == 2:
            os2 |= b
        else:
            os3 |= b
        op = ev(os0, os1, os2, os3)
        ocat = op >> 20
        is_air = (ocat == 0 or op == board_score)
        # Classify relative opponent strength cleanly
        if ocat >= 4 or (ocat == 3 and board_cat < 3) or (ocat == 2 and board_cat == 0):
            tier = 3  # strong value (2p+ / trips / straight / flush / boat+)
        elif (ocat == 1 and board_cat == 0) or (ocat == 2 and board_cat == 1):
            r0 = c0 >> 2
            r1 = c1 >> 2
            if r0 == r1 and r0 > bhigh:
                tier = 3  # overpair
            elif r0 == bhigh or r1 == bhigh:
                k = r1 if r0 == bhigh else r0
                tier = 2 if k >= 9 else 1  # good TP vs weak TP
            else:
                tier = 1  # medium / weak pair
        elif is_air:
            tier = 0  # air / playing the board
        else:
            tier = 1

        if use_bayes:
            if action_type == "raise":
                if tier == 3:
                    w = 1.0
                elif tier == 2:
                    w = 0.22
                elif tier == 1:
                    w = 0.04
                else:
                    w = bluff_w * 0.90
            elif action_type == "bet_big":
                if tier == 3:
                    w = 1.0
                elif tier == 2:
                    w = 0.45
                elif tier == 1:
                    w = 0.10
                else:
                    w = bluff_w
            elif action_type == "bet_med":
                if tier == 3:
                    w = 0.95
                elif tier == 2:
                    w = 0.78
                elif tier == 1:
                    w = 0.25
                else:
                    w = bluff_w * 0.85
            elif action_type == "bet_small":
                if tier == 3:
                    w = 0.80
                elif tier == 2:
                    w = 0.90
                elif tier == 1:
                    w = 0.55
                else:
                    w = bluff_w * 0.55
            elif action_type == "check":
                if tier == 3:
                    w = 0.28
                elif tier == 2:
                    w = 0.65
                else:
                    w = 1.0
            else:
                w = 1.0
        else:
            w = 1.0

        if me > op:
            wins += w
        elif me == op:
            ties += w
        if tier == 3:
            strong_w += w
        elif tier == 0:
            air_w += w
        tot += w

    if tot <= 0.0:
        return 0.5, 0.2, 0.3
    return (wins + 0.5 * ties) / tot, strong_w / tot, air_w / tot


def river_exact_equity(
    hole: list[int],
    board: list[int],
    opp_combos: list[tuple[int, int]],
    opp_weights: list[float] | None = None,
) -> tuple[float, float, float]:
    """Unweighted exact HU river equity (retained for compatibility/tests)."""
    binfo = analyze_board(board)
    return river_weighted_equity(hole, board, opp_combos, binfo, action_type="neutral")


def range_equity_mc(
    hole: list[int],
    board: list[int],
    opp_ranges: list[list[tuple[int, int]]],
    sims: int = 250,
    rng: random.Random | None = None,
) -> float:
    """Fast Monte Carlo equity against 1..5 opponents with estimated hand ranges."""
    if rng is None:
        rng = random
    randrange = rng.randrange
    ev = eval_masks
    crbit = _crbit
    csuit = _csuit

    n_opp = len(opp_ranges)
    need = 5 - len(board)

    dead_base = (1 << hole[0]) | (1 << hole[1])
    for c in board:
        dead_base |= 1 << c
    deck = [c for c in range(52) if not (dead_base & (1 << c))]
    nd = len(deck)

    bs0, bs1, bs2, bs3 = cards_to_masks(board)
    hs0, hs1, hs2, hs3 = bs0, bs1, bs2, bs3
    for c in hole:
        s = c & 3
        b = 1 << (c >> 2)
        if s == 0:
            hs0 |= b
        elif s == 1:
            hs1 |= b
        elif s == 2:
            hs2 |= b
        else:
            hs3 |= b

    filtered = []
    for combos in opp_ranges:
        fc = [(a, b) for a, b in combos if not (dead_base & ((1 << a) | (1 << b)))]
        if not fc:
            fc = None
        filtered.append(fc)

    flens = [len(fc) if fc is not None else 0 for fc in filtered]

    if need == 0 and n_opp == 1 and filtered[0] is not None:
        eq, _, _ = river_exact_equity(hole, board, filtered[0])
        return eq

    wins = 0.0
    for _ in range(sims):
        dead = dead_base
        rs0 = rs1 = rs2 = rs3 = 0
        if need == 2:
            i1 = randrange(nd)
            c1 = deck[i1]
            i2 = randrange(nd - 1)
            if i2 >= i1:
                i2 += 1
            c2 = deck[i2]
            dead |= (1 << c1) | (1 << c2)
            s = csuit[c1]
            b = crbit[c1]
            if s == 0:
                rs0 |= b
            elif s == 1:
                rs1 |= b
            elif s == 2:
                rs2 |= b
            else:
                rs3 |= b
            s = csuit[c2]
            b = crbit[c2]
            if s == 0:
                rs0 |= b
            elif s == 1:
                rs1 |= b
            elif s == 2:
                rs2 |= b
            else:
                rs3 |= b
        elif need == 1:
            c1 = deck[randrange(nd)]
            dead |= 1 << c1
            s = csuit[c1]
            b = crbit[c1]
            if s == 0:
                rs0 |= b
            elif s == 1:
                rs1 |= b
            elif s == 2:
                rs2 |= b
            else:
                rs3 |= b

        me = ev(hs0 | rs0, hs1 | rs1, hs2 | rs2, hs3 | rs3)
        obs0 = bs0 | rs0
        obs1 = bs1 | rs1
        obs2 = bs2 | rs2
        obs3 = bs3 | rs3

        tied = False
        lost = False
        for oi in range(n_opp):
            fc = filtered[oi]
            if fc is not None:
                fl = flens[oi]
                a = b_c = -1
                for _try in range(12):
                    ca, cb = fc[randrange(fl)]
                    if not (dead & ((1 << ca) | (1 << cb))):
                        a, b_c = ca, cb
                        break
                if a < 0:
                    while True:
                        ca = deck[randrange(nd)]
                        if not (dead & (1 << ca)):
                            break
                    dead |= 1 << ca
                    while True:
                        cb = deck[randrange(nd)]
                        if not (dead & (1 << cb)):
                            break
                    dead |= 1 << cb
                    a, b_c = ca, cb
                else:
                    dead |= (1 << a) | (1 << b_c)
            else:
                while True:
                    a = deck[randrange(nd)]
                    if not (dead & (1 << a)):
                        break
                dead |= 1 << a
                while True:
                    b_c = deck[randrange(nd)]
                    if not (dead & (1 << b_c)):
                        break
                dead |= 1 << b_c

            os0, os1, os2, os3 = obs0, obs1, obs2, obs3
            s = csuit[a]
            bm = crbit[a]
            if s == 0:
                os0 |= bm
            elif s == 1:
                os1 |= bm
            elif s == 2:
                os2 |= bm
            else:
                os3 |= bm
            s = csuit[b_c]
            bm = crbit[b_c]
            if s == 0:
                os0 |= bm
            elif s == 1:
                os1 |= bm
            elif s == 2:
                os2 |= bm
            else:
                os3 |= bm

            op = ev(os0, os1, os2, os3)
            if op > me:
                lost = True
                break
            elif op == me:
                tied = True

        if not lost:
            wins += 0.5 if tied else 1.0

    return wins / sims
