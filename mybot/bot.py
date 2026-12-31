"""Competitive 6-max NLHE bot (v6) for the College Poker Bot League.

v6 fixes over v5:
- Opponent types are mutually exclusive: adds is_tag (tight-aggressive), and a tight
  player with high AF is no longer labeled both nit and maniac.
- Postflop range narrowing respects is_tag / is_nit correctly after big raises.
- River strong-hand call override has an equity sanity check, so we do not blindly
  call off when Bayesian equity is far below pot odds.
- Non-fixed RNG seed and faster opponent-type detection.
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import numpy as np

from nn_policy import PolicyNet, build_features, legal_mask

from eval_fast import (
    analyze_board,
    analyze_hand,
    range_equity_mc,
    river_weighted_equity,
    to_ints,
)
from pokerbot import Bot, State, all_in, call, check, fold, raise_to, run
from ranges import (
    BB_DEFEND_EXTRA,
    RANK_VAL,
    FOUR_BET_BLUFF,
    FOUR_BET_VALUE,
    POSTFLOP_ORDER,
    RFI_PCT,
    SPECULATIVE_CALL,
    THREE_BET_BLUFF_IP,
    THREE_BET_BLUFF_OOP,
    THREE_BET_VALUE,
    estimate_preflop_range,
    get_range_combos,
    hand_key,
    hand_percentile,
)
from tracker import OppStats, PlayerTracker


def _safe_int(val: float) -> int:
    if val != val:
        return 0
    return int(round(val))


# Preflop playability tuning (lower percentile = stronger).
# Values can be overridden per bot via params.json in the bot folder.
_PARAMS_PATH = Path(__file__).resolve().parent / "params.json"
_PARAMS = {}
if _PARAMS_PATH.exists():
    try:
        _PARAMS = json.loads(_PARAMS_PATH.read_text())
    except Exception:
        _PARAMS = {}

def _p(key, default):
    v = _PARAMS.get(key, default)
    return default if v is None else v

PREFLOP_SUITED_BOOST = float(_p("preflop_suited_boost", 10.0))
PREFLOP_CONN_BOOST = float(_p("preflop_conn_boost", 6.0))
PREFLOP_GAP2_BOOST = float(_p("preflop_gap2_boost", 3.0))
PREFLOP_HIGH_BOOST = float(_p("preflop_high_boost", 4.0))
RAISE_DECAY_K = float(_p("raise_decay_k", 0.45))
THREE_BET_DECAY_K = float(_p("three_bet_decay_k", 0.20))


class PokerBot(Bot):
    def __init__(self) -> None:
        self.bb = 100
        self.sb = 50
        self.n = 6
        self.stack0 = 10_000
        self.rng = random.Random()
        self.tracker = PlayerTracker(bb=100)
        self.my_id: str | None = None
        self.hands_total = 100
        # Tunable behavior knobs (from params.json, with defaults)
        self.aggression = float(_p("aggression", 1.0))
        self.risk_tolerance = float(_p("risk_tolerance", 1.0))
        self.nn_enabled = bool(_p("nn_enabled", True))
        self.nn_threshold = float(_p("nn_threshold", 0.0))
        # v7: neural network policy (optional) and data-collection hooks
        self.nn = PolicyNet.load(Path(__file__).resolve().parent / "weights.npz") if self.nn_enabled else None
        self.record_samples = False
        self.explore = float(_p("explore", 0.0))
        self.force_behavior_cls: int | None = None
        self.samples: list[dict] = []
        self._hand_records: list[dict] = []
        self._cur_seat = 0

    def on_start(self, info: dict) -> None:
        self.bb = int(info.get("big_blind", 100))
        self.sb = int(info.get("small_blind", 50))
        self.n = int(info.get("players", 6))
        self.stack0 = int(info.get("starting_stack", 10_000))
        self.hands_total = int(info.get("hands", 100))
        self.my_id = info.get("you")
        self.tracker = PlayerTracker(bb=self.bb)
        self.tracker.my_id = self.my_id

    def on_hand_start(self, hand: dict) -> None:
        self._cur_seat = int(hand.get("seat", 0))
        self._hand_records = []

    def on_hand_end(self, result: dict) -> None:
        try:
            self.tracker.update_hand(result)
        except Exception as e:
            print(f"tracker error: {e!r}", file=sys.stderr)
        if self.record_samples and self._hand_records:
            pay = result.get("payoffs") or []
            payoff_bb = (pay[self._cur_seat] / self.bb) if self._cur_seat < len(pay) else 0.0
            for rec in self._hand_records:
                rec["payoff"] = float(payoff_bb)
                self.samples.append(rec)
        self._hand_records = []

    # ---------- helpers ----------

    def _safe_raise(self, s: State, target: float) -> dict:
        if not s.can_raise:
            return check() if s.can_check else call()
        amt = _safe_int(target)
        lo, hi = s.min_raise, s.max_raise
        if amt <= lo:
            return raise_to(lo)
        if amt >= hi:
            return raise_to(hi)
        return raise_to(amt)

    def _bet_pot_frac(self, s: State, frac: float, jam_thresh: float = 0.72) -> dict:
        if not s.can_raise:
            return check() if s.can_check else call()
        eff_pot = s.pot + s.to_call
        target = s.my_bet + s.to_call + eff_pot * frac * self.aggression
        if target >= s.my_bet + s.my_stack * jam_thresh:
            return raise_to(s.max_raise)
        return self._safe_raise(s, target)

    def _opp_stat(self, s: State, seat: int) -> OppStats:
        players = s.get("players") or []
        if 0 <= seat < len(players):
            return self.tracker.get(players[seat])
        return OppStats()

    def _active_opponents(self, s: State) -> list[int]:
        return [i for i in range(self.n) if i != s.seat and not s.folded[i]]

    def _is_ip(self, my_seat: int, opps: list[int]) -> bool:
        my_ord = POSTFLOP_ORDER.get(my_seat, my_seat)
        return all(my_ord > POSTFLOP_ORDER.get(o, o) for o in opps)

    def _river_missed_draw(self, s: State, hinfo: dict) -> bool:
        """True when we had a flush/straight draw on the turn and missed it on the river."""
        if s.street != "river" or hinfo.get("cat", 0) != 0:
            return False
        board = to_ints(s.board)
        if len(board) < 4:
            return False
        turn_board = board[:4]
        turn_binfo = analyze_board(turn_board)
        turn_hinfo = analyze_hand(to_ints(s.hole_cards), turn_board, turn_binfo)
        return bool(turn_hinfo.get("fd") or turn_hinfo.get("oesd") or turn_hinfo.get("gutshot"))

    def _sim_budget(self, s: State) -> int:
        tb = s.get("time_bank_ms", 10_000)
        hands_left = max(1, self.hands_total - s.hand)
        if tb < 900:
            return 30
        if tb < 2000:
            return 80
        if tb < 4000:
            return 180
        per_hand = tb / hands_left
        if per_hand < 40:
            return 140
        if per_hand < 70:
            return 280
        return 420

    def _parse_history(self, s: State) -> dict:
        """Reconstruct exact running pot and per-opponent postflop actions across all streets."""
        n = self.n
        pot = self.sb + self.bb
        street_bets = [0] * n
        if n >= 2:
            street_bets[0] = self.sb
            street_bets[1] = self.bb
        cur_street = "preflop"
        pfa = -1
        prev_street_aggr = -1
        opp_post_raises = [0] * n
        opp_post_calls = [0] * n
        opp_big_bet = [False] * n
        opp_river_bet = [False] * n
        opp_river_raised = [False] * n

        # Current street summary
        cur_bets = 0
        last_aggr = -1
        hero_bet_cur = False
        hero_was_raised_cur = False
        opp_checked_cur = False
        opp_checked_all_cur = True
        last_street_aggr = {"preflop": -1, "flop": -1, "turn": -1, "river": -1}

        for h in s.history:
            st = h["street"]
            seat = h["seat"]
            act = h["action"]
            if st != cur_street:
                cur_street = st
                street_bets = [0] * n

            if act == "call":
                amt = h.get("amount", 0)
                if amt > 0:
                    street_bets[seat] += amt
                    pot += amt
                if st != "preflop":
                    opp_post_calls[seat] += 1
            elif act == "raise":
                target = h.get("amount", street_bets[seat])
                add = max(0, target - street_bets[seat])
                pot_before = max(self.bb, pot)
                street_bets[seat] = target
                pot += add
                last_street_aggr[st] = seat
                if st == "preflop":
                    pfa = seat
                else:
                    opp_post_raises[seat] += 1
                    if add >= 0.72 * pot_before:
                        opp_big_bet[seat] = True
                    if st == "river":
                        if opp_river_bet[seat] or (st == s.street and cur_bets >= 1):
                            opp_river_raised[seat] = True
                        opp_river_bet[seat] = True
                if st == s.street:
                    cur_bets += 1
                    last_aggr = seat
                    opp_checked_all_cur = False
                    if seat == s.seat:
                        hero_bet_cur = True
                    elif hero_bet_cur:
                        hero_was_raised_cur = True
            elif act == "check" and st == s.street and seat != s.seat:
                opp_checked_cur = True

        if s.street == "turn":
            prev_street_aggr = last_street_aggr["flop"]
        elif s.street == "river":
            prev_street_aggr = last_street_aggr["turn"]

        pot_before_call = max(self.bb, s.pot - s.to_call)
        bet_frac = s.to_call / pot_before_call if s.to_call > 0 else 0.0

        return {
            "pfa": pfa,
            "prev_aggr": prev_street_aggr,
            "cur_bets": cur_bets,
            "last_aggr": last_aggr,
            "hero_bet_cur": hero_bet_cur,
            "hero_was_raised_cur": hero_was_raised_cur,
            "opp_checked_cur": opp_checked_cur,
            "opp_checked_all_cur": opp_checked_all_cur,
            "bet_frac": bet_frac,
            "opp_post_raises": opp_post_raises,
            "opp_post_calls": opp_post_calls,
            "opp_big_bet": opp_big_bet,
            "opp_river_bet": opp_river_bet,
            "opp_river_raised": opp_river_raised,
        }

    def _table_profile(self, s: State, opps: list[int]) -> dict:
        if not opps:
            return {"n_station": 0, "n_nit": 0, "n_tag": 0, "n_maniac": 0, "avg_vpip": 0.28, "avg_ftcb": 0.44}
        sts = [self._opp_stat(s, o) for o in opps]
        return {
            "n_station": sum(1 for st in sts if st.is_station),
            "n_nit": sum(1 for st in sts if st.is_nit),
            "n_tag": sum(1 for st in sts if st.is_tag),
            "n_maniac": sum(1 for st in sts if st.is_maniac),
            "avg_vpip": sum(st.vpip_r for st in sts) / len(sts),
            "avg_ftcb": sum(st.fold_to_cbet_r for st in sts) / len(sts),
        }

    def _narrow_postflop_range(
        self,
        opp_seat: int,
        low_pct: float,
        high_pct: float,
        ost: OppStats,
        hsum: dict,
    ) -> tuple[float, float]:
        raises = hsum["opp_post_raises"][opp_seat]
        calls = hsum["opp_post_calls"][opp_seat]
        big_bet = hsum["opp_big_bet"][opp_seat]
        river_bet = hsum["opp_river_bet"][opp_seat]

        if ost.is_maniac or ost.is_random_like:
            if raises >= 2:
                return low_pct, max(low_pct + 18.0, high_pct * 0.80)
            return low_pct, high_pct

        if ost.is_nit:
            if raises >= 2:
                return 0.0, max(5.0, min(high_pct * 0.45, 11.0))
            if raises == 1 and (big_bet or river_bet):
                return 0.0, max(6.0, min(high_pct * 0.55, 16.0))
            if raises == 1:
                return 0.0, max(8.0, min(high_pct * 0.68, 22.0))

        if ost.is_tag:
            # TAG raises are value-heavy: tighten more than an unknown player.
            if raises >= 3:
                return 0.0, max(6.0, min(high_pct * 0.40, 14.0))
            if raises == 2:
                return 0.0, max(8.0, min(high_pct * 0.55, 20.0))
            if raises == 1 and (big_bet or river_bet):
                return 0.0, max(10.0, min(high_pct * 0.68, 28.0))
            if raises == 1:
                return 0.0, max(10.0, min(high_pct * 0.75, 32.0))
            if calls >= 2:
                return low_pct, max(low_pct + 15.0, high_pct * 0.78)
            return low_pct, high_pct

        if raises >= 3:
            return 0.0, max(6.0, min(high_pct * 0.42, 15.0))
        if raises == 2:
            return 0.0, max(8.0, min(high_pct * 0.58, 22.0))
        if raises == 1 and big_bet:
            return 0.0, max(12.0, min(high_pct * 0.72, 32.0))
        if calls >= 2:
            return low_pct, max(low_pct + 15.0, high_pct * 0.78)
        return low_pct, high_pct

    # ---------- main entry ----------

    def act(self, s: State) -> dict:
        if s.street == "preflop":
            return self._act_preflop(s)
        return self._act_postflop(s)

    # ---------- PREFLOP ----------

    def _preflop_play_pct(self, hk: str, pct: float) -> float:
        boost = 0.0
        if len(hk) == 3 and hk[2] == "s":
            boost += PREFLOP_SUITED_BOOST
        if len(hk) >= 2 and hk[0] != hk[1]:
            r0 = RANK_VAL[hk[0]]
            r1 = RANK_VAL[hk[1]]
            gap = abs(r0 - r1)
            if gap == 1:
                boost += PREFLOP_CONN_BOOST
            elif gap == 2:
                boost += PREFLOP_GAP2_BOOST
            if min(r0, r1) >= RANK_VAL["T"]:
                boost += PREFLOP_HIGH_BOOST
        return max(0.0, pct - boost)

    def _is_connector(self, hk: str, max_gap: int = 1) -> bool:
        if len(hk) < 2 or hk[0] == hk[1]:
            return False
        gap = abs(RANK_VAL[hk[0]] - RANK_VAL[hk[1]])
        return gap <= max_gap

    def _act_preflop(self, s: State) -> dict:
        bb = self.bb
        hk = hand_key(s.hole_cards)
        pct = hand_percentile(hk)
        ppct = self._preflop_play_pct(hk, pct)
        seat = s.seat
        opps = self._active_opponents(s)

        raises = 0
        limpers = 0
        callers_after_raise = 0
        first_raiser = -1
        last_raiser = -1
        last_raise_amt = bb
        for h in s.history:
            if h["street"] != "preflop":
                break
            act = h["action"]
            hs = h["seat"]
            if act == "raise":
                raises += 1
                last_raiser = hs
                last_raise_amt = h.get("amount", last_raise_amt)
                if raises == 1:
                    first_raiser = hs
            elif act == "call":
                if raises == 0:
                    limpers += 1
                else:
                    callers_after_raise += 1

        pre_order = [2, 3, 4, 5, 0, 1]
        my_idx = pre_order.index(seat)
        behind = [o for o in pre_order[my_idx + 1:] if not s.folded[o]]
        behind_prof = self._table_profile(s, behind)
        all_prof = self._table_profile(s, opps)

        # Case 1: Unopened pot
        if raises == 0 and limpers == 0:
            if seat == 1:
                return check()
            base_rfi = RFI_PCT.get(seat, 24.0)  # v10: play easy, fold more
            if behind and all(self._opp_stat(s, o).is_nit for o in behind):
                base_rfi = min(74.0, base_rfi + 16.0)
            elif behind_prof["n_station"] >= 1 and seat in (4, 5, 0):
                base_rfi = max(20.0, base_rfi - 5.0)

            open_bb = 2.5 if seat in (4, 5) else 3.0 if seat == 0 else 2.75
            if behind_prof["n_station"] >= 1:
                # Stations call big opens just as much as small ones -> extract maximum EV!
                if pct <= 10.0:
                    open_bb = 4.5
                elif pct <= 20.0:
                    open_bb = 3.75
                else:
                    open_bb = 3.0

            if ppct <= base_rfi * self.risk_tolerance:
                return self._safe_raise(s, open_bb * bb)
            return check() if s.can_check else fold()

        # Case 2: Limped pot
        if raises == 0 and limpers >= 1:
            iso_pct = RFI_PCT.get(seat, 24.0)  # v10: play easy, fold more
            if seat == 1:
                iso_pct = 18.0
            has_station = all_prof["n_station"] >= 1
            if has_station:
                iso_pct = min(28.0, iso_pct * 0.92)
            is_oop = seat in (0, 1)
            iso_size = (3.5 + 1.0 * limpers + (0.75 if is_oop else 0.0)) * bb
            if has_station:
                if pct <= 8.0:
                    iso_size += 2.0 * bb
                elif pct <= 16.0:
                    iso_size += 1.0 * bb

            if ppct <= iso_pct * self.risk_tolerance:
                return self._safe_raise(s, iso_size)
            if s.can_check:
                return check()
            if seat == 0 and (ppct <= 52.0 or hk in SPECULATIVE_CALL or (hk.endswith('s') and s.to_call <= 2 * bb)):
                return call()
            if hk in SPECULATIVE_CALL and s.to_call <= bb:
                return call()
            if seat == 5 and pct <= 36.0 and s.to_call <= bb:
                return call()
            if (hk.endswith('s') or self._is_connector(hk, 2)) and s.to_call <= bb and s.my_stack >= s.to_call * 10:
                return call()
            return fold()

        # Case 3: Facing a single open raise
        if raises == 1:
            raiser_st = self._opp_stat(s, first_raiser)
            is_steal = first_raiser in (4, 5, 0)
            is_ip = POSTFLOP_ORDER.get(seat, seat) > POSTFLOP_ORDER.get(first_raiser, first_raiser)
            raise_bb = last_raise_amt / bb
            pot_odds = s.to_call / max(1, s.pot + s.to_call)

            val_3b = hk in THREE_BET_VALUE or (pct <= 6.5 and raise_bb < 7.0)
            if raiser_st.is_nit and hk in ("TT", "AQs"):
                val_3b = False
            if (raiser_st.is_station or raiser_st.is_maniac) and raise_bb < 7.0 and (pct <= 13.0 or hk in ("AQo", "AJs", "KQs")):
                val_3b = True

            bluff_3b = False  # v10: no 3-bet bluffs, play easy

            if val_3b or bluff_3b:
                mult = 3.0 if is_ip else 3.8
                if raiser_st.is_station or raiser_st.is_random_like:
                    mult = 4.0 if is_ip else 4.5
                    target = max(s.min_raise, last_raise_amt * mult + callers_after_raise * last_raise_amt)
                else:
                    target = max(s.min_raise, last_raise_amt * mult + callers_after_raise * min(last_raise_amt, 5 * bb))
                    if hk not in ("AA", "KK", "AKs"):
                        target = min(target, 26.0 * bb)
                if target >= s.my_bet + s.my_stack * 0.65:
                    return all_in() if s.can_raise else call()
                return self._safe_raise(s, target)

            if raise_bb >= 7.0:
                # v9: only true premiums (or a top-5% hand vs a 12bb-or-less open)
                # call an all-in sized open; KQo/KJs/AJo no longer qualify.
                if hk in ("AA", "KK", "QQ", "AKs", "AKo") or (pct <= 5.0 and raise_bb <= 12.0):
                    return call()
                return fold()

            # Slightly tighter OOP vs EP opens to avoid reverse implied odds
            call_pct = 32.0 if is_ip else 20.0  # v10: tighter calling
            if first_raiser == 2 and not is_ip and seat != 1:
                call_pct = 16.0
            if raiser_st.is_nit:
                call_pct *= 0.70
            elif is_steal:
                call_pct += 6.0
            if raiser_st.is_maniac or raiser_st.is_random_like:
                call_pct += 9.0

            if seat == 1:
                if raise_bb <= 2.6:
                    call_pct = max(call_pct, 48.0 if is_steal else 32.0)
                    if hk in BB_DEFEND_EXTRA and callers_after_raise == 0:
                        return call()
                elif raise_bb <= 3.5:
                    call_pct = max(call_pct, 34.0 if is_steal else 24.0)
                else:
                    call_pct = max(14.0, 22.0 - (raise_bb - 3.5) * 2.5)

            # Exponential decay of hand value as the raise grows
            call_pct = call_pct * math.exp(-RAISE_DECAY_K * max(0.0, raise_bb - 2.5))

            if ppct <= call_pct * self.risk_tolerance and s.to_call <= max(5.5 * bb, 0.25 * s.pot + 2 * bb):
                return call()
            if hk in SPECULATIVE_CALL and s.to_call <= 4.0 * bb and s.my_stack >= s.to_call * 14:
                return call()
            if (hk.endswith('s') or self._is_connector(hk, 2)) and s.to_call <= 2.0 * bb and s.my_stack >= s.to_call * 10:
                return call()
            if pot_odds <= 0.32 and ppct <= 62.0:
                return call()
            return fold()

        # Case 4: Facing a 3-bet
        if raises == 2:
            tb_st = self._opp_stat(s, last_raiser)
            pot_odds = s.to_call / max(1, s.pot + s.to_call)
            is_ip = POSTFLOP_ORDER.get(seat, seat) > POSTFLOP_ORDER.get(last_raiser, last_raiser)

            four_val = hk in FOUR_BET_VALUE
            if tb_st.is_nit and hk == "AKo":
                four_val = False
            if tb_st.is_maniac and hk in ("JJ", "TT", "AQs"):
                four_val = True
            four_bluff = False  # v10: no 4-bet bluffs
            if four_val or four_bluff:
                if s.to_call >= s.my_stack * 0.32 or last_raise_amt >= 28 * bb:
                    return all_in() if s.can_raise else call()
                mult = 2.4 if is_ip else 2.75
                return self._safe_raise(s, last_raise_amt * mult)

            call_pct = 16.0 if is_ip else 12.0  # v10: tighter vs 3-bets
            if tb_st.is_nit:
                call_pct = 7.5
            elif tb_st.is_maniac or tb_st.is_random_like:
                call_pct = 20.0
            # decay with 3-bet size
            three_bet_bb = last_raise_amt / bb
            call_pct = call_pct * math.exp(-0.20 * max(0.0, three_bet_bb - 8.0))
            if s.to_call <= 13 * bb and (ppct <= call_pct * self.risk_tolerance or (hk in ("77", "88", "99", "ATs", "KJs", "QJs", "JTs") and is_ip)):
                return call()
            if s.to_call <= 8 * bb and ppct <= 22.0 and pot_odds <= 0.34:
                return call()
            if pct <= 2.0:
                return call()
            return fold()

        # Case 5: Facing a 4-bet+
        aggr_st = self._opp_stat(s, last_raiser)
        if hk in ("AA", "KK"):
            return all_in() if s.can_raise else call()
        if hk == "AKs" and not aggr_st.is_nit:
            return all_in() if s.can_raise else call()
        if hk == "QQ":
            if aggr_st.is_nit and s.to_call > 45 * bb:
                return fold()
            return all_in() if (aggr_st.is_maniac and s.can_raise) else call()
        if hk == "AKo":
            if aggr_st.is_maniac or s.to_call <= 32 * bb:
                return call()
            return fold()
        if hk == "JJ" and (aggr_st.is_maniac or s.to_call <= 22 * bb):
            return call()
        if s.to_call / max(1, s.pot + s.to_call) <= 0.25 and pct <= 12.0:
            return call()
        return fold()

    # ---------- POSTFLOP ----------

    def _act_postflop(self, s: State) -> dict:
        hole = to_ints(s.hole_cards)
        board = to_ints(s.board)
        binfo = analyze_board(board)
        hinfo = analyze_hand(hole, board, binfo)
        opps = self._active_opponents(s)
        n_opp = max(1, len(opps))
        hu = n_opp == 1
        ip = self._is_ip(s.seat, opps)
        st = s.street
        hsum = self._parse_history(s)
        is_pfa = (hsum["pfa"] == s.seat)
        prof = self._table_profile(s, opps)
        spr = s.my_stack / max(self.bb, s.pot)

        opp_ranges = []
        for o in opps:
            ost = self._opp_stat(s, o)
            lp, hp = estimate_preflop_range(o, s.history, ost.vpip_r, ost.pfr_r, ost.three_bet_r, self.bb)
            lp, hp = self._narrow_postflop_range(o, lp, hp, ost, hsum)
            opp_ranges.append(get_range_combos(lp, hp))

        aggr_seat = hsum["last_aggr"] if hsum["last_aggr"] >= 0 else opps[0]
        opp_st = self._opp_stat(s, aggr_seat)

        # Compute equity: Bayesian likelihood-weighted EXACT on river HU!
        sims = self._sim_budget(s)
        opp_strong_frac = 0.25
        if st == "river" and hu:
            if s.to_call > 0:
                if hsum["hero_was_raised_cur"] or hsum["cur_bets"] >= 2:
                    atype = "raise"
                elif hsum["bet_frac"] >= 0.70:
                    atype = "bet_big"
                elif hsum["bet_frac"] >= 0.35:
                    atype = "bet_med"
                else:
                    atype = "bet_small"
            elif hsum["opp_checked_cur"]:
                atype = "check"
            else:
                atype = "neutral"

            bluff_w = 0.20
            if opp_st.is_nit:
                bluff_w = 0.08
            elif opp_st.is_maniac:
                bluff_w = 0.42
            elif opp_st.river_showdowns >= 3:
                bluff_w = max(0.08, min(0.48, opp_st.river_bluff_r))
            is_loose = opp_st.is_station or opp_st.is_random_like
            eq, opp_strong_frac, _ = river_weighted_equity(
                hole, board, opp_ranges[0], binfo,
                action_type=atype, bluff_w=bluff_w, is_loose=is_loose,
            )
        else:
            if s.to_call >= 0.4 * s.pot and sims >= 140:
                sims = min(560, int(sims * 1.3))
            eq = range_equity_mc(hole, board, opp_ranges, sims=sims, rng=self.rng)

        # Risk-averse: on paired boards without a strong made hand, discount equity
        if binfo.get("paired") and not (hinfo.get("is_set") or hinfo.get("is_trips") or hinfo.get("is_two_pair")):
            eq = eq * 0.85
        facing = s.to_call > 0
        if facing:
            teacher_action = self._postflop_facing_bet(
                s, binfo, hinfo, eq, hu, ip, spr, hsum, opp_st, prof, n_opp, opp_strong_frac
            )
        else:
            teacher_action = self._postflop_checked_to(
                s, binfo, hinfo, eq, hu, ip, spr, hsum, is_pfa, opp_st, prof, n_opp
            )
        return self._nn_decide(
            s, binfo, hinfo, eq, hu, ip, spr, hsum, is_pfa, opp_st, prof, n_opp, facing, teacher_action
        )

    # ---------- v7 neural policy hook ----------

    @staticmethod
    def _action_class(action: dict, facing: bool) -> int:
        kind = action.get("action")
        if kind in ("raise", "allin", "bet"):
            return 2
        if kind == "call":
            return 1 if facing else 0
        return 0

    def _action_for_class(self, s: State, cls: int, facing: bool, override: bool = False) -> dict:
        if cls == 1 and facing:
            return call()
        if cls == 2 and s.can_raise:
            frac = (0.50 if facing else 0.42) if override else (0.85 if facing else 0.66)
            return self._bet_pot_frac(s, frac)
        if facing:
            return fold() if s.legal.get("fold", True) else call()
        return check()

    def _nn_decide(
        self, s, binfo, hinfo, eq, hu, ip, spr, hsum, is_pfa, opp_st, prof, n_opp, facing, teacher_action
    ) -> dict:
        teacher_cls = self._action_class(teacher_action, facing)
        # v12: do not let the neural net overrule a check with a bet on the turn
        # when we only have one pair (pot control; avoids raising into better hands).
        st = s.street
        if (not facing and st == "turn" and teacher_cls == 0
                and hinfo.get("cat", 0) <= 1 and not hinfo.get("is_two_pair")
                and not hinfo.get("is_set") and not hinfo.get("is_trips")):
            return teacher_action
        # v13: do not let the neural net overrule a fold with a call vs a big bet
        # when we only have one pair.
        if (facing and teacher_cls == 0
                and hinfo.get("cat", 0) <= 1
                and (hsum.get("bet_frac") or 0) >= 0.60):
            return teacher_action
        # v32: keep the river missed-draw fold with high card below queen-high.
        if (facing and st == "river" and teacher_cls == 0
                and hinfo.get("cat", 0) == 0
                and self._river_missed_draw(s, hinfo)
                and max(hinfo.get("hr0", -1), hinfo.get("hr1", -1)) < 10):
            return teacher_action
        acting = self.nn is not None or self.explore > 0 or self.force_behavior_cls is not None
        if not acting and not self.record_samples:
            return teacher_action
        mask = legal_mask(s)
        x = None
        if self.nn is not None or self.record_samples:
            pct = hand_percentile(hand_key(s.hole_cards))
            x = build_features(
                s, self.bb, hinfo, binfo, eq, hu, ip, spr, hsum, is_pfa,
                opp_st, prof, n_opp, pct,
            )
        if self.force_behavior_cls is not None:
            behavior = self.force_behavior_cls
        elif self.explore > 0 and self.rng.random() < self.explore:
            legal_cls = [i for i in range(3) if mask[i] > 0]
            behavior = legal_cls[self.rng.randrange(len(legal_cls))]
        elif self.nn is not None:
            behavior, probs = self.nn.choose(x, mask)
            # v30: the rule is the baseline. The net may override it only when
            # it is clearly more confident than the rule's action (threshold).
            if behavior != teacher_cls:
                margin = float(probs[behavior] - probs[teacher_cls])
                if margin < self.nn_threshold:
                    behavior = teacher_cls
        else:
            behavior = teacher_cls
        if self.record_samples and x is not None:
            self._hand_records.append({
                "x": x, "mask": mask, "teacher": teacher_cls, "behavior": behavior,
                "hand": int(s.hand), "street": s.street, "facing": facing,
            })
        if behavior == teacher_cls:
            return teacher_action
        return self._action_for_class(s, behavior, facing, override=True)

    def _postflop_checked_to(
        self,
        s: State,
        binfo: dict,
        hinfo: dict,
        eq: float,
        hu: bool,
        ip: bool,
        spr: float,
        hsum: dict,
        is_pfa: bool,
        opp_st: OppStats,
        prof: dict,
        n_opp: int,
    ) -> dict:
        st = s.street
        wet = binfo["wet"]
        cat = hinfo["cat"]
        station_spot = opp_st.is_station if hu else (prof["n_station"] >= 1)
        nit_spot = opp_st.is_nit if hu else (prof["n_nit"] == n_opp)
        maniac_spot = opp_st.is_maniac if hu else False
        is_monster = (
            (cat >= 6 and not (binfo["trips_board"] and hinfo["playing_board"]))
            or hinfo["nut_flush"]
            or (cat == 5 and not binfo["four_flush"] and (station_spot or eq >= 0.76))
            or (cat == 4 and not binfo["four_flush"] and not binfo["paired"] and (station_spot or (not binfo["flush_possible"] and eq >= 0.76)))
            or (hinfo["is_set"] and (station_spot or (not binfo["four_flush"] and not binfo["four_straight"])))
        )
        scary_mw = (not hu) and (not station_spot) and (binfo["flush_possible"] or binfo["four_straight"])
        is_strong_made = (
            (not scary_mw or eq >= 0.64 or cat >= 2)
            and (
                hinfo["is_two_pair"]
                or hinfo["is_overpair"]
                or (hinfo["is_top_pair"] and hinfo["tp_kicker"] >= 9)
                or hinfo["is_trips"]
            )
        )
        jt = 0.72 if station_spot else 0.78

        # Occasional slowplay trap with monsters on dry boards vs maniacs
        if is_monster and st in ("flop", "turn") and maniac_spot and wet < 0.45 and self.rng.random() < 0.35:
            return check()

        # ---------- MONSTER / NUT VALUE ----------
        if is_monster or eq >= 0.86:
            # v23: pot control on turn with one-pair hands (no betting into a check)
            if st == "turn" and cat <= 1 and not hinfo.get("is_two_pair") and not station_spot and eq < 0.92:
                return check()
            if st == "river":
                if station_spot:
                    # Calling stations pay off massive river overbets!
                    size = 2.00 if eq >= 0.94 else (1.40 if eq >= 0.88 else 1.00)
                elif eq >= 0.93 and hu and not nit_spot:
                    size = 1.35 if self.rng.random() < 0.56 else 0.90
                else:
                    size = 0.72 if not nit_spot else 0.55
                return self._bet_pot_frac(s, size, jam_thresh=jt)
            if station_spot:
                size = 0.95 if wet >= 0.45 else 0.82
            elif wet >= 0.55 or not hu:
                size = 0.78
            else:
                size = 0.56 if st == "flop" else 0.72
            return self._bet_pot_frac(s, size, jam_thresh=jt)

        # Paired board: check unless we have a strong made hand (trips/full house)
        if binfo.get("paired") and not is_monster and not hinfo.get("is_set") and not hinfo.get("is_trips") and not hinfo.get("is_two_pair"):
            return check()
        # ---------- STRONG MADE VALUE ----------
        if is_strong_made or eq >= 0.72:
            # v11: pot control on turn with one-pair hands (no betting into a check)
            if st == "turn" and cat <= 1 and not hinfo.get("is_two_pair") and not station_spot and eq < 0.92:
                return check()
            if st == "river":
                if cat <= 1 and (binfo["four_flush"] or binfo["four_straight"]) and not station_spot:
                    return check()
                if station_spot:
                    size = 0.88 if eq >= 0.76 else 0.62
                else:
                    size = 0.58 if eq >= 0.78 else 0.40
                return self._bet_pot_frac(s, size, jam_thresh=jt)
            if station_spot:
                size = 0.85 if eq >= 0.76 else 0.68
            elif wet >= 0.55 or not hu:
                size = 0.70
            else:
                size = 0.46 if st == "flop" else 0.62
            return self._bet_pot_frac(s, size, jam_thresh=jt)

        # ---------- RIVER THIN VALUE & POLARIZED BLUFFS ----------
        if st == "river":
            if station_spot and eq >= 0.51 and not hinfo["playing_board"]:
                return self._bet_pot_frac(s, 0.58 if eq >= 0.62 else 0.44, jam_thresh=jt)
            if hu and eq >= 0.63 and not hinfo["playing_board"] and not binfo["four_flush"]:
                return self._bet_pot_frac(s, 0.35, jam_thresh=jt)
            # Disciplined polarized river bluff (never vs stations/randoms or multiway)
            if hu and not station_spot and not opp_st.is_random_like and eq < 0.28 and not hinfo["playing_board"]:
                bluff_prob = 0.15 if nit_spot else 0.08
                if hinfo["flush_blocker"]:
                    bluff_prob += 0.18
                if binfo["high"] >= 11 or binfo["flush_possible"]:
                    bluff_prob += 0.08
                if self.rng.random() < min(0.55, bluff_prob):
                    return self._bet_pot_frac(s, 0.70)
            return check()

        # ---------- FLOP STRATEGY ----------
        if st == "flop":
            if eq >= 0.58 and (station_spot or hinfo["is_top_pair"]):
                size = 0.62 if station_spot else 0.42
                return self._bet_pot_frac(s, size)

            if hinfo["strong_draw"] or (hinfo["fd"] and hu) or (hinfo["oesd"] and hu):
                if not station_spot or hinfo["strong_draw"] or eq >= 0.46:
                    size = 0.64 if wet >= 0.45 else 0.46
                    if not hu and self.rng.random() > 0.60:
                        return check()
                    return self._bet_pot_frac(s, size)

            if is_pfa and hu:
                if station_spot:
                    if eq >= 0.54 or (hinfo["overcards"] == 2 and hinfo["bdfd"]):
                        return self._bet_pot_frac(s, 0.55)
                    return check()
                if wet < 0.42:
                    freq = 0.88 if nit_spot else (0.74 if ip else 0.52)
                    if self.rng.random() < freq:
                        return self._bet_pot_frac(s, 0.32)
                else:
                    if eq >= 0.48 or hinfo["any_draw"] or (hinfo["overcards"] >= 1 and hinfo["bdfd"]):
                        return self._bet_pot_frac(s, 0.55)
            elif is_pfa and not hu:
                if eq >= 0.62 or (wet < 0.30 and binfo["high"] >= 11 and prof["n_station"] == 0 and self.rng.random() < 0.40):
                    return self._bet_pot_frac(s, 0.40)

            if ip and hu and not station_spot and not maniac_spot:
                if eq >= 0.48 or hinfo["any_draw"] or (nit_spot and self.rng.random() < 0.48):
                    return self._bet_pot_frac(s, 0.40)
            return check()

        # ---------- TURN STRATEGY ----------
        if eq >= 0.59 and (hu or station_spot):
            size = 0.68 if station_spot else 0.46
            return self._bet_pot_frac(s, size)
        if hinfo["strong_draw"] or (hinfo["fd"] and hu and not station_spot):
            return self._bet_pot_frac(s, 0.62)
        if hinfo["oesd"] and hu and not station_spot and self.rng.random() < 0.68:
            return self._bet_pot_frac(s, 0.55)
        if hu and not station_spot and not opp_st.is_random_like:
            prev_aggr = hsum["prev_aggr"]
            if prev_aggr == s.seat or prev_aggr == -1:
                scare = binfo["high"] >= 11 or binfo["flush_possible"]
                bluff_p = 0.18 if nit_spot else 0.08
                if scare:
                    bluff_p += 0.10
                if hinfo["gutshot"] or hinfo["flush_blocker"]:
                    bluff_p += 0.12
                if eq >= 0.45 or self.rng.random() < min(0.50, bluff_p):
                    return self._bet_pot_frac(s, 0.56)
        return check()

    def _postflop_facing_bet(
        self,
        s: State,
        binfo: dict,
        hinfo: dict,
        eq: float,
        hu: bool,
        ip: bool,
        spr: float,
        hsum: dict,
        opp_st: OppStats,
        prof: dict,
        n_opp: int,
        opp_strong_frac: float,
    ) -> dict:
        st = s.street
        wet = binfo["wet"]
        cat = hinfo["cat"]
        to_call = s.to_call
        pot_odds = to_call / max(1, s.pot + to_call)
        bet_frac = hsum["bet_frac"]
        facing_raise = hsum["hero_was_raised_cur"] or hsum["cur_bets"] >= 2

        # v32: if we chased a flush or straight draw to the river and missed,
        # fold high-card hands below queen-high. A/K/Q hole-card high can still
        # use the normal equity and pot-odds call line. Pairs and better keep
        # their normal call/raise rules.
        if st == "river" and self._river_missed_draw(s, hinfo):
            hole_high = max(hinfo.get("hr0", -1), hinfo.get("hr1", -1))
            if hole_high < 10:  # Q=10, K=11, A=12
                return check() if s.can_check else fold()

        is_monster = (
            cat >= 6
            or hinfo["nut_flush"]
            or (cat == 5 and not binfo["four_flush"])
            or (cat == 4 and not binfo["four_flush"] and not binfo["paired"])
            or hinfo["is_set"]
        )
        is_strong = (
            is_monster
            or hinfo["is_two_pair"]
            or hinfo["is_overpair"]
            or (hinfo["is_top_pair"] and hinfo["tp_kicker"] >= 10)
            or hinfo["is_trips"]
        )
        # v26: risk-averse equity for non-monster hands facing huge bets
        if bet_frac >= 1.50 and not is_monster:
            eq = eq * 0.70

        # ---------- RAISING FOR VALUE ----------
        if s.can_raise:
            if is_monster or eq >= 0.84:
                if st in ("flop", "turn") and opp_st.is_maniac and wet < 0.45 and spr > 2.0 and self.rng.random() < 0.35:
                    return call()
                if spr <= 1.6 or st == "river":
                    mult = 1.25 if opp_st.is_station else 0.88
                    target = s.my_bet + to_call + (s.pot + to_call) * mult
                else:
                    target = max(s.min_raise, s.my_bet + to_call + (s.pot + to_call) * (0.90 if wet >= 0.45 else 0.72))
                if target >= s.my_bet + s.my_stack * 0.68:
                    return all_in()
                return self._safe_raise(s, target)

            if eq >= 0.74 and not (facing_raise and opp_st.is_nit and cat <= 2):
                if opp_st.is_station or (wet >= 0.50 and st in ("flop", "turn")) or not hu:
                    mult = 0.88 if opp_st.is_station else 0.75
                    target = max(s.min_raise, s.my_bet + to_call + (s.pot + to_call) * mult)
                    if target >= s.my_bet + s.my_stack * 0.70:
                        return all_in()
                    return self._safe_raise(s, target)

            if (
                st in ("flop", "turn")
                and hinfo["strong_draw"]
                and not facing_raise
                and not opp_st.is_station
                and not opp_st.is_random_like
                and spr >= 1.8
                and self.rng.random() < 0.25
            ):
                target = max(s.min_raise, s.my_bet + to_call + (s.pot + to_call) * 0.80)
                return self._safe_raise(s, target)

        # ---------- CALL vs FOLD ----------
        margin = 0.09 / max(0.2, self.risk_tolerance)
        if st == "river":
            # Bayesian equity already reflects opponent's polarized range, so tighten only slightly
            margin = 0.07 if hu else 0.10
        if not hu:
            margin += 0.05 * min(2, n_opp - 1)
        if facing_raise:
            margin += 0.065
        if bet_frac >= 0.90:
            margin += 0.035
        if bet_frac >= 1.50:
            margin += 0.045

        if opp_st.is_nit:
            margin += 0.05
            if facing_raise or bet_frac >= 0.80:
                margin += 0.06
        elif opp_st.is_maniac:
            margin -= 0.06
            if st == "river" and opp_st.river_bluff_r > 0.35:
                margin -= 0.035
        elif opp_st.is_random_like:
            margin -= 0.05

        if st == "river" and hinfo["flush_blocker"] and eq >= pot_odds - 0.02:
            margin -= 0.035
        # one-pair hands get a negative margin (applied last)
        if cat <= 1:
            margin = min(margin, -0.02)
            if bet_frac >= 0.60:
                margin -= 0.04
        # paired board: be more cautious when we don't have a strong hand
        if binfo.get("paired") and not is_strong:
            margin += 0.10
        # v26: huge bets with non-monster hands need much more equity
        if bet_frac >= 1.50 and not is_monster:
            margin += 0.25

        implied_disc = 0.0
        if cat <= 1:
            implied_disc = 0.0
        elif st in ("flop", "turn") and not facing_raise and s.my_stack >= to_call * 3:
            if hinfo["nut_fd"]:
                implied_disc = 0.09
            elif hinfo["fd"] and hinfo["oesd"]:
                implied_disc = 0.14
            elif hinfo["fd"]:
                implied_disc = 0.065
            elif hinfo["oesd"]:
                implied_disc = 0.055
            elif hinfo["gutshot"] and hinfo["overcards"] >= 1 and st == "flop":
                implied_disc = 0.035

        strong_override = is_strong and bet_frac <= 0.58 and not (
            opp_st.is_nit and facing_raise and cat <= 1
        )
        if st == "river" and strong_override:
            # Bayesian river equity is crushed: do not override pot odds blindly.
            if facing_raise and eq < pot_odds + 0.02:
                strong_override = False
            elif eq < pot_odds - 0.04:
                strong_override = False
        if strong_override:
            return call()
        if eq >= 0.42 and spr <= 0.45 and (is_monster or eq >= pot_odds + 0.30):
            return call()

        if st == "river" and hinfo["playing_board"] and bet_frac >= 0.35:
            return fold() if not s.can_check else check()

        # v22: on paired boards, fold non-strong hands to big bets
        if binfo.get("paired") and not is_strong and bet_frac >= 0.50 and eq < pot_odds + 0.15:
            return check() if s.can_check else fold()
        # v24: fold non-monster hands to huge bets unless equity is far above
        if bet_frac >= 1.50 and not is_monster and eq < pot_odds + 0.20:
            return check() if s.can_check else fold()
        # v15: with one pair, fold to a big bet unless equity is far above the line
        if cat <= 1 and bet_frac >= 1.00 and eq < pot_odds + 0.20:
            return check() if s.can_check else fold()
        if cat <= 1 and bet_frac >= 0.60 and eq < pot_odds + 0.12:
            return check() if s.can_check else fold()

        if eq >= pot_odds + margin - implied_disc:
            return call()

        return check() if s.can_check else fold()


if __name__ == "__main__":
    run(PokerBot())
