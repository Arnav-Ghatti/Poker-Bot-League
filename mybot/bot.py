"""Competitive 6-max NLHE bot for the College Poker Bot League.

Features:
- Ultra-fast bitwise 5/6/7-card hand evaluator + exact HU river equity
- Position-aware 6-max 100bb preflop ranges (RFI, iso, 3-bet, 4-bet, BB defense)
- Dynamic range-weighted Monte Carlo equity (never assumes uniform random opponents)
- Bayesian per-opponent profiling within each 100-hand session (nit/station/maniac/random)
- Board-texture-aware c-betting, semi-bluffing, thin value betting, overbets, river bluffing
- Time-bank guardian so the bot never times out or runs out of its 10s session bank
"""
from __future__ import annotations

import random
import sys

from eval_fast import (
    analyze_board,
    analyze_hand,
    range_equity_mc,
    river_exact_equity,
    to_ints,
)
from pokerbot import Bot, State, all_in, call, check, fold, raise_to, run
from ranges import (
    BB_DEFEND_EXTRA,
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
    if val != val:  # NaN guard
        return 0
    return int(round(val))


class PokerBot(Bot):
    def __init__(self) -> None:
        self.bb = 100
        self.sb = 50
        self.n = 6
        self.stack0 = 10_000
        self.rng = random.Random(20261229)
        self.tracker = PlayerTracker(bb=100)
        self.my_id: str | None = None
        self.hands_total = 100
        self._hand_start_tb = 10_000
        self._aggr_streets: set[str] = set()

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
        self._aggr_streets = set()

    def on_hand_end(self, result: dict) -> None:
        try:
            self.tracker.update_hand(result)
        except Exception as e:
            print(f"tracker error: {e!r}", file=sys.stderr)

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

    def _bet_pot_frac(self, s: State, frac: float) -> dict:
        """Bet/raise by `frac` of the pot (or pot after calling)."""
        if not s.can_raise:
            return check() if s.can_check else call()
        eff_pot = s.pot + s.to_call
        target = s.my_bet + s.to_call + eff_pot * frac
        # If target commits >= 72% of remaining stack, just jam for max fold equity
        if target >= s.my_bet + s.my_stack * 0.72:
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

    def _sim_budget(self, s: State) -> int:
        tb = s.get("time_bank_ms", 10_000)
        hands_left = max(1, self.hands_total - s.hand)
        # Budget per remaining hand with huge safety cushion
        if tb < 900:
            return 28
        if tb < 2000:
            return 65
        if tb < 4000:
            return 140
        per_hand = tb / hands_left
        if per_hand < 40:
            return 100
        if per_hand < 70:
            return 180
        return 260

    def _preflop_aggressor(self, history: list[dict]) -> int:
        pfa = -1
        for h in history:
            if h["street"] != "preflop":
                break
            if h["action"] == "raise":
                pfa = h["seat"]
        return pfa

    def _street_info(self, s: State) -> dict:
        """Summarize action on the current street."""
        st = s.street
        bets = 0
        last_aggr = -1
        hero_bet_street = False
        hero_was_raised = False
        opp_checked = False
        opp_called_prev_bet = False
        street_pot_start = s.pot - sum(s.bets)
        for h in s.history:
            if h["street"] != st:
                continue
            act = h["action"]
            seat = h["seat"]
            if act == "raise":
                bets += 1
                last_aggr = seat
                if seat == s.seat:
                    hero_bet_street = True
                elif hero_bet_street:
                    hero_was_raised = True
            elif act == "check" and seat != s.seat:
                opp_checked = True
            elif act == "call" and seat != s.seat and bets >= 1:
                opp_called_prev_bet = True
        eff_pot = max(self.bb, s.pot)
        # Facing bet fraction of pot before that bet
        pot_before_call = max(self.bb, s.pot - s.to_call)
        bet_frac = s.to_call / pot_before_call if s.to_call > 0 else 0.0
        return {
            "bets": bets,
            "last_aggr": last_aggr,
            "hero_bet": hero_bet_street,
            "hero_was_raised": hero_was_raised,
            "opp_checked": opp_checked,
            "opp_called_prev_bet": opp_called_prev_bet,
            "street_pot_start": max(self.bb, street_pot_start),
            "bet_frac": bet_frac,
            "eff_pot": eff_pot,
        }

    def _prev_street_aggr(self, s: State, prev_street: str) -> int:
        aggr = -1
        for h in s.history:
            if h["street"] == prev_street and h["action"] == "raise":
                aggr = h["seat"]
        return aggr

    def _table_profile(self, s: State, opps: list[int]) -> dict:
        if not opps:
            return {"n_station": 0, "n_nit": 0, "n_maniac": 0, "avg_vpip": 0.28, "avg_ftcb": 0.44}
        sts = [self._opp_stat(s, o) for o in opps]
        return {
            "n_station": sum(1 for st in sts if st.is_station),
            "n_nit": sum(1 for st in sts if st.is_nit),
            "n_maniac": sum(1 for st in sts if st.is_maniac),
            "avg_vpip": sum(st.vpip_r for st in sts) / len(sts),
            "avg_ftcb": sum(st.fold_to_cbet_r for st in sts) / len(sts),
        }

    def _narrow_postflop_range(
        self,
        s: State,
        opp_seat: int,
        low_pct: float,
        high_pct: float,
        ost: OppStats,
    ) -> tuple[float, float]:
        """Narrow an opponent's preflop range using postflop aggression/raises."""
        # Count bets/raises by this opponent postflop
        opp_raises = 0
        opp_big_bet = False
        opp_river_bet = False
        opp_calls = 0
        for h in s.history:
            st = h["street"]
            if st == "preflop":
                continue
            if h["seat"] != opp_seat:
                continue
            act = h["action"]
            if act == "raise":
                opp_raises += 1
                if st == "river":
                    opp_river_bet = True
                amt = h.get("amount", 0)
                if amt >= 0.75 * max(self.bb, s.pot - amt):
                    opp_big_bet = True
            elif act == "call":
                opp_calls += 1

        if ost.is_maniac or ost.is_random_like:
            # Maniacs/randoms bet & call with wide ranges; don't over-narrow
            if opp_raises >= 2:
                return low_pct, max(low_pct + 18.0, high_pct * 0.78)
            return low_pct, high_pct

        if ost.is_nit:
            if opp_raises >= 2:
                return 0.0, max(5.0, min(high_pct, 12.0))
            if opp_raises == 1 and (opp_big_bet or opp_river_bet):
                return 0.0, max(7.0, min(high_pct * 0.58, 18.0))
            if opp_raises == 1:
                return 0.0, max(9.0, min(high_pct * 0.72, 24.0))

        # Standard narrowing for unknown/regular opponents
        if opp_raises >= 3:
            return 0.0, max(6.0, min(high_pct * 0.45, 16.0))
        if opp_raises == 2:
            return 0.0, max(9.0, min(high_pct * 0.62, 24.0))
        if opp_raises == 1 and opp_big_bet:
            return 0.0, max(12.0, min(high_pct * 0.75, 34.0))
        if opp_calls >= 2:
            # Called multiple streets: trim total air from top end
            return low_pct, max(low_pct + 15.0, high_pct * 0.80)
        return low_pct, high_pct

    # ---------- main entry ----------

    def act(self, s: State) -> dict:
        if s.street == "preflop":
            return self._act_preflop(s)
        return self._act_postflop(s)

    # ---------- PREFLOP ----------

    def _act_preflop(self, s: State) -> dict:
        bb = self.bb
        hk = hand_key(s.hole_cards)
        pct = hand_percentile(hk)
        seat = s.seat
        opps = self._active_opponents(s)

        # Parse preflop history
        raises = 0
        limpers = 0
        callers_after_raise = 0
        first_raiser = -1
        last_raiser = -1
        last_raise_amt = bb
        hero_raised_pre = False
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
                if hs == seat:
                    hero_raised_pre = True
            elif act == "call":
                if raises == 0:
                    limpers += 1
                else:
                    callers_after_raise += 1

        # Remaining opponents behind hero (haven't acted yet)
        pre_order = [2, 3, 4, 5, 0, 1]
        my_idx = pre_order.index(seat)
        behind = [o for o in pre_order[my_idx + 1:] if not s.folded[o]]
        behind_prof = self._table_profile(s, behind)
        all_prof = self._table_profile(s, opps)

        # Case 1: Unopened pot (no raises, no limps)
        if raises == 0 and limpers == 0:
            if seat == 1:
                # Shouldn't normally happen, just check
                return check()
            base_rfi = RFI_PCT.get(seat, 24.0)
            # Exploit nitty blinds by stealing wider!
            if behind and all(self._opp_stat(s, o).is_nit for o in behind):
                base_rfi = min(70.0, base_rfi + 14.0)
            # Tighten slightly with calling stations behind (only raise hands that make good top pairs / value)
            elif behind_prof["n_station"] >= 1 and seat in (4, 5, 0):
                base_rfi = max(20.0, base_rfi - 6.0)
            # Against loose-passive blinds, raise slightly bigger with strong hands
            open_bb = 2.5 if seat in (4, 5) else 3.0 if seat == 0 else 2.75
            if behind_prof["n_station"] >= 1:
                open_bb = 3.5 if pct <= 18.0 else 3.0

            if pct <= base_rfi:
                return self._safe_raise(s, open_bb * bb)
            return check() if s.can_check else fold()

        # Case 2: Limped pot (no raise yet, 1+ limpers)
        if raises == 0 and limpers >= 1:
            # Determine iso-raise threshold
            iso_pct = RFI_PCT.get(seat, 24.0)
            if seat == 1:  # BB facing limpers: iso-raise strong linear hands, check the rest
                iso_pct = 17.0
            if all_prof["n_station"] >= 1:
                # Against stations who limp-call, iso-raise strong hands BIG for value!
                iso_pct = min(28.0, iso_pct * 0.90)
            is_oop = seat in (0, 1)
            iso_size = (3.5 + 1.0 * limpers + (0.75 if is_oop else 0.0)) * bb
            if all_prof["n_station"] >= 1 and pct <= 15.0:
                iso_size += 1.0 * bb

            if pct <= iso_pct:
                return self._safe_raise(s, iso_size)
            # In BB, checking is free!
            if s.can_check:
                return check()
            # Over-limp speculative hands in SB/late position with great implied odds
            if seat == 0 and (pct <= 52.0 or hk in SPECULATIVE_CALL):
                return call()
            if hk in SPECULATIVE_CALL and s.to_call <= bb:
                return call()
            if seat == 5 and pct <= 38.0 and s.to_call <= bb:
                return call()
            return fold()

        # Case 3: Facing a single open raise (no 3-bet yet)
        if raises == 1:
            raiser_st = self._opp_stat(s, first_raiser)
            is_steal = first_raiser in (4, 5, 0)
            is_ip = POSTFLOP_ORDER.get(seat, seat) > POSTFLOP_ORDER.get(first_raiser, first_raiser)
            raise_bb = last_raise_amt / bb
            pot_odds = s.to_call / max(1, s.pot + s.to_call)

            # Value 3-bet range (tighter vs nit opener, wider vs maniac/station!)
            val_3b = hk in THREE_BET_VALUE or pct <= 6.5
            if raiser_st.is_nit and hk in ("TT", "AQs"):
                val_3b = False
            if (raiser_st.is_station or raiser_st.is_maniac) and (pct <= 12.0 or hk in ("AQo", "AJs", "KQs")):
                val_3b = True

            # Bluff 3-bet range (ONLY against opponents who can fold; NEVER vs stations!)
            bluff_3b = False
            if not raiser_st.is_station and not raiser_st.is_random_like and callers_after_raise == 0:
                bluff_set = THREE_BET_BLUFF_IP if is_ip else THREE_BET_BLUFF_OOP
                if hk in bluff_set:
                    freq = 0.35 if raiser_st.fold_to_3bet_r > 0.55 else 0.18
                    if self.rng.random() < freq:
                        bluff_3b = True

            if val_3b or bluff_3b:
                mult = 3.0 if is_ip else 3.8
                if raiser_st.is_station:
                    mult = 3.8 if is_ip else 4.2  # bigger for value vs stations
                target = max(s.min_raise, last_raise_amt * mult + callers_after_raise * last_raise_amt)
                if target >= s.my_bet + s.my_stack * 0.65:
                    return all_in() if s.can_raise else call()
                return self._safe_raise(s, target)

            # Very big single raise (>= 7bb) — tighten calling range!
            if raise_bb >= 7.0:
                if pct <= 11.0 or (hk in ("77", "88", "99", "AJs", "KQs") and raise_bb <= 12.0):
                    return call()
                return fold()

            # Defending / calling vs normal open (2x - 6.5x)
            call_pct = 24.0 if is_ip else 18.0
            if raiser_st.is_nit:
                call_pct *= 0.72
            elif is_steal:
                call_pct += 6.0
            if raiser_st.is_maniac or raiser_st.is_random_like:
                call_pct += 8.0

            # BB special defense (already has 1bb invested!)
            if seat == 1:
                if raise_bb <= 2.6:
                    call_pct = max(call_pct, 46.0 if is_steal else 32.0)
                    if hk in BB_DEFEND_EXTRA and callers_after_raise == 0:
                        return call()
                elif raise_bb <= 3.5:
                    call_pct = max(call_pct, 34.0 if is_steal else 24.0)
                else:
                    call_pct = max(14.0, 22.0 - (raise_bb - 3.5) * 2.5)

            if pct <= call_pct and s.to_call <= max(5.5 * bb, 0.25 * s.pot + 2 * bb):
                return call()
            if hk in SPECULATIVE_CALL and s.to_call <= 4.0 * bb and s.my_stack >= s.to_call * 14:
                return call()
            # Tiny price to call (pot odds < 22%)
            if pot_odds <= 0.22 and pct <= 48.0:
                return call()
            return fold()

        # Case 4: Facing a 3-bet (raises == 2)
        if raises == 2:
            tb_st = self._opp_stat(s, last_raiser)
            pot_odds = s.to_call / max(1, s.pot + s.to_call)
            is_ip = POSTFLOP_ORDER.get(seat, seat) > POSTFLOP_ORDER.get(last_raiser, last_raiser)

            # 4-bet value
            four_val = hk in FOUR_BET_VALUE
            if tb_st.is_nit and hk == "AKo":
                four_val = False
            if tb_st.is_maniac and hk in ("JJ", "TT", "AQs"):
                four_val = True
            # 4-bet bluff occasionally vs aggro 3-bettors (never vs nits/stations)
            four_bluff = (
                hk in FOUR_BET_BLUFF
                and not tb_st.is_nit
                and not tb_st.is_station
                and tb_st.three_bet_r > 0.08
                and self.rng.random() < 0.28
            )
            if four_val or four_bluff:
                if s.to_call >= s.my_stack * 0.32 or last_raise_amt >= 28 * bb:
                    return all_in() if s.can_raise else call()
                mult = 2.4 if is_ip else 2.75
                return self._safe_raise(s, last_raise_amt * mult)

            # Call vs 3-bet
            call_pct = 14.0 if is_ip else 10.5
            if tb_st.is_nit:
                call_pct = 8.0
            elif tb_st.is_maniac or tb_st.is_random_like:
                call_pct = 20.0
            if s.to_call <= 13 * bb and (pct <= call_pct or (hk in ("77", "88", "99", "ATs", "KJs", "QJs", "JTs") and is_ip)):
                return call()
            if s.to_call <= 8 * bb and pct <= 22.0 and pot_odds <= 0.34:
                return call()
            # Huge 3-bet jam/oversize
            if pct <= 3.5:
                return call()
            return fold()

        # Case 5: Facing a 4-bet+ (raises >= 3)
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
        sinfo = self._street_info(s)
        pfa = self._preflop_aggressor(s.history)
        is_pfa = (pfa == s.seat)
        prof = self._table_profile(s, opps)
        spr = s.my_stack / max(self.bb, s.pot)

        # Build dynamic range for each active opponent
        opp_ranges = []
        for o in opps:
            ost = self._opp_stat(s, o)
            lp, hp = estimate_preflop_range(o, s.history, ost.vpip_r, ost.pfr_r, ost.three_bet_r, self.bb)
            lp, hp = self._narrow_postflop_range(s, o, lp, hp, ost)
            opp_ranges.append(get_range_combos(lp, hp))

        # Compute range-weighted equity (EXACT on river HU!)
        sims = self._sim_budget(s)
        if st == "river" and hu:
            eq, _, _ = river_exact_equity(hole, board, opp_ranges[0])
        else:
            # Slightly more sims when facing a big decision!
            if s.to_call >= 0.4 * s.pot and sims >= 100:
                sims = min(340, int(sims * 1.25))
            eq = range_equity_mc(hole, board, opp_ranges, sims=sims, rng=self.rng)

        # Primary opponent stats (most relevant in HU or facing a bet)
        aggr_seat = sinfo["last_aggr"] if sinfo["last_aggr"] >= 0 else opps[0]
        opp_st = self._opp_stat(s, aggr_seat)

        if s.to_call > 0:
            return self._postflop_facing_bet(s, binfo, hinfo, eq, hu, ip, spr, sinfo, opp_st, prof, n_opp)
        return self._postflop_checked_to(s, binfo, hinfo, eq, hu, ip, spr, sinfo, is_pfa, opp_st, prof, n_opp)

    def _postflop_checked_to(
        self,
        s: State,
        binfo: dict,
        hinfo: dict,
        eq: float,
        hu: bool,
        ip: bool,
        spr: float,
        sinfo: dict,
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
            cat >= 6
            or hinfo["nut_flush"]
            or (cat == 5 and not binfo["four_flush"])
            or (cat == 4 and not binfo["four_flush"] and not binfo["paired"])
            or hinfo["is_set"]
        )
        is_strong_made = (
            hinfo["is_two_pair"]
            or hinfo["is_overpair"]
            or (hinfo["is_top_pair"] and hinfo["tp_kicker"] >= 9)
            or hinfo["is_trips"]
        )

        # Occasional slowplay trap with monsters on dry boards vs maniacs
        if is_monster and st in ("flop", "turn") and maniac_spot and wet < 0.45 and self.rng.random() < 0.32:
            return check()

        # ---------- MONSTER / NUT VALUE ----------
        if is_monster or eq >= 0.86:
            if st == "river":
                if station_spot:
                    # Calling stations pay off huge river value bets!
                    size = 1.25 if eq >= 0.92 else 0.90
                elif eq >= 0.93 and hu and not nit_spot:
                    size = 1.15 if self.rng.random() < 0.55 else 0.80
                else:
                    size = 0.72 if not nit_spot else 0.55
                return self._bet_pot_frac(s, size)
            # Flop/turn: build the pot fast on wet boards & vs stations!
            if station_spot:
                size = 0.85 if wet < 0.5 else 1.00
            elif wet >= 0.55 or not hu:
                size = 0.75
            else:
                size = 0.58 if st == "flop" else 0.72
            return self._bet_pot_frac(s, size)

        # ---------- STRONG MADE VALUE (2P / OP / TPTK / Trips) ----------
        if is_strong_made or eq >= 0.72:
            if st == "river":
                # Avoid bloating pot on super scary 4-flush / 4-straight boards if just one pair
                if cat <= 1 and (binfo["four_flush"] or binfo["four_straight"]) and not station_spot:
                    return check()
                if station_spot:
                    size = 0.70 if eq >= 0.70 else 0.52
                else:
                    size = 0.58 if eq >= 0.76 else 0.42
                return self._bet_pot_frac(s, size)
            if station_spot:
                size = 0.78 if eq >= 0.75 else 0.65
            elif wet >= 0.55 or not hu:
                size = 0.68
            else:
                size = 0.48 if st == "flop" else 0.62
            return self._bet_pot_frac(s, size)

        # ---------- THIN VALUE (weak TP / 2nd pair / decent equity) ----------
        if st == "river":
            if station_spot and eq >= 0.56 and not hinfo["playing_board"]:
                return self._bet_pot_frac(s, 0.48)
            if hu and eq >= 0.64 and not hinfo["playing_board"] and not binfo["four_flush"]:
                return self._bet_pot_frac(s, 0.36)
            # Polarized river bluff (NEVER vs calling stations or multiway!)
            if hu and not station_spot and not opp_st.is_random_like and eq < 0.30 and not hinfo["playing_board"]:
                bluff_prob = 0.28 if nit_spot else 0.16
                if hinfo["flush_blocker"]:
                    bluff_prob += 0.16
                if binfo["high"] >= 11 or binfo["flush_possible"]:
                    bluff_prob += 0.08
                if self.rng.random() < min(0.55, bluff_prob):
                    return self._bet_pot_frac(s, 0.68)
            return check()

        # ---------- FLOP STRATEGY (checked to hero) ----------
        if st == "flop":
            # Thin value with medium pairs vs stations/multiway?
            if eq >= 0.58 and (station_spot or hinfo["is_top_pair"]):
                size = 0.55 if station_spot else 0.42
                return self._bet_pot_frac(s, size)

            # Strong draws semi-bluff
            if hinfo["strong_draw"] or (hinfo["fd"] and hu) or (hinfo["oesd"] and hu):
                if not station_spot or hinfo["strong_draw"] or eq >= 0.46:
                    size = 0.62 if wet >= 0.45 else 0.48
                    if not hu and self.rng.random() > 0.60:
                        return check()
                    return self._bet_pot_frac(s, size)

            # C-bet when PFA
            if is_pfa and hu:
                if station_spot:
                    # Don't c-bet air into calling stations!
                    if eq >= 0.54 or (hinfo["overcards"] == 2 and hinfo["bdfd"]):
                        return self._bet_pot_frac(s, 0.50)
                    return check()
                if wet < 0.42:
                    # Dry board: high-freq small c-bet!
                    freq = 0.85 if nit_spot else (0.72 if ip else 0.52)
                    if self.rng.random() < freq:
                        return self._bet_pot_frac(s, 0.33)
                else:
                    # Wet board: selective c-bet with decent equity / overcards / backdoors
                    if eq >= 0.48 or hinfo["any_draw"] or (hinfo["overcards"] >= 1 and hinfo["bdfd"]):
                        return self._bet_pot_frac(s, 0.55)
            elif is_pfa and not hu:
                # Multiway c-bet only with strong equity or draws on dry high boards
                if (eq >= 0.62) or (wet < 0.30 and binfo["high"] >= 11 and prof["n_station"] == 0 and self.rng.random() < 0.40):
                    return self._bet_pot_frac(s, 0.40)

            # Probe / stab in position when checked to
            if ip and hu and not station_spot and not maniac_spot:
                if eq >= 0.48 or hinfo["any_draw"] or (nit_spot and self.rng.random() < 0.45):
                    return self._bet_pot_frac(s, 0.40)
            return check()

        # ---------- TURN STRATEGY (checked to hero) ----------
        if eq >= 0.60 and (hu or station_spot):
            size = 0.60 if station_spot else 0.45
            return self._bet_pot_frac(s, size)
        if hinfo["strong_draw"] or (hinfo["fd"] and hu and not station_spot):
            return self._bet_pot_frac(s, 0.62)
        if hinfo["oesd"] and hu and not station_spot and self.rng.random() < 0.68:
            return self._bet_pot_frac(s, 0.55)
        # Turn delayed c-bet / scare-card barrel HU vs non-stations
        if hu and not station_spot and not opp_st.is_random_like:
            prev_aggr = self._prev_street_aggr(s, "flop")
            if prev_aggr == s.seat or prev_aggr == -1:
                scare = (board_high := binfo["high"]) >= 11 or binfo["flush_possible"]
                bluff_p = 0.34 if nit_spot else 0.16
                if scare:
                    bluff_p += 0.10
                if hinfo["gutshot"] or hinfo["flush_blocker"]:
                    bluff_p += 0.12
                if eq >= 0.45 or self.rng.random() < min(0.50, bluff_p):
                    return self._bet_pot_frac(s, 0.55)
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
        sinfo: dict,
        opp_st: OppStats,
        prof: dict,
        n_opp: int,
    ) -> dict:
        st = s.street
        wet = binfo["wet"]
        cat = hinfo["cat"]
        to_call = s.to_call
        pot_odds = to_call / max(1, s.pot + to_call)
        bet_frac = sinfo["bet_frac"]
        facing_raise = sinfo["hero_was_raised"] or sinfo["bets"] >= 2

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

        # ---------- RAISING FOR VALUE ----------
        if s.can_raise:
            # Monster / near-nuts: raise big!
            if is_monster or eq >= 0.84:
                # Occasionally smooth-call dry flop/turn vs maniac to let them barrel off
                if st in ("flop", "turn") and opp_st.is_maniac and wet < 0.45 and spr > 2.0 and self.rng.random() < 0.35:
                    return call()
                # Size raise appropriately
                if spr <= 1.6 or st == "river":
                    target = s.my_bet + to_call + (s.pot + to_call) * (1.05 if opp_st.is_station else 0.85)
                else:
                    target = max(s.min_raise, s.my_bet + to_call + (s.pot + to_call) * (0.85 if wet >= 0.45 else 0.70))
                if target >= s.my_bet + s.my_stack * 0.68:
                    return all_in()
                return self._safe_raise(s, target)

            # Strong made hands: raise for value vs stations/wet boards, usually call raises vs nits!
            if eq >= 0.74 and not (facing_raise and opp_st.is_nit and cat <= 2):
                if opp_st.is_station or (wet >= 0.50 and st in ("flop", "turn")) or not hu:
                    target = max(s.min_raise, s.my_bet + to_call + (s.pot + to_call) * 0.75)
                    if target >= s.my_bet + s.my_stack * 0.70:
                        return all_in()
                    return self._safe_raise(s, target)

            # Semi-bluff check-raise / raise with huge combo draw on flop/turn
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
        # Margin accounts for opponent polarity, bet size, and multiway reverse implied odds
        margin = 0.04
        if st == "river":
            margin = 0.06
        if not hu:
            margin += 0.03 * min(2, n_opp - 1)
        if facing_raise:
            margin += 0.07
        if bet_frac >= 0.90:
            margin += 0.04
        if bet_frac >= 1.50:
            margin += 0.05

        # Opponent-type adjustments
        if opp_st.is_nit:
            margin += 0.05
            if facing_raise or bet_frac >= 0.80:
                margin += 0.06
        elif opp_st.is_maniac:
            margin -= 0.06
            if st == "river" and opp_st.river_bluff_r > 0.35:
                margin -= 0.04
        elif opp_st.is_random_like:
            margin -= 0.05

        # Small discount for blockers when river bluff-catching
        if st == "river" and hinfo["flush_blocker"] and eq >= pot_odds - 0.02:
            margin -= 0.04

        # Implied odds discount for real draws on flop & turn (when stacks behind are deep enough)
        implied_disc = 0.0
        if st in ("flop", "turn") and not facing_raise and s.my_stack >= to_call * 3:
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

        # Don't fold strong made hands to tiny bets or when already pot-committed
        if is_strong and bet_frac <= 0.60 and not (opp_st.is_nit and facing_raise and cat <= 1):
            return call()
        if eq >= 0.42 and spr <= 0.45:
            return call()

        # Respect big river bets / raises with pure air or weak playing-the-board hands
        if st == "river" and hinfo["playing_board"] and bet_frac >= 0.35:
            return fold() if not s.can_check else check()

        if eq >= pot_odds + margin - implied_disc:
            return call()

        # Never fold to a 0-cost action
        return check() if s.can_check else fold()


if __name__ == "__main__":
    run(PokerBot())
