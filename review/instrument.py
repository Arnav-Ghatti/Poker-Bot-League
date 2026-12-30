"""Instrumented copy of the current bot (mybot/) for the review app.

Runs the real bot and records a JSON record for every decision it makes:
the move, the reason in plain words, the numbers used, and the neural net
output. Cards and hand history are left out on purpose; the game view
already shows them.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOT_DIR = ROOT / "mybot"
if str(BOT_DIR) not in sys.path:
    sys.path.insert(0, str(BOT_DIR))

import bot as botmod  # noqa: E402
from nn_policy import build_features, legal_mask  # noqa: E402
from pokerbot import State  # noqa: E402
from ranges import RFI_PCT, hand_key, hand_percentile  # noqa: E402

FEATURE_NAMES = [
    "const", "street_flop", "street_turn", "street_river", "heads_up", "in_position",
    "n_opponents_scaled", "pot_bb_scaled", "pot_odds", "bet_frac_scaled", "facing_raise",
    "facing_bet", "equity", "equity_minus_pot_odds", "spr_scaled", "is_monster",
    "is_strong", "is_top_pair", "strong_draw", "flush_draw", "oesd", "two_pair",
    "overpair", "board_wetness", "is_preflop_aggressor", "opp_is_nit", "opp_is_maniac",
    "opp_is_station", "opp_is_tag", "opp_is_random", "opp_vpip", "opp_pfr", "opp_af_scaled",
    "opp_fold_to_cbet", "opp_river_bluff", "seat_scaled", "can_check_free",
    "hand_percentile_scaled",
]

CAT_NAMES = ["high card", "one pair", "two pair", "three of a kind", "straight", "flush",
             "full house", "four of a kind", "straight flush"]
CLS_NAMES = ["passive (fold/check)", "call", "aggressive (bet/raise)"]
POSITIONS = ["SB", "BB", "UTG", "HJ", "CO", "BTN"]

_ORIG_NN_DECIDE = botmod.PokerBot._nn_decide


def _fmt_action(a: dict) -> str:
    kind = a.get("action")
    if kind == "raise":
        return f"Raise to {int(a.get('amount', 0))}"
    if kind == "call":
        return "Call"
    if kind == "fold":
        return "Fold"
    if kind == "check":
        return "Check"
    if kind == "allin":
        return "All-in"
    return str(kind)


def _pct(x) -> str:
    return f"{x * 100:.1f}%"


def _signed(x) -> str:
    return f"{x:+.1f}%"


class ReviewBot(botmod.PokerBot):
    """The real bot plus a decision recorder."""

    def __init__(self) -> None:
        super().__init__()
        self.decisions: list[dict] = []
        self._pending: dict | None = None

    # ---------- capture postflop data from _nn_decide ----------
    def _nn_decide(self, s, binfo, hinfo, eq, hu, ip, spr, hsum, is_pfa, opp_st, prof,
                   n_opp, facing, teacher_action):
        action = botmod.PokerBot._nn_decide(
            self, s, binfo, hinfo, eq, hu, ip, spr, hsum, is_pfa, opp_st, prof,
            n_opp, facing, teacher_action,
        )
        try:
            self._pending = self._postflop_record(
                s, binfo, hinfo, eq, hu, ip, spr, hsum, is_pfa, opp_st, prof, n_opp,
                facing, teacher_action, action,
            )
        except Exception as e:  # never break the bot for a review note
            self._pending = {"kind": "postflop", "record_error": repr(e)}
        return action

    def act(self, s: State) -> dict:
        self._pending = None
        action = super().act(s)
        rec = self._pending
        if rec is None:
            try:
                rec = self._preflop_record(s, action)
            except Exception as e:
                rec = {"kind": "preflop", "record_error": repr(e)}
        try:
            self._finalise(s, action, rec)
        except Exception as e:
            rec["record_error"] = repr(e)
        self.decisions.append(rec)
        return action

    def _finalise(self, s: State, action: dict, rec: dict) -> None:
        to_call = int(s.to_call)
        rec["our_move"] = _fmt_action(action)
        rec["response"] = action
        rec.setdefault("street", s.street)
        rec["pot"] = int(s.pot)
        rec["to_call"] = to_call
        rec["pot_odds"] = round(to_call / max(1, s.pot + to_call), 4) if to_call > 0 else 0.0
        rec["stack"] = int(s.my_stack)
        rec["players_in_hand"] = int(sum(1 for f in s.folded if not f))
        rec["position"] = POSITIONS[s.seat] if 0 <= s.seat < 6 else str(s.seat)
        rec["in_position"] = rec.get("in_position")
        rec["legal"] = s.legal

    # ---------- postflop record ----------
    def _postflop_record(self, s, binfo, hinfo, eq, hu, ip, spr, hsum, is_pfa, opp_st,
                         prof, n_opp, facing, teacher_action, action) -> dict:
        st = s.street
        to_call = int(s.to_call)
        pot_odds = to_call / max(1, s.pot + to_call) if facing else 0.0
        pct = hand_percentile(hand_key(s.hole_cards))
        x = build_features(s, self.bb, hinfo, binfo, eq, hu, ip, spr, hsum, is_pfa,
                           opp_st, prof, n_opp, pct)
        mask = legal_mask(s)
        probs = None
        if self.nn is not None:
            p = self.nn.probs(x) * mask
            tot = float(p.sum())
            if tot > 0:
                probs = [round(float(v), 4) for v in (p / tot)]

        teacher_cls = self._action_class(teacher_action, facing)
        chosen_cls = self._action_class(action, facing)
        changed = teacher_cls != chosen_cls

        rec: dict = {
            "kind": "postflop",
            "street": st,
            "equity": round(float(eq), 4),
            "equity_method": ("river Bayesian (exact)" if st == "river" and hu
                              else "Monte Carlo over opponent ranges"),
            "pot_odds": round(pot_odds, 4),
            "spot": {
                "heads_up": bool(hu),
                "in_position": bool(ip),
                "opponents_in_hand": int(n_opp),
                "spr": round(float(spr), 2),
                "preflop_aggressor": bool(is_pfa),
                "facing_bet": bool(facing),
                "facing_raise": bool(hsum["hero_was_raised_cur"] or hsum["cur_bets"] >= 2),
                "bet_frac_of_pot": round(float(hsum["bet_frac"]), 3) if facing else 0.0,
                "opp_checked_this_street": bool(hsum["opp_checked_cur"]),
            },
            "hand_read": {
                "made_hand": CAT_NAMES[hinfo["cat"]] if 0 <= hinfo.get("cat", 0) < len(CAT_NAMES) else str(hinfo.get("cat")),
                "made_hand_rank": hinfo.get("cat"),
                "top_pair": bool(hinfo.get("is_top_pair")),
                "overpair": bool(hinfo.get("is_overpair")),
                "two_pair": bool(hinfo.get("is_two_pair")),
                "set": bool(hinfo.get("is_set")),
                "trips": bool(hinfo.get("is_trips")),
                "pocket_pair": bool(hinfo.get("pocket")),
                "flush_draw": bool(hinfo.get("fd")),
                "nut_flush_draw": bool(hinfo.get("nut_fd")),
                "oesd": bool(hinfo.get("oesd")),
                "gutshot": bool(hinfo.get("gutshot")),
                "strong_draw": bool(hinfo.get("strong_draw")),
                "overcards": int(hinfo.get("overcards", 0)),
                "flush_blocker": bool(hinfo.get("flush_blocker")),
                "playing_the_board": bool(hinfo.get("playing_board")),
            },
            "board_read": {
                "paired": bool(binfo.get("paired")),
                "flush_possible": bool(binfo.get("flush_possible")),
                "four_flush": bool(binfo.get("four_flush")),
                "straight_possible": bool(binfo.get("straight_possible")),
                "four_straight": bool(binfo.get("four_straight")),
                "wetness": round(float(binfo.get("wet", 0.0)), 3),
                "high_rank_index": int(binfo.get("high", 0)),
            },
            "opponent_read": {
                "type": ("nit" if opp_st.is_nit else "maniac" if opp_st.is_maniac
                         else "calling station" if opp_st.is_station else "tag" if opp_st.is_tag
                         else "random-like" if opp_st.is_random_like else "unknown"),
                "vpip": round(float(opp_st.vpip_r), 3),
                "pfr": round(float(opp_st.pfr_r), 3),
                "aggression_factor": round(float(opp_st.af), 2),
                "fold_to_cbet": round(float(opp_st.fold_to_cbet_r), 3),
                "three_bet": round(float(opp_st.three_bet_r), 3),
                "river_bluff": round(float(opp_st.river_bluff_r), 3),
                "hands_seen": int(getattr(opp_st, "hands_seen", 0)),
            },
            "rule_says": {"class": teacher_cls, "label": CLS_NAMES[teacher_cls],
                          "action": _fmt_action(teacher_action)},
            "neural_net": {
                "chosen_class": chosen_cls,
                "chosen_label": CLS_NAMES[chosen_cls],
                "probabilities": probs,
                "changed_decision": bool(changed),
            },
            "variables": {name: round(float(v), 4) for name, v in zip(FEATURE_NAMES, x)},
        }
        if facing:
            rec["call_math"] = self._facing_threshold(s, binfo, hinfo, eq, hu, opp_st, n_opp, hsum)
        rec["reason"] = self._postflop_reason(rec, chosen_cls, changed, facing, hu, ip)
        return rec

    def _facing_threshold(self, s, binfo, hinfo, eq, hu, opp_st, n_opp, hsum) -> dict:
        """Same numbers the bot uses to decide call vs fold when facing a bet."""
        st = s.street
        to_call = int(s.to_call)
        pot_odds = to_call / max(1, s.pot + to_call)
        bet_frac = hsum["bet_frac"]
        facing_raise = bool(hsum["hero_was_raised_cur"] or hsum["cur_bets"] >= 2)
        spr = s.my_stack / max(self.bb, s.pot)
        cat = hinfo["cat"]
        is_monster = (
            cat >= 6 or hinfo["nut_flush"]
            or (cat == 5 and not binfo["four_flush"])
            or (cat == 4 and not binfo["four_flush"] and not binfo["paired"])
            or hinfo["is_set"]
        )
        is_strong = (
            is_monster or hinfo["is_two_pair"] or hinfo["is_overpair"]
            or (hinfo["is_top_pair"] and hinfo["tp_kicker"] >= 10) or hinfo["is_trips"]
        )
        margin = 0.04
        if st == "river":
            margin = 0.035 if hu else 0.065
        if not hu:
            margin += 0.03 * min(2, n_opp - 1)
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
        strong_override = is_strong and bet_frac <= 0.58 and not (
            opp_st.is_nit and facing_raise and cat <= 1
        )
        if st == "river" and strong_override:
            if facing_raise and eq < pot_odds + 0.02:
                strong_override = False
            elif eq < pot_odds - 0.04:
                strong_override = False
        threshold = pot_odds + margin - implied_disc
        return {
            "call_threshold": round(threshold, 4),
            "margin": round(margin, 4),
            "implied_odds_discount": round(implied_disc, 4),
            "equity_needed_percent": round(threshold * 100, 1),
            "strong_hand_override": bool(strong_override),
            "auto_call_close_stack": bool(eq >= 0.42 and spr <= 0.45),
        }

    def _postflop_reason(self, rec, chosen_cls, changed, facing, hu, ip) -> str:
        eq = rec["equity"]
        po = rec["pot_odds"]
        hand = rec["hand_read"]["made_hand"]
        parts = []
        if changed:
            parts.append(
                f"The neural net overruled the rule ({rec['rule_says']['label']} -> "
                f"{CLS_NAMES[chosen_cls]})."
            )
        else:
            parts.append(f"Rule and neural net agree: {CLS_NAMES[chosen_cls]}.")
        cm = rec.get("call_math") or {}
        if facing and chosen_cls == 0:
            if cm.get("strong_hand_override") or cm.get("auto_call_close_stack"):
                parts.append("Fold chosen by the neural net; the rule wanted to call.")
            else:
                parts.append(
                    f"Fold: equity {_pct(eq)} is below the call line "
                    f"{cm.get('equity_needed_percent', 0):.1f}% (pot odds {_pct(po)} "
                    f"+ margin {_pct(cm.get('margin', 0))} "
                    f"- implied odds {_pct(cm.get('implied_odds_discount', 0))})."
                )
        elif facing and chosen_cls == 1:
            if cm.get("strong_hand_override"):
                parts.append(
                    f"Call: strong made hand ({hand}) against a small bet "
                    f"({rec['spot']['bet_frac_of_pot'] * 100:.0f}% pot), so the bot calls."
                )
            elif cm.get("auto_call_close_stack"):
                parts.append("Call: the stack is short compared with the pot, so the bot calls.")
            else:
                parts.append(
                    f"Call: equity {_pct(eq)} is above the call line "
                    f"{cm.get('equity_needed_percent', 0):.1f}% (pot odds {_pct(po)} "
                    f"+ margin {_pct(cm.get('margin', 0))} "
                    f"- implied odds {_pct(cm.get('implied_odds_discount', 0))})."
                )
        elif chosen_cls == 2:
            parts.append(
                f"{'Raise' if facing else 'Bet'}: equity {_pct(eq)}, made hand {hand}, "
                f"board wetness {rec['board_read']['wetness']:.2f}, "
                f"{'heads-up' if hu else str(rec['spot']['opponents_in_hand']) + ' opponents'}, "
                f"{'in position' if ip else 'out of position'}."
            )
        else:
            parts.append(
                f"Check: no bet is worth it here. Equity {_pct(eq)}, made hand {hand}, "
                f"board wetness {rec['board_read']['wetness']:.2f}, "
                f"{'heads-up' if hu else str(rec['spot']['opponents_in_hand']) + ' opponents'}, "
                f"{'in position' if ip else 'out of position'}."
            )
        return " ".join(parts)

    # ---------- preflop record ----------
    def _preflop_record(self, s: State, action: dict) -> dict:
        bb = self.bb
        hk = hand_key(s.hole_cards)
        pct = hand_percentile(hk)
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
        to_call = int(s.to_call)
        pot_odds = to_call / max(1, s.pot + to_call) if to_call > 0 else 0.0
        action_kind = action.get("action")

        rec: dict = {
            "kind": "preflop",
            "street": "preflop",
            "position": POSITIONS[seat] if 0 <= seat < 6 else str(seat),
            "hand_key": hk,
            "hand_percentile": round(float(pct), 2),
            "pot_odds": round(pot_odds, 4),
            "raises_so_far": raises,
            "limpers_so_far": limpers,
            "callers_after_raise": callers_after_raise,
            "last_raise_bb": round(last_raise_amt / bb, 2),
            "in_position_vs_raiser": None,
        }

        if raises == 0 and limpers == 0:
            rec["spot"] = "unopened"
            base = RFI_PCT.get(seat, 24.0)
            notes = []
            if behind and all(self._opp_stat(s, o).is_nit for o in behind):
                base = min(74.0, base + 16.0)
                notes.append("all players behind are nits (+16)")
            elif behind_prof["n_station"] >= 1 and seat in (4, 5, 0):
                base = max(20.0, base - 5.0)
                notes.append("a calling station is behind (-5)")
            rec["open_threshold_percentile"] = round(base, 1)
            rec["threshold_notes"] = notes
            if seat == 1:
                rec["reason"] = "Big blind with no raise: the bot checks (free flop)."
            elif action_kind == "raise":
                amt = action.get("amount")
                rec["reason"] = (
                    f"Open raise: {hk} is at percentile {pct:.1f} (0 = best), inside the "
                    f"{POSITIONS[seat]} open range (opens down to {base:.1f}). Raised to {amt}."
                )
            else:
                rec["reason"] = (
                    f"{'Fold' if action_kind == 'fold' else 'Check'}: {hk} is at percentile "
                    f"{pct:.1f} (0 = best), outside the {POSITIONS[seat]} open range "
                    f"(opens down to {base:.1f})."
                )
        elif raises == 0 and limpers >= 1:
            rec["spot"] = "limped pot"
            iso = RFI_PCT.get(seat, 24.0)
            if seat == 1:
                iso = 18.0
            has_station = all_prof["n_station"] >= 1
            if has_station:
                iso = min(28.0, iso * 0.92)
            is_oop = seat in (0, 1)
            iso_size = int((3.5 + 1.0 * limpers + (0.75 if is_oop else 0.0)) * bb)
            rec["iso_threshold_percentile"] = round(iso, 1)
            rec["iso_size_chips"] = iso_size
            if action_kind == "raise":
                rec["reason"] = (
                    f"Isolate raise: {hk} is at percentile {pct:.1f}, inside the isolate range "
                    f"(raises down to {iso:.1f}) with {limpers} limper(s). Raised to "
                    f"{action.get('amount')}."
                )
            elif action_kind == "call":
                reasons = []
                if seat == 0 and pct <= 52.0:
                    reasons.append(f"small blind and {hk} is inside 52.0")
                if s.to_call <= bb:
                    reasons.append(f"call costs at most one big blind ({to_call})")
                rec["reason"] = (
                    f"Call: {hk} is at percentile {pct:.1f}, outside the isolate range "
                    f"({iso:.1f}), but the bot calls because " + " and ".join(reasons or ["the price is low"]) + "."
                )
            else:
                rec["reason"] = (
                    f"{'Check' if action_kind == 'check' else 'Fold'}: {hk} is at percentile "
                    f"{pct:.1f}, outside the isolate range ({iso:.1f})"
                    + ("" if action_kind == "check" else f" and the call costs {to_call} chips.")
                )
        elif raises == 1:
            rec["spot"] = "facing an open raise"
            raiser_st = self._opp_stat(s, first_raiser)
            is_steal = first_raiser in (4, 5, 0)
            is_ip = botmod.POSTFLOP_ORDER.get(seat, seat) > botmod.POSTFLOP_ORDER.get(first_raiser, first_raiser)
            raise_bb = last_raise_amt / bb
            rec["in_position_vs_raiser"] = bool(is_ip)
            rec["raiser_position"] = POSITIONS[first_raiser] if 0 <= first_raiser < 6 else str(first_raiser)
            rec["raiser_type"] = ("nit" if raiser_st.is_nit else "maniac" if raiser_st.is_maniac
                                  else "calling station" if raiser_st.is_station else "tag"
                                  if raiser_st.is_tag else "random-like" if raiser_st.is_random_like else "unknown")
            val_3b = hk in botmod.THREE_BET_VALUE or pct <= 6.5
            if raiser_st.is_nit and hk in ("TT", "AQs"):
                val_3b = False
            if (raiser_st.is_station or raiser_st.is_maniac) and (pct <= 13.0 or hk in ("AQo", "AJs", "KQs")):
                val_3b = True
            rec["three_bet_value"] = bool(val_3b)
            rec["three_bet_bluff"] = bool(action_kind == "raise" and not val_3b)
            call_pct = 32.0 if is_ip else 20.0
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
                elif raise_bb <= 3.5:
                    call_pct = max(call_pct, 34.0 if is_steal else 24.0)
                else:
                    call_pct = max(14.0, 22.0 - (raise_bb - 3.5) * 2.5)
            rec["call_threshold_percentile"] = round(call_pct, 1)
            rec["call_max_chips_rule"] = int(max(5.5 * bb, 0.25 * s.pot + 2 * bb))
            if action_kind == "raise":
                why = "value 3-bet" if val_3b else "bluff 3-bet"
                rec["reason"] = (
                    f"{why.capitalize()}: {hk} (percentile {pct:.1f}) vs a {raise_bb:.1f}bb open "
                    f"from {rec['raiser_position']} ({rec['raiser_type']}). Raised to {action.get('amount')}."
                )
            elif action_kind == "call":
                if raise_bb >= 7.0 and (hk in ("AA", "KK", "QQ", "AKs", "AKo") or (pct <= 5.0 and raise_bb <= 12.0)):
                    rec["reason"] = (
                        f"Call: the open is large ({raise_bb:.1f}bb); the bot calls only with "
                        f"premium or pair hands and {hk} qualifies (percentile {pct:.1f})."
                    )
                elif pct <= call_pct:
                    rec["reason"] = (
                        f"Call: {hk} is at percentile {pct:.1f}, inside the call range "
                        f"({'in position' if is_ip else 'out of position'}, calls down to "
                        f"{call_pct:.1f}); pot odds {_pct(pot_odds)}."
                    )
                elif to_call <= 4.0 * bb and s.my_stack >= to_call * 14 and hk in botmod.SPECULATIVE_CALL:
                    rec["reason"] = (
                        f"Call: {hk} is a speculative hand, the price is low ({to_call} chips, "
                        f"at most 4bb) and the stack is deep enough (percentile {pct:.1f})."
                    )
                elif pot_odds <= 0.32 and pct <= 62.0:
                    rec["reason"] = (
                        f"Call: cheap pot odds {_pct(pot_odds)} (<= 32%) and {hk} is at "
                        f"percentile {pct:.1f} (<= 62.0)."
                    )
                else:
                    rec["reason"] = f"Call: {hk} at percentile {pct:.1f}; pot odds {_pct(pot_odds)}."
            else:
                reasons = []
                if pct > call_pct:
                    reasons.append(f"{hk} is at percentile {pct:.1f}, worse than the call line {call_pct:.1f}")
                else:
                    reasons.append(
                        f"the call costs {to_call} chips, more than the bot will pay with {hk} "
                        f"(line {rec['call_max_chips_rule']} chips)"
                    )
                if raise_bb >= 7.0 and not (hk in ("AA", "KK", "QQ", "AKs", "AKo") or (pct <= 5.0 and raise_bb <= 12.0)):
                    reasons.append(f"the open is {raise_bb:.1f}bb (7bb or more, so only premium hands call)")
                if not (pot_odds <= 0.32 and pct <= 62.0):
                    reasons.append(f"pot odds {_pct(pot_odds)} are not cheap enough (needs <= 32% with a top-62% hand)")
                if hk not in botmod.SPECULATIVE_CALL:
                    reasons.append(f"{hk} is not in the speculative call list")
                rec["reason"] = "Fold: " + "; ".join(reasons) + "."
        elif raises == 2:
            rec["spot"] = "facing a 3-bet"
            tb_st = self._opp_stat(s, last_raiser)
            is_ip = botmod.POSTFLOP_ORDER.get(seat, seat) > botmod.POSTFLOP_ORDER.get(last_raiser, last_raiser)
            rec["in_position_vs_raiser"] = bool(is_ip)
            four_val = hk in botmod.FOUR_BET_VALUE
            if tb_st.is_nit and hk == "AKo":
                four_val = False
            if tb_st.is_maniac and hk in ("JJ", "TT", "AQs"):
                four_val = True
            call_pct = 16.0 if is_ip else 12.0
            if tb_st.is_nit:
                call_pct = 7.5
            elif tb_st.is_maniac or tb_st.is_random_like:
                call_pct = 20.0
            rec["call_threshold_percentile"] = round(call_pct, 1)
            rec["four_bet_value"] = bool(four_val)
            rec["four_bet_bluff"] = bool(action_kind == "raise" and not four_val)
            if action_kind == "raise" or action_kind == "allin":
                why = "value 4-bet" if four_val else "bluff 4-bet"
                rec["reason"] = f"{why.capitalize()}: {hk} (percentile {pct:.1f}). Move: {_fmt_action(action)}."
            elif action_kind == "call":
                rec["reason"] = (
                    f"Call: {hk} is at percentile {pct:.1f}, inside the defend range vs a 3-bet "
                    f"({'in position' if is_ip else 'out of position'}, calls down to {call_pct:.1f}); "
                    f"pot odds {_pct(pot_odds)}, call {to_call} chips."
                )
            else:
                rec["reason"] = (
                    f"Fold: {hk} is at percentile {pct:.1f}, outside the defend range vs a 3-bet "
                    f"(calls down to {call_pct:.1f}); call costs {to_call} chips; pot odds {_pct(pot_odds)}."
                )
        else:
            rec["spot"] = "facing a 4-bet or more"
            if action_kind == "fold":
                rec["reason"] = (
                    f"Fold: facing {raises} raises ({hk}, percentile {pct:.1f}); the bot folds "
                    f"because the hand is not in its stacking/calling list for this price ({to_call} chips)."
                )
            elif action_kind == "call":
                rec["reason"] = (
                    f"Call: {hk} (percentile {pct:.1f}) is in the bot's call list vs {raises} raises "
                    f"for {to_call} chips."
                )
            else:
                rec["reason"] = f"{_fmt_action(action)}: {hk} (percentile {pct:.1f}) is in the bot's value list."
        return rec
