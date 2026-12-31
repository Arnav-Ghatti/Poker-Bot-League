"""Replay a match hand log with the current bot (mybot/) in our seat.

Input (any of these, as text):
  * league match log JSONL (one hand_end object per line)
  * JSON array of those hand objects
  * review JSON {"hands": [...]} (passed through as it is)

Output: one review payload with every hand, all actions, and a decision
record for each move our bot made.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
for p in (str(ROOT), str(HERE), str(ROOT / "mybot")):
    if p not in sys.path:
        sys.path.insert(0, p)

import localplay as lp  # noqa: E402
from instrument import ReviewBot, State  # noqa: E402

BB = lp.BB
POSITIONS = ["SB", "BB", "UTG", "HJ", "CO", "BTN"]


class LogOpponent:
    """Repeats the logged actions of one opponent (clamped to legal)."""

    def __init__(self, queues: dict[str, list[tuple[str, int]]]):
        self.queues = queues

    def act(self, req: dict) -> dict:
        st = req["street"]
        legal = req["legal"]
        q = self.queues.get(st)
        if q:
            act, amt = q.pop(0)
        else:
            act, amt = ("check" if legal["check"] else "fold"), 0
        if act == "fold":
            return {"action": "fold"} if legal["fold"] else {"action": "check"}
        if act == "check":
            return {"action": "check"} if legal["check"] else {"action": "fold"}
        if act == "call":
            return {"action": "call"} if legal["call"] else {"action": "check"}
        if act in ("raise", "bet", "allin"):
            r = legal["raise"]
            if r is None:
                return {"action": "call"} if legal["call"] else {"action": "check"}
            target = r["max"] if act == "allin" else int(amt)
            target = max(r["min"], min(r["max"], target))
            return {"action": "raise", "amount": target}
        return {"action": "check"} if legal["check"] else {"action": "fold"}


def _parse_rows(text: str):
    t = text.replace("\ufeff", "").strip()
    if not t:
        raise ValueError("The file is empty.")
    try:
        parsed = json.loads(t)
    except json.JSONDecodeError:
        rows = []
        for i, line in enumerate(t.splitlines()):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                raise ValueError(f"Line {i + 1} is not valid JSON.")
        return rows
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict):
        if isinstance(parsed.get("hands"), list):
            return parsed["hands"]
        if isinstance(parsed.get("sessions"), list):
            rows = []
            for s in parsed["sessions"]:
                rows.extend(s.get("hand_list") or [])
            return rows
        if isinstance(parsed.get("hand_list"), list):
            return parsed["hand_list"]
        if "history" in parsed or "actions" in parsed:
            return [parsed]
    raise ValueError("No hands found in this file.")


def _is_review_hand(h) -> bool:
    return isinstance(h, dict) and (isinstance(h.get("actions"), list)
                                    or (isinstance(h.get("players"), list)
                                        and h["players"] and isinstance(h["players"][0], dict)))


def _pot_trace(history: list[dict]) -> list[int]:
    pot = lp.SB + lp.BB
    bets = [0] * lp.N
    bets[0] = lp.SB
    bets[1] = lp.BB
    cur = "preflop"
    out = []
    for h in history:
        if h["street"] != cur:
            cur = h["street"]
            bets = [0] * lp.N
        seat = int(h["seat"])
        act = h["action"]
        if act == "call":
            amt = int(h.get("amount", 0) or 0)
            bets[seat] += amt
            pot += amt
        elif act == "raise":
            target = int(h.get("amount", bets[seat]) or bets[seat])
            pot += max(0, target - bets[seat])
            bets[seat] = target
        out.append(pot)
    return out


def _clean(obj):
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        if obj != obj or obj in (float("inf"), float("-inf")):
            return None
        return round(obj, 6)
    try:
        return _clean(float(obj))
    except Exception:
        return str(obj)


def _deal_cards(row: dict, rng: random.Random):
    seat = int(row["seat"])
    hole: list = [None] * lp.N
    known: list[bool] = [False] * lp.N
    raw_hole = row.get("hole_cards")

    # A local play log can carry every seat's hole cards:
    #   hole_cards = [["As", "Kd"], ...] or {"0": [...], ...}
    full = None
    if isinstance(raw_hole, list) and len(raw_hole) == lp.N and all(
            isinstance(x, (list, tuple)) and len(x) == 2 for x in raw_hole):
        full = [list(x) for x in raw_hole]
    elif isinstance(raw_hole, dict):
        cand = [None] * lp.N
        got = False
        for k, v in raw_hole.items():
            try:
                s = int(k)
            except Exception:
                continue
            if 0 <= s < lp.N and isinstance(v, (list, tuple)) and len(v) == 2:
                cand[s] = list(v)
                got = True
        if got:
            full = cand
    if full is not None:
        for s, cards in enumerate(full):
            if cards is not None:
                hole[s] = list(cards)
                known[s] = True
    elif isinstance(raw_hole, list) and len(raw_hole) == 2:
        hole[seat] = list(raw_hole)
        known[seat] = True

    board_log = list(row.get("board") or [])
    shown = {}
    for k, v in (row.get("shown") or {}).items():
        s = int(k)
        if s != seat and isinstance(v, list) and len(v) == 2:
            shown[s] = list(v)
    for s, cards in shown.items():
        hole[s] = cards
        known[s] = True

    used = set(board_log)
    for cards in hole:
        if cards is not None:
            used |= set(cards)
    deck = [c for c in lp.DECK if c not in used]
    rng.shuffle(deck)
    for s in range(lp.N):
        if hole[s] is None:
            hole[s] = [deck.pop(), deck.pop()]
    board5 = board_log[:5]
    while len(board5) < 5:
        board5.append(deck.pop())
    return hole, board5, known


def _as_raw(row: dict) -> dict:
    """Turn a review-format hand (with 'actions') into a raw match-log hand."""
    if not isinstance(row, dict):
        return row
    if "history" in row and "hole_cards" in row:
        return row
    if "actions" not in row:
        return row
    players = row.get("players") or []
    names = []
    for p in players:
        if isinstance(p, dict):
            n = str(p.get("name") or "").replace(" (us)", "").strip()
            names.append(n if n else "p%d" % len(names))
        else:
            names.append(str(p))
    while len(names) < 6:
        names.append("p%d" % len(names))
    seat = int(row.get("our_seat", 0))
    hole = None
    for p in players:
        if isinstance(p, dict) and int(p.get("seat", -1)) == seat and isinstance(p.get("hole_cards"), list):
            hole = p["hole_cards"]
            break
    if not hole:
        hole = ["As", "Ah"]
    history = []
    for a in row.get("actions") or []:
        history.append({"seat": int(a["seat"]), "street": a["street"],
                        "action": a["action"], "amount": a.get("amount")})
    board = row.get("logged_board") or row.get("board") or row.get("board_5") or []
    shown = {}
    for p in players:
        if isinstance(p, dict):
            s = int(p.get("seat", -1))
            if s != seat and isinstance(p.get("hole_cards"), list) and len(p["hole_cards"]) == 2:
                shown[str(s)] = p["hole_cards"]
    payoffs = row.get("payoffs") or [0] * 6
    return {
        "type": "hand_end", "hand": row.get("hand", 0), "board": list(board),
        "payoffs": [int(x) if not isinstance(x, bool) else 0 for x in payoffs],
        "shown": shown, "history": history, "players": names,
        "seat": seat, "hole_cards": list(hole),
    }


def replay_rows(rows: list[dict], label: str = "match") -> dict:
    rows = [_as_raw(r) for r in rows]
    rng = random.Random(20261230)
    hands_out = []
    total_chips = 0
    bot: ReviewBot | None = None
    cur_session = None
    used_bot = None

    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        if row.get("type") not in (None, "hand_end"):
            continue
        if "seat" not in row or "hole_cards" not in row or "history" not in row:
            continue
        me = int(row["seat"])
        ids = row.get("players") or [f"p{j}" for j in range(lp.N)]
        hand_no = int(row.get("hand", i))
        session = hand_no // 100
        if bot is None or session != cur_session:
            cur_session = session
            bot = ReviewBot()
            bot.rng = random.Random(42)
            bot.on_start({
                "protocol": 1, "players": lp.N, "small_blind": lp.SB, "big_blind": lp.BB,
                "starting_stack": lp.STACK, "hands": 100, "you": ids[me],
                "time_bank_ms": 10000,
            })
            used_bot = bot
        bot.decisions.clear()
        hole, board5, known_hole = _deal_cards(row, rng)
        bot.on_hand_start({
            "hand": hand_no, "seat": me, "hole_cards": hole[me], "players": ids, "button": lp.N - 1,
        })

        queues: dict[int, dict[str, list[tuple[str, int]]]] = {}
        for h in row.get("history") or []:
            if int(h["seat"]) == me:
                continue
            queues.setdefault(int(h["seat"]), {}).setdefault(h["street"], []).append(
                (h["action"], int(h.get("amount", 0) or 0))
            )
        opps = {s: LogOpponent(q) for s, q in queues.items()}

        def ask(seat: int, req: dict, _me=me, _ids=ids, _opps=opps):
            req["players"] = _ids
            if seat == _me:
                return bot.act(State(req))
            opp = _opps.get(seat)
            return opp.act(req) if opp is not None else LogOpponent({}).act(req)

        payoffs, history, shown_after, seen = lp.play_hand(hole, board5, ask, hand_no, ids)
        bot.on_hand_end({
            "type": "hand_end", "hand": hand_no, "board": seen, "payoffs": payoffs,
            "shown": {str(k): v for k, v in shown_after.items()}, "history": history,
            "players": ids,
        })

        decisions = list(bot.decisions)
        my_idx = [k for k, h in enumerate(history) if int(h["seat"]) == me]
        history = [dict(h) for h in history]
        for k, idx in enumerate(my_idx):
            if k < len(decisions):
                history[idx]["decision"] = _clean(decisions[k])

        pots = _pot_trace(history)
        actions = []
        for k, h in enumerate(history):
            rec = {
                "step": k + 2,
                "street": h["street"],
                "seat": int(h["seat"]),
                "action": h["action"],
                "amount": int(h["amount"]) if h.get("amount") is not None else None,
                "pot_after": pots[k],
                "auto": bool(h.get("auto", False)),
            }
            if h.get("decision") is not None:
                rec["decision"] = h["decision"]
            actions.append(rec)
        # step 1: the first action; keep step numbering aligned with the game view
        for k, a in enumerate(actions):
            a["step"] = k + 1

        players = []
        for s in range(lp.N):
            if known_hole[s]:
                cards = list(hole[s])
                src = "log"
            else:
                cards = None
                src = "hidden"
            players.append({
                "seat": s,
                "name": f"{ids[s]} (us)" if s == me else str(ids[s]),
                "position": POSITIONS[s],
                "hole_cards": cards,
                "cards_source": src,
                # Cards used by the replay for this seat when the log does not
                # contain them. The UI marks these as simulated.
                "sim_cards": None if known_hole[s] else list(hole[s]),
            })

        logged_our = [(h["street"], h["action"], h.get("amount")) for h in (row.get("history") or [])
                      if int(h["seat"]) == me]
        new_our = [(h["street"], h["action"], h.get("amount")) for h in history if int(h["seat"]) == me]
        changed = []
        for k, idx in enumerate(my_idx):
            if k < len(logged_our):
                st, act, amt = logged_our[k]
                nh = history[idx]
                if (st, act, amt) != (nh["street"], nh["action"], nh.get("amount")):
                    changed.append(k + 1)

        logged_history = [dict(h) for h in (row.get("history") or [])]
        logged_pots = _pot_trace(logged_history)
        logged_actions = []
        for k, h in enumerate(logged_history):
            logged_actions.append({
                "step": k + 1,
                "street": h.get("street", "preflop"),
                "seat": int(h["seat"]),
                "action": h["action"],
                "amount": int(h["amount"]) if h.get("amount") is not None else None,
                "pot_after": logged_pots[k],
                "auto": bool(h.get("auto", False)),
            })
        logged_pay = row.get("payoffs")
        logged_payoffs = [int(x) if not isinstance(x, bool) else 0 for x in (logged_pay or [0] * lp.N)]
        while len(logged_payoffs) < lp.N:
            logged_payoffs.append(0)
        logged_our_pay = logged_payoffs[me] if me < len(logged_payoffs) else None
        our_pay = int(payoffs[me])
        total_chips += our_pay
        hands_out.append(_clean({
            "hand": hand_no,
            "session": session,
            "our_seat": me,
            "players": players,
            "board_5": list(board5),
            "logged_board": list(row.get("board") or []),
            "actions": actions,
            "n_actions": len(actions),
            "payoffs": [int(x) for x in payoffs],
            "logged": {
                "actions": logged_actions,
                "n_actions": len(logged_actions),
                "board": list(row.get("board") or []),
                "payoffs": logged_payoffs,
                "our_payoff_chips": logged_our_pay,
            },
            "logged_payoffs": logged_pay,
            "our_payoff_chips": our_pay,
            "our_payoff_bb": round(our_pay / BB, 2),
            "logged_payoff_chips": logged_our_pay,
            "result": "won" if our_pay > 0 else ("lost" if our_pay < 0 else "even"),
            "differs_from_log": len(changed) > 0 or len(logged_our) != len(new_our),
            "changed_our_action_numbers": changed,
            "our_folded": any(int(h["seat"]) == me and h["action"] == "fold" for h in history),
            "logged_our_folded": any(int(h["seat"]) == me and h["action"] == "fold" for h in logged_history),
        }))

    if not hands_out:
        raise ValueError("No hands found in this file. Expected a match log (.jsonl) or JSON hands.")

    n = len(hands_out)
    return {
        "label": label,
        "bot": "current bot (mybot/)",
        "total_hands": n,
        "chips": total_chips,
        "mbb_per_hand": round(total_chips / n / BB * 1000, 1),
        "hands": hands_out,
        "bot_module": str(getattr(used_bot, "__class__", "ReviewBot")),
    }


def replay_text(text: str, label: str = "match") -> dict:
    rows = _parse_rows(text)
    # Always replay with the current bot in our seat. Review-format hands are
    # converted into raw hands first, so the decisions and the score reflect v8.
    return replay_rows(rows, label)
