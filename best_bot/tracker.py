"""Bayesian opponent modeling keyed by anonymous player ID (p0..p5) within a 100-hand session."""
from __future__ import annotations

from eval_fast import eval_cards, score_cat, to_ints


class OppStats:
    """Empirical-Bayes smoothed statistics for one opponent."""
    __slots__ = (
        "hands", "vpip", "pfr", "limp",
        "three_bet_opps", "three_bet",
        "fold_to_open_opps", "fold_to_open",
        "fold_to_3bet_opps", "fold_to_3bet",
        "cbet_opps", "cbet",
        "fold_to_cbet_opps", "fold_to_cbet",
        "post_bet_raise", "post_call", "post_fold",
        "saw_flop", "wtsd", "wsd_opps", "wsd_wins",
        "river_bets", "river_showdowns", "river_weak_bets",
        "big_bet_calls", "big_bet_folds",
        "total_bet_frac", "bet_frac_count",
        "fold_to_steal_opps", "fold_to_steal",
        "agg_hands", "agg_lost",
    )

    def __init__(self) -> None:
        self.hands = 0
        self.vpip = 0
        self.pfr = 0
        self.limp = 0
        self.three_bet_opps = 0
        self.three_bet = 0
        self.fold_to_open_opps = 0
        self.fold_to_open = 0
        self.fold_to_3bet_opps = 0
        self.fold_to_3bet = 0
        self.cbet_opps = 0
        self.cbet = 0
        self.fold_to_cbet_opps = 0
        self.fold_to_cbet = 0
        self.post_bet_raise = 0
        self.post_call = 0
        self.post_fold = 0
        self.saw_flop = 0
        self.wtsd = 0
        self.wsd_opps = 0
        self.wsd_wins = 0
        self.river_bets = 0
        self.river_showdowns = 0
        self.river_weak_bets = 0
        self.big_bet_calls = 0
        self.big_bet_folds = 0
        self.total_bet_frac = 0.0
        self.bet_frac_count = 0
        self.fold_to_steal_opps = 0
        self.fold_to_steal = 0
        self.agg_hands = 0
        self.agg_lost = 0

    def _rate(self, num: float, den: float, prior_mean: float, prior_w: float) -> float:
        return (num + prior_mean * prior_w) / (den + prior_w)

    @property
    def vpip_r(self) -> float:
        return self._rate(self.vpip, self.hands, 0.28, 10.0)

    @property
    def pfr_r(self) -> float:
        return self._rate(self.pfr, self.hands, 0.20, 10.0)

    @property
    def three_bet_r(self) -> float:
        return self._rate(self.three_bet, self.three_bet_opps, 0.07, 10.0)

    @property
    def fold_to_open_r(self) -> float:
        return self._rate(self.fold_to_open, self.fold_to_open_opps, 0.62, 8.0)

    @property
    def fold_to_steal_r(self) -> float:
        return self._rate(self.fold_to_steal, self.fold_to_steal_opps, 0.55, 6.0)

    @property
    def fold_to_3bet_r(self) -> float:
        return self._rate(self.fold_to_3bet, self.fold_to_3bet_opps, 0.52, 6.0)

    @property
    def cbet_r(self) -> float:
        return self._rate(self.cbet, self.cbet_opps, 0.58, 6.0)

    @property
    def fold_to_cbet_r(self) -> float:
        return self._rate(self.fold_to_cbet, self.fold_to_cbet_opps, 0.44, 6.0)

    @property
    def af(self) -> float:
        """Smoothed aggression factor: (bet+raise) / call."""
        return (self.post_bet_raise + 4.0) / (self.post_call + 3.0)

    @property
    def wtsd_r(self) -> float:
        return self._rate(self.wtsd, self.saw_flop, 0.30, 8.0)

    @property
    def fold_post_r(self) -> float:
        faced = self.post_call + self.post_fold + self.post_bet_raise * 0.25
        return self._rate(self.post_fold, faced, 0.38, 10.0)

    @property
    def river_bluff_r(self) -> float:
        return self._rate(self.river_weak_bets, self.river_showdowns, 0.22, 6.0)

    @property
    def bluff_score(self) -> float:
        return self._rate(self.agg_lost, self.agg_hands, 0.25, 6.0)

    @property
    def aggression_score(self) -> float:
        return self.af

    @property
    def is_tag(self) -> bool:
        """Tight-aggressive regular (TAG): tighter range but high postflop aggression."""
        if self.hands < 10:
            return False
        if 0.13 <= self.vpip_r < 0.32 and self.af > 1.55:
            return True
        if self.vpip_r < 0.30 and self.pfr_r > 0.14 and self.af > 1.35:
            return True
        return False

    @property
    def is_station(self) -> bool:
        """Calling station / fish: plays lots of hands, rarely folds postflop, low aggression."""
        if self.is_tag or self.is_maniac:
            return False
        return (
            (self.hands >= 8 and self.vpip_r > 0.48 and self.af < 1.05 and self.fold_post_r < 0.28)
            or (self.fold_to_cbet_opps >= 5 and self.fold_to_cbet_r < 0.25 and self.af < 1.2)
            or (self.hands >= 10 and self.vpip_r > 0.62 and self.pfr_r < 0.14)
        )

    @property
    def is_nit(self) -> bool:
        """Tight passive nit: plays few hands, folds frequently, low aggression."""
        if self.is_tag or self.is_maniac:
            return False
        return (
            (self.hands >= 8 and self.vpip_r < 0.22 and self.af <= 1.6)
            or (self.fold_to_cbet_opps >= 5 and self.fold_to_cbet_r > 0.58 and self.af <= 1.6)
            or (self.hands >= 8 and self.vpip_r < 0.28 and self.fold_post_r > 0.48 and self.af <= 1.6 and self.pfr_r < 0.18)
        )

    @property
    def is_maniac(self) -> bool:
        """Loose-aggressive / maniac / random bluffer (never a tight TAG)."""
        if self.is_tag:
            return False
        return (
            (self.hands >= 8 and self.af > 2.4 and self.vpip_r >= 0.30)
            or (self.hands >= 10 and self.pfr_r > 0.34 and self.vpip_r > 0.40)
            or (self.three_bet_opps >= 5 and self.three_bet_r > 0.18 and self.vpip_r >= 0.28)
            or (self.river_showdowns >= 4 and self.river_bluff_r > 0.42 and self.vpip_r >= 0.30)
        )

    @property
    def is_random_like(self) -> bool:
        """Detects random/chaotic callers who call wide pre & post with random hands."""
        return (
            self.hands >= 12
            and self.vpip_r > 0.58
            and 0.12 <= self.pfr_r <= 0.30
            and self.af < 0.9
        )


class PlayerTracker:
    def __init__(self, bb: int = 100) -> None:
        self.bb = bb
        self.stats: dict[str, OppStats] = {}
        self.my_id: str | None = None

    def get(self, pid: str) -> OppStats:
        st = self.stats.get(pid)
        if st is None:
            st = OppStats()
            self.stats[pid] = st
        return st

    def update_hand(self, result: dict) -> None:
        """Update all opponents' stats from a hand_end message."""
        players = result.get("players") or []
        history = result.get("history") or []
        payoffs = result.get("payoffs") or []
        shown = result.get("shown") or {}
        board_str = result.get("board") or []
        n = len(players)
        if n == 0:
            return

        for s in range(n):
            pid = players[s]
            if pid == self.my_id:
                continue
            self.get(pid).hands += 1

        # Preflop parsing
        pre_raises = 0
        first_raiser = -1
        pfa = -1
        vpip_done = [False] * n
        pfr_done = [False] * n
        faced_open = [False] * n
        faced_3bet = [False] * n
        saw_flop = [True] * n
        folded = [False] * n
        river_bet_by = [False] * n
        raised_hand = [False] * n

        # Track street progression for c-bet and fold-to-cbet
        flop_bets = 0
        flop_cbet_seat = -1
        cbet_opp_given = False

        for h in history:
            st = h["street"]
            s = h["seat"]
            act = h["action"]
            if s < 0 or s >= n:
                continue
            pid = players[s]
            ost = self.get(pid) if pid != self.my_id else None

            if st == "preflop":
                if act == "fold":
                    folded[s] = True
                    saw_flop[s] = False
                    if ost is not None:
                        if pre_raises == 1 and not faced_open[s]:
                            faced_open[s] = True
                            ost.fold_to_open_opps += 1
                            ost.fold_to_open += 1
                            if first_raiser in (0, 4, 5) and s in (0, 1):
                                ost.fold_to_steal_opps += 1
                                ost.fold_to_steal += 1
                        elif pre_raises >= 2 and s == first_raiser and not faced_3bet[s]:
                            faced_3bet[s] = True
                            ost.fold_to_3bet_opps += 1
                            ost.fold_to_3bet += 1
                elif act == "call":
                    if ost is not None:
                        if not vpip_done[s]:
                            ost.vpip += 1
                            vpip_done[s] = True
                        if pre_raises == 0:
                            ost.limp += 1
                        elif pre_raises == 1 and not faced_open[s]:
                            faced_open[s] = True
                            ost.fold_to_open_opps += 1
                            ost.three_bet_opps += 1
                            if first_raiser in (0, 4, 5) and s in (0, 1):
                                ost.fold_to_steal_opps += 1
                        elif pre_raises >= 2 and s == first_raiser and not faced_3bet[s]:
                            faced_3bet[s] = True
                            ost.fold_to_3bet_opps += 1
                elif act == "raise":
                    raised_hand[s] = True
                    if ost is not None:
                        if not vpip_done[s]:
                            ost.vpip += 1
                            vpip_done[s] = True
                        if not pfr_done[s]:
                            ost.pfr += 1
                            pfr_done[s] = True
                        if pre_raises == 1:
                            ost.three_bet_opps += 1
                            ost.three_bet += 1
                            if not faced_open[s]:
                                faced_open[s] = True
                                ost.fold_to_open_opps += 1
                            if first_raiser in (0, 4, 5) and s in (0, 1):
                                ost.fold_to_steal_opps += 1
                        elif pre_raises >= 2 and s == first_raiser and not faced_3bet[s]:
                            faced_3bet[s] = True
                            ost.fold_to_3bet_opps += 1
                    pre_raises += 1
                    if pre_raises == 1:
                        first_raiser = s
                    pfa = s
            else:
                # Postflop action
                if st == "flop":
                    if s == pfa and flop_bets == 0 and not cbet_opp_given:
                        cbet_opp_given = True
                        if ost is not None:
                            ost.cbet_opps += 1
                        if act == "raise":
                            if ost is not None:
                                ost.cbet += 1
                            flop_cbet_seat = s
                    elif flop_cbet_seat >= 0 and flop_bets == 1 and s != flop_cbet_seat:
                        if ost is not None:
                            ost.fold_to_cbet_opps += 1
                            if act == "fold":
                                ost.fold_to_cbet += 1
                    if act == "raise":
                        flop_bets += 1

                if st == "river" and act == "raise":
                    river_bet_by[s] = True
                    if ost is not None:
                        ost.river_bets += 1

                if act == "fold":
                    folded[s] = True
                    if ost is not None:
                        ost.post_fold += 1
                elif act == "call":
                    if ost is not None:
                        ost.post_call += 1
                elif act == "raise":
                    raised_hand[s] = True
                    if ost is not None:
                        ost.post_bet_raise += 1

        # WTSD / W$SD / river bluff detection
        board_ints = to_ints(board_str) if len(board_str) == 5 else None
        for s in range(n):
            pid = players[s]
            if pid == self.my_id:
                continue
            ost = self.get(pid)
            if saw_flop[s]:
                ost.saw_flop += 1
                sk = str(s)
                if sk in shown or s in shown:
                    ost.wtsd += 1
                    ost.wsd_opps += 1
                    if s < len(payoffs) and payoffs[s] > 0:
                        ost.wsd_wins += 1
                    # Check if a river bettor showed down a weak hand (bluff!)
                    if river_bet_by[s] and board_ints is not None:
                        cards = shown.get(sk) or shown.get(s)
                        if cards and len(cards) == 2:
                            ost.river_showdowns += 1
                            hc = to_ints(cards)
                            cat = score_cat(eval_cards(hc + board_ints))
                            b_cat = score_cat(eval_cards(board_ints))
                            # High card or playing the board or weak bottom pair
                            if cat == 0 or cat == b_cat:
                                ost.river_weak_bets += 1

        # Aggressive-hand tracking for bluff scoring
        for s in range(n):
            pid = players[s]
            if pid == self.my_id:
                continue
            if not raised_hand[s]:
                continue
            ost = self.get(pid)
            ost.agg_hands += 1
            if s < len(payoffs) and payoffs[s] < 0:
                ost.agg_lost += 1
