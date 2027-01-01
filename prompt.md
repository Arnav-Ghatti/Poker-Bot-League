# Handoff Prompt: College Poker Bot League Project

You are taking over an existing poker bot project. Read this whole prompt first. Do not ask for clarification. All commands, paths, rules, numbers, and current results are below.

## 1. Mission

Improve the bot in `mybot/` to maximize **mbb/hand** in the College Poker Bot League. Then verify changes with matches, commit each new version, and upload only when the user asks.

Current bot: **v35** (active submission **207**). It uses v34 rules plus trained params and neural-net weights from a 10-generation run.

Top teams reach about **+2,800 mbb/hand**. Current night-4 result is about **+681 mbb/hand**. The gap is large.

## 2. Hard Rules

- Never print, commit, save, or share `LEAGUE_TOKEN`. It is in the workspace root `.env` as `LEAGUE_TOKEN=...`.
- One bot version per git commit. Keep all old versions in git history. Commit the old version before starting a new one.
- Upload only when the user asks. Uploads must be at least 5 minutes apart.
- Zip `bot.py` at the top of the zip. Limits: 50 MB zipped, 200 MB unzipped, 2,000 files, no symlinks, no absolute paths.
- Bot sandbox: Python 3.12, standard library + numpy + pokerkit only. No internet, 1 GB memory, 1 CPU, 64 processes, read-only code, small `/tmp`.
- Per-decision limit: 1 second. Time bank: 10 seconds per 100-hand session.
- Debug output must go to **stderr only**. stdout is the protocol.
- Keep only one `mybot/` folder in the working directory. Remove extra bot folders when done.
- Replies in English, brief, plain ASD-STE100 style.
- Do not use sudo. Do not run hard-to-undo commands unless the user asks.
- Work inside the project folder.

## 3. Workspace and Environment

Project root: `C:\Users\arnav\OneDrive\Documents\Arnav Ghatti\Poker Bot`

Shell is Git Bash on Windows. Use POSIX paths with forward slashes. `zip` is not installed. Create zips with Python `zipfile`.

Important paths:
- `mybot/` - current bot (v35).
- `mybot.zip` - old zip in root; rebuild a fresh zip before upload.
- `best_bot/` - copy of best trained bot from the 10-gen run. It is untracked.
- `variants/` and `champion/` - trainer scratch folders. They may exist during training. Remove after.
- `train.py` - evolutionary trainer.
- `localplay.py` - local match runner.
- `BOT_DOCS.md` - league docs.
- `.env` - contains `LEAGUE_TOKEN`.
- `review/server.py` - local match review app.
- `report.html`, `bot_guide_v34.html`, `Poker Bot Guide.html` - reports/guides.
- `game.json` - untracked in root.
- Scratch scripts: `C:/Users/arnav/AppData/Local/Temp/scratchpad/`
  - `eval_match.py <bot_dir> <match.jsonl> <project_root>`
  - `agg_streets.py <bot_dir> <project_root> "<comma-separated match ids>"`
  - `dump_streets.py <bot_dir> <match.jsonl> <project_root>`
  - Match logs: `.../scratchpad/league/hands/<id>.jsonl`

Git state:
- Current HEAD: `6f975d8 push to github`
- `55119dd` Bot v35: promote trained params and weights from 10-gen run
- `85f888f` Bot v34: tune speculative late-position rules and bluff-catch weight
- `1010114` Fix review app: add can_call property to State (v33 bot uses s.can_call)
- `d4b3b18` Bot v33: Annie Duke hand groups and opponent bluff scoring

Untracked files at handoff: `best_bot/`, `bot_guide_v34.html`, `game.json`, `report.html`.

## 4. League Format and API

Site: https://pokerbotleague.com
League server: https://league.pokerbotleague.com

Game:
- 6-max No-Limit Texas Hold'em.
- Blinds 50/100. Starting stack 10,000 (100 BB). Stack resets every hand.
- Each deal is played 6 times with seat rotation. Each rotation is a 100-hand session. Bot starts fresh each session.
- Nightly games: 10 tables of 600 hands against random opponent bots. 2 AM Pacific.
- Leaderboard: chips won per hand over last 3 nights. Top 32 after Jan 8-10 play finals Jan 11-13, 2027.
- Score: mbb/hand (chips won / hands / 100 * 1000), with 95% confidence range.
- Seats: 0 = SB, 1 = BB, 2 = UTG, 3 = HJ, 4 = CO, 5 = BTN.
- Postflop action order: seats in order, starting with SB. `POSTFLOP_ORDER` in `ranges.py` defines order.
- `time_bank_ms` starts at 10,000 per session. When it runs out, engine checks/folds for the bot.
- Mistakes become check, or fold if check is illegal. Crashed bot restarts up to 2 times per match. After 50 timeouts/illegal actions in a match, bot is benched.

Protocol (one JSON per line on stdin/stdout, echo `id`):
- `start`: players, small_blind, big_blind, starting_stack, hands, time_bank_ms, you. Reply `{"ready":true,"id":...}`.
- `hand_start`: hand, seat, hole_cards, players, button.
- `act`: hand, street, seat, hole_cards, board, pot, stacks, bets, folded, to_call, legal, history, players, time_bank_ms. Reply `{"action":"fold|check|call|raise|allin","amount":<number>,"id":...}`. `raise.amount` is total bet on this street, between `legal.raise.min` and `legal.raise.max`. `legal.raise` is null when raising is illegal. `bet` is accepted as `raise`.
- `hand_end`: hand, board, payoffs, shown, history, players.
- `end`: finish.

State fields used by bot (SDK `pokerbot.py`):
- `s.hand`, `s.street`, `s.seat`, `s.hole_cards`, `s.board`
- `s.pot`, `s.to_call`, `s.stacks`, `s.bets`, `s.folded`
- `s.my_stack`, `s.my_bet`
- `s.can_check`, `s.can_raise`, `s.min_raise`, `s.max_raise`, `s.can_call`
- `s.legal`, `s.history`, `s.players`, `s.time_bank_ms`

Hooks:
- `on_start(info)` once per session.
- `on_hand_start(hand)` every hand.
- `on_hand_end(result)` every hand. Used by tracker.
- `act(s)` returns one action.

Actions: `fold()`, `check()`, `call()`, `raise_to(x)`, `s.clamp_raise(x)`, `all_in()`.

## 5. Local Testing, Review, and Upload

Local play:
```
python localplay.py mybot
python localplay.py mybot --deals 2 --seed 1
python localplay.py mybot --deals 500
python localplay.py mybot mybot_v2 --deals 500
python localplay.py mybot --log hands.jsonl
```

Match replay:
```
python eval_match.py <bot_dir> <match.jsonl> <project_root>
```
Example using scratchpad:
```
SCR='C:/Users/arnav/AppData/Local/Temp/scratchpad'
ROOT='C:/Users/arnav/OneDrive/Documents/Arnav Ghatti/Poker Bot'
python "$SCR/eval_match.py" "$ROOT/mybot" "$SCR/league/hands/164.jsonl" "$ROOT"
```

Street aggregation:
```
python "$SCR/agg_streets.py" "$ROOT/mybot" "$ROOT" "164,174,181,196,201,215,218,233,239,246"
```
Note: argument order for this script is bot_dir, root, match ids. Do not pass match file path in the root position.

Review app:
```
python review/server.py
```
Open http://127.0.0.1:8765/. It replays a match log with the current bot and can show uploaded bot logs and shown cards.

Upload API:
```
cd 'C:/Users/arnav/OneDrive/Documents/Arnav Ghatti/Poker Bot'
# build zip with Python (zip command is missing)
python -c "import zipfile,os; z=zipfile.ZipFile(r'C:/Users/arnav/AppData/Local/Temp/mybot.zip','w',zipfile.ZIP_DEFLATED); [z.write(os.path.join('mybot',f),f) for f in os.listdir('mybot') if os.path.isfile(os.path.join('mybot',f))]; z.close()"
set -a && . ./.env && set +a
curl -sS -H "Authorization: Bearer $LEAGUE_TOKEN" -F file=@'C:/Users/arnav/AppData/Local/Temp/mybot.zip' https://league.pokerbotleague.com/api/submit
curl -sS -H "Authorization: Bearer $LEAGUE_TOKEN" https://league.pokerbotleague.com/api/me/submissions
```
Never echo the token. Do not print `.env` contents.

API endpoints (same Authorization header):
- `GET /api/me/submissions` - submission list with status, report, stats.
- `GET /api/me/matches/{id}/hands` - hand log JSON lines for a match (own cards plus showdowns).
- `GET /api/me/matches/{id}/stderr` - bot stderr for a match (last 64 KB).
- `GET /api/leaderboard` - leaderboard JSON, no token needed.
- Match ids/results: https://league.pokerbotleague.com/status

Upload limits: up to 20 per team per day (midnight Pacific), at least 5 minutes apart. Latest upload that passed is the one that plays. Upload before midnight Pacific for that night's games.

Current submission:
- Submission 207 (v35) is **active**, passed check.
- Check report: 120 hands, +50,107 chips, 258 decisions, 0 timeouts, 0 invalid, 0 crashes, max think 6.82 ms, empty stderr.
- Submission 139 was the previous active one and is now replaced.

## 6. Current Bot Files

`mybot/` contains:
- `bot.py` - main decision logic and preflop/postflop rules.
- `pokerbot.py` - SDK messenger. Reads JSON, calls bot, writes reply. Catches exceptions and falls back to check/fold.
- `eval_fast.py` - hand evaluator, board analysis, Monte Carlo equity, river Bayesian equity.
- `ranges.py` - 169 hand order, RFI percentages, hand ranges, combo counts.
- `tracker.py` - opponent stats and labels.
- `nn_policy.py` - numpy neural network policy and 38-feature builder.
- `params.json` - tunable params.
- `weights.npz` - neural network weights.

## 7. v34 Preflop Rules (Current)

Hand groups:
- Premium: AA, KK, QQ, AKo, AKs.
- Solid: JJ, TT, 99, 88, 77, AQs, AJs.
- Speculative: 66-22, A2s-ATs, KQs, QJs, JTs, T9s, 98s, 87s, 76s, 65s, 54s, 43s, 32s.
- Other hands fold unless a position rule or cheap call applies.

Playability:
```
boost = 0
if suited: boost += PREFLOP_SUITED_BOOST
if not pair:
    gap = abs(rank0 - rank1)
    if gap == 1: boost += PREFLOP_CONN_BOOST
    elif gap == 2: boost += PREFLOP_GAP2_BOOST
    if min(rank0, rank1) >= T: boost += PREFLOP_HIGH_BOOST
play_pct = max(0, hand_percentile - boost)
```

Preflop cases:
1. Unopened pot (`raises == 0 and limpers == 0`):
   - BB (seat 1) checks.
   - Premium or solid: raise 3 BB from any seat.
   - Speculative: raise 3 BB from HJ/CO/BTN (seats 3,4,5).
   - v34 late positions (SB/CO/BTN = seats 0,4,5): open with any hand if `play_pct <= RFI_PCT[seat] * risk_tolerance`. Raise size 2.5 BB for CO/BTN, 3.0 BB for SB. Else check if possible, else fold.
2. Limped pot (`raises == 0 and limpers >= 1`):
   - BB with premium/solid: raise 3 BB.
   - Other seats with premium/solid: raise `(3 + limpers) BB`.
   - v34 late positions (0,4,5): call if `to_call <= 2 BB`, `my_stack >= to_call * 10`, and hand is suited, connector with gap <= 2, or `play_pct <= 52`.
   - Else check if possible, else fold.
3. Facing one raise (`raises == 1`):
   - Premium: 3-bet to `pot/3 + 1 BB`.
   - Solid: call if possible, else check.
   - v34 speculative/suited/connector/SPECULATIVE_CALL hands in seats 0,1,4,5: call if `to_call <= 4 BB and stack >= to_call * 14`, or `to_call <= 2 BB and stack >= to_call * 10`.
   - Cheap pot odds: any hand calls if `to_call <= 2 BB and pot_odds <= 0.32`.
   - Else fold.
4. Facing a 3-bet (`raises == 2`):
   - Premium: all-in if legal, else call.
   - Solid: call if `to_call <= 12 BB`, else fold.
   - Else fold.
5. Facing a 4-bet or more:
   - Premium: AA/KK/AKs/AKo all-in if legal; QQ calls if `to_call <= 45 BB`; else fold.
   - Solid: call if `to_call <= 10 BB`; else fold.
   - Else fold.

`RFI_PCT` values (from `ranges.py`): UTG 18, HJ 24.5, CO 32.5, BTN 48, SB 44. Check the file before editing.

## 8. Postflop Strategy

Main pipeline in `_act_postflop`:
1. Parse history: pot, current street bets, preflop aggressor (`pfa`), previous street aggressor, per-opponent postflop raises/calls, big bets, river bets.
2. Analyze board: wetness, paired, flush possible, four-flush, four-straight, high card, trips board.
3. Analyze hand: category `cat` (0 high card, 1 pair, 2 two pair, 3 trips, 4 straight, 5 flush, 6 full house, 7 quads, 8 straight flush), draws (FD, nut FD, OESD, gutshot, strong draw, any draw, overcards, BDFD), blockers, playing board, overpair, top pair, kicker.
4. Build opponent ranges from preflop actions and stats, then narrow postflop after raises/big bets.
5. Compute equity.
6. Risk-averse discounts:
   - Paired board without set/trips/two pair: `eq *= 0.85`.
   - Facing bet >= 1.50x pot without monster: `eq *= 0.70`.
7. Run rule teacher (`_postflop_checked_to` or `_postflop_facing_bet`).
8. Optional neural-net override (`_nn_decide`).

Equity:
- Flop/turn: Monte Carlo `range_equity_mc` over opponent ranges.
- River heads-up: exact Bayesian `river_weighted_equity` with action type (`raise`, `bet_big`, `bet_med`, `bet_small`, `check`, `neutral`).
- River `bluff_w`: nit 0.08, maniac 0.42, otherwise 0.20. If `river_showdowns >= 3`, use `clamp(river_bluff_r, 0.08, 0.48)`.
- `is_loose = is_station or is_random_like`.

Simulation budget (`_sim_budget`):
- `time_bank < 900 ms`: 30
- `< 2000`: 80
- `< 4000`: 180
- per-hand time `< 40`: 140
- per-hand time `< 70`: 280
- otherwise: 420
- Facing bet >= 0.4x pot and sims >= 140: multiply by 1.3, cap 560.

Range narrowing:
- Maniac/random: loosen after raises.
- Nit: tighten heavily after raises/big bets.
- TAG: tighten after raises; calls narrow.
- Default: tighten after raises/big bets.
- Random/nit/maniac labels come from `tracker.py`.

Checked-to strategy (`_postflop_checked_to`):
- Monster (`cat >= 6`, nut flush, flush/straight without 4-flush/paired, set) or equity >= 0.86:
  - River: vs station bet 2.00 pot if eq >= 0.94, 1.40 if >= 0.88, else 1.00; else vs nit 0.55, else 0.90/1.35 or 0.72.
  - Flop/turn: vs station 0.95/0.82; wet or multiway 0.78; else 0.56 flop, 0.72 turn.
  - Turn one-pair pot control unless station and eq >= 0.92: check.
  - Occasional slowplay trap vs maniac on dry flop/turn (35%).
- Paired board without set/trips/two pair: check.
- Strong made (two pair, overpair, top pair kicker >= 9, trips) or eq >= 0.72:
  - River: check one-pair with 4-flush/4-straight unless station; station 0.88/0.62; else 0.58/0.40.
  - Flop/turn: station 0.85/0.68; wet/multiway 0.70; else 0.46 flop, 0.62 turn.
  - Turn one-pair pot control unless station.
- River:
  - Station and eq >= 0.51: thin value 0.58 if eq >= 0.62 else 0.44.
  - HU and eq >= 0.63, not playing board, not 4-flush: 0.35.
  - Polarized bluff if HU, not station/random, eq < 0.28, not playing board: base 0.15 vs nit else 0.08; +0.18 flush blocker; +0.08 if board high >= J or flush possible; cap 0.55; bet 0.70 pot.
- Flop:
  - eq >= 0.58 and station or top pair: 0.62 station, 0.42 else.
  - Strong draw, FD HU, OESD HU: 0.64 wet else 0.46; multiway check 40% of time.
  - PFA HU: vs station bet 0.55 if eq >= 0.54 or overcards 2 + BDFD; dry board c-bet 0.32 with frequency 0.88 nit, 0.74 IP, 0.52 OOP; wet board 0.55 if eq >= 0.48 or any draw or overcard + BDFD.
  - PFA multiway: 0.40 if eq >= 0.62 or dry high board and 40% random.
  - IP HU vs non-station/maniac: 0.40 if eq >= 0.48 or any draw or nit 48% random.
- Turn:
  - eq >= 0.59 and HU or station: 0.68 station, 0.46 else.
  - Strong draw or FD HU non-station: 0.62.
  - OESD HU non-station: 0.55 with 68% frequency.
  - HU non-station/random: if previous aggressor is self or none, bluff 0.56 with base 0.18 nit / 0.08 else, +0.10 scary, +0.12 gutshot/blocker, if eq >= 0.45 or random < cap 0.50.
  - Else check.

Facing-bet strategy (`_postflop_facing_bet`):
- v32 missed river draw: if river, chasing FD/straight and missed, high card below queen-high: fold (or check if legal).
- Monster or eq >= 0.84:
  - Occasionally slowplay vs maniac on dry flop/turn (35%).
  - Raise size: if SP <= 1.6 or river, `mult = 1.25` station else 0.88; else `max(min_raise, my_bet + to_call + (pot + to_call) * (0.90 wet else 0.72))`. Jam if target >= my_bet + 0.68 * stack.
- eq >= 0.74 (not nit facing raise with cat <= 2): raise 0.88 vs station else 0.75, if station or wet flop/turn or multiway. Jam at 0.70 stack.
- Strong draw on flop/turn, not facing raise, not station/random, SPR >= 1.8: raise 0.80 with 25% frequency.
- Call/fold:
  - `pot_odds = to_call / (pot + to_call)`
  - Base margin = `0.09 / max(0.2, risk_tolerance)`.
  - River margin = 0.07 HU else 0.10.
  - Multiway margin += 0.05 * min(2, n_opp - 1).
  - Facing raise margin += 0.065.
  - bet_frac >= 0.90: += 0.035; >= 1.50: += 0.045.
  - Nit: += 0.05; += 0.06 if facing raise or bet_frac >= 0.80.
  - Maniac: -= 0.06; -= 0.035 on river if river_bluff_r > 0.35.
  - Random: -= 0.05.
  - Bluff score > 0.35: `margin -= 0.05 * bluff_catch_weight`.
  - River flush blocker and eq >= pot_odds - 0.02: -= 0.035.
  - One pair (cat <= 1): margin = min(margin, -0.02); if bet_frac >= 0.60: -= 0.04.
  - Paired board non-strong: += 0.10.
  - Huge bet (bet_frac >= 1.50) non-monster: += 0.25.
  - Implied odds discount on flop/turn, not facing raise, stack >= 3x to_call: nut FD 0.09, FD+OESD 0.14, FD 0.065, OESD 0.055, gutshot+overcard flop 0.035.
  - Strong override: strong hand and bet_frac <= 0.58, not nit raise with one pair: call. On river, override fails if facing raise and eq < pot_odds + 0.02, or eq < pot_odds - 0.04.
  - SPR <= 0.45 with eq >= 0.42 and (monster or eq >= pot_odds + 0.30): call.
  - River playing board and bet_frac >= 0.35: fold/check.
  - Paired board non-strong, bet_frac >= 0.50, eq < pot_odds + 0.15: fold/check.
  - Huge bet non-monster, eq < pot_odds + 0.20: fold/check.
  - One pair vs bet_frac >= 1.00, eq < pot_odds + 0.20: fold/check.
  - One pair vs bet_frac >= 0.60, eq < pot_odds + 0.12: fold/check.
  - Call if `eq >= pot_odds + margin - implied_disc`. Else fold/check.

## 9. Neural Network

`nn_policy.py`:
- Feature dimension = 38.
- Architecture: input 38 -> hidden 64 (tanh) -> hidden 64 (tanh) -> output 3 logits. Softmax gives action probabilities.
- Action classes: 0 = passive (fold/check), 1 = call, 2 = aggressive (bet/raise).
- Weights in `weights.npz`: `w0 (38x64)`, `b0 (64)`, `w1 (64x64)`, `b1 (64)`, `w2 (64x3)`, `b2 (3)`, `mean (38)`, `std (38)`.
- Illegal actions are masked. Choose argmax of masked probabilities.
- Loaded only if `nn_enabled` is true.
- The rule teacher is the baseline. NN can override only if `probs[behavior] - probs[teacher_cls] >= nn_threshold`. Current `nn_threshold = 0.0`.
- Overrides blocked:
  - Turn checked-to, teacher passive, one pair or worse: keep rule (pot control).
  - Facing bet, teacher fold, one pair or worse, bet_frac >= 0.60: keep rule.
  - River missed draw high card below queen-high, teacher fold: keep rule.
- Override sizing: facing bet 0.50 pot, checked-to 0.42 pot. Teacher sizing: facing 0.85 pot, checked-to 0.66 pot.
- Exploration `explore = 0.0` in production.

Feature vector layout:
0 bias=1
1-3 street one-hot (flop/turn/river)
4 HU
5 IP
6 min(2, n_opp/3)
7 min(1.5, pot/bb/20)
8 pot_odds
9 min(2, bet_frac)/2
10 facing_raise
11 facing
12 equity
13 equity - pot_odds
14 min(1, SPR/10)
15 monster
16 strong
17 top pair
18 strong draw
19 FD
20 OESD
21 two pair
22 overpair
23 wetness
24 is preflop aggressor
25 nit
26 maniac
27 station
28 TAG
29 random-like
30 vpip_r
31 pfr_r
32 min(3, af)/3
33 fold_to_cbet_r
34 min(1, river_bluff_r)
35 seat/5
36 can_check and not facing
37 hand_percentile/100

## 10. Tracker and Opponent Stats

`tracker.py` updates once per finished hand in `on_hand_end`. Stats are per anonymous player id (`p0`..`p5`) within a match/session. New process each session, nothing carries between matches.

Raw counters include: hands, vpip, pfr, limp, three_bet_opps, three_bet, fold_to_open_opps/fold_to_open, fold_to_3bet_opps/fold_to_3bet, cbet_opps/cbet, fold_to_cbet_opps/fold_to_cbet, post_bet_raise, post_call, post_fold, saw_flop, wtsd, wsd_opps/wsd_wins, river_bets, river_showdowns, river_weak_bets, fold_to_steal_opps/fold_to_steal, bluff_score.

Smoothed rates use empirical Bayes:
```
rate = (count + prior_mean * prior_weight) / (opportunities + prior_weight)
```
Examples:
- `vpip_r = (vpip + 0.28*10)/(hands+10)`
- `pfr_r = (pfr + 0.20*10)/(hands+10)`
- `three_bet_r = (three_bet + 0.07*10)/(three_bet_opps+10)`
- `fold_to_open_r = (fold_to_open + 0.62*8)/(opps+8)`
- `fold_to_steal_r = (fold_to_steal + 0.55*6)/(opps+6)`
- `fold_to_3bet_r = (fold_to_3bet + 0.52*6)/(opps+6)`
- `cbet_r = (cbet + 0.58*6)/(cbet_opps+6)`
- `fold_to_cbet_r = (fold_to_cbet + 0.44*6)/(opps+6)`
- `af = (post_bet_raise + 4)/(post_call + 3)`
- `wtsd_r = (wtsd + 0.30*8)/(saw_flop+8)`
- `fold_post_r = (post_fold + 0.38*10)/(post_call + post_fold + 0.25*post_bet_raise + 10)`
- `river_bluff_r = (river_weak_bets + 0.22*6)/(river_showdowns+6)`
- `bluff_score` comes from tracker logic. Check `tracker.py` for exact formula.

Player labels (mutually exclusive in v6+):
- `is_tag`: hands >= 10 and [(0.13 <= vpip_r < 0.32 and af > 1.55) or (vpip_r < 0.30 and pfr_r > 0.14 and af > 1.35)]
- `is_station`: not tag/maniac and [(hands >= 8 and vpip_r > 0.48 and af < 1.05 and fold_post_r < 0.28) or (fold_to_cbet_opps >= 5 and fold_to_cbet_r < 0.25 and af < 1.2) or (hands >= 10 and vpip_r > 0.62 and pfr_r < 0.14)]
- `is_nit`: not tag/maniac and [(hands >= 8 and vpip_r < 0.22 and af <= 1.6) or (fold_to_cbet_opps >= 5 and fold_to_cbet_r > 0.58 and af <= 1.6) or (hands >= 8 and vpip_r < 0.28 and fold_post_r > 0.48 and af <= 1.6 and pfr_r < 0.18)]
- `is_maniac`: not tag and [(hands >= 8 and af > 2.4 and vpip_r >= 0.30) or (hands >= 10 and pfr_r > 0.34 and vpip_r > 0.40) or (three_bet_opps >= 5 and three_bet_r > 0.18 and vpip_r >= 0.28) or (river_showdowns >= 4 and river_bluff_r > 0.42 and vpip_r >= 0.30)]
- `is_random_like`: hands >= 12 and vpip_r > 0.58 and 0.12 <= pfr_r <= 0.30 and af < 0.9

## 11. Current Params and Weights

`mybot/params.json`:
```json
{
  "preflop_suited_boost": 10.420282579311262,
  "preflop_conn_boost": 6.004387232376375,
  "preflop_gap2_boost": 3.32477987844536,
  "preflop_high_boost": 3.4043295095731843,
  "raise_decay_k": 0.47657312228815485,
  "three_bet_decay_k": 0.19458974484387542,
  "aggression": 1.0582722526334007,
  "risk_tolerance": 1.0766968213230523,
  "nn_enabled": true,
  "nn_threshold": 0.0,
  "explore": 0.0,
  "bluff_catch_weight": 1.25
}
```
`weights.npz` holds the promoted NN weights from the 10-generation run.

## 12. Training

Trainer: `train.py`.
Usage:
```
python train.py --generations 10 --deals 150 --population 6 --eliminate 1
```
How it works:
- Copies `mybot/` into variants, mutates one tunable param and adds Gaussian noise to NN weights (default std 0.01).
- Keeps a fixed `champion/` based on `mybot/` with default params.
- Scores on seeds [42, 7, 123], deals default 150.
- Keeps top variants, creates children by crossover/mutation.
- Saves best overall to `best_bot/`.
- Tunable ranges: suited boost 5-15, conn 2-10, gap2 1-6, high 1-8, raise decay 0.1-0.9, three-bet decay 0.05-0.5, aggression 0.7-1.4, risk 0.7-1.4, nn_threshold 0-0.25, explore 0-0.15.
- 10-gen run best relative score: **+138.90 mbb/hand vs champion**.
- Promoted to `mybot/` as v35 commit `55119dd`.

Be careful: localplay score parsing in trainer expects folder name prefix. Trainer reads lines matching `^(\S+)\s+([+-]?\d+\.\d+)`. Use existing working setup.

## 13. Results and Analysis

Night-4 matches used for comparison: 164, 174, 181, 196, 201, 215, 218, 233, 239, 246. 10 matches x 600 hands = 6,000 hands.

Results:
- v31: +216,660 chips, +361.1 mbb/hand.
- v33: +190,250 chips, +317.1 mbb/hand, 6 wins / 4 losses.
- v34: +402,774 chips, +671.3 mbb/hand, 9 wins / 1 loss.
- v35 current run: +408,665 chips, +681.1 mbb/hand, 8 wins / 2 losses.

v35 per-match chips:
- 164: +10,360 (172.7 mbb)
- 174: +207,582 (3,459.7)
- 181: +26,297 (438.3)
- 196: -8,929 (-148.8)
- 201: +55,675 (927.9)
- 215: +43,863 (731.1)
- 218: +31,495 (524.9)
- 233: +12,716 (211.9)
- 239: +385 (6.4)
- 246: +29,221 (487.0)

v33 to v34 changes that raised score from about +317 to +671:
- Late positions SB/CO/BTN open with percentile range for any hand, not only Annie Duke groups.
- Late positions call cheap limped pots with suited, connector, or playable hands.
- Facing one raise, speculative/suited/connector hands call with good price and deep stack in late positions and BB.
- Cheap pot-odds calls: to_call <= 2 BB and pot odds <= 0.32.
- `bluff_catch_weight` set to 1.25.

v35 promoted trained params/weights. It slightly improves total chips and mbb/hand over v34, but flips match 239 from small win to tiny win and keeps match 196 as a loss. Overall promotion is a small improvement.

Street analysis for v35 all 10 matches (last action street):
- Preflop: 4,955 hands, -46,659 chips, -94.2 mbb.
- Flop: 506 hands, +120,369 chips, +2,378.8 mbb.
- Turn: 208 hands, +138,177 chips, +6,643.1 mbb.
- River: 331 hands, +196,778 chips, +5,945.0 mbb.
- Total: +408,665.

By max street reached:
- Preflop: 1,336 hands, +60,736, 454.6 mbb.
- Flop: 1,585 hands, +105,453, 665.3 mbb.
- Turn: 1,197 hands, +108,784, 908.8 mbb.
- River: 1,882 hands, +133,692, 710.4 mbb.

Key insight: preflop last action is negative. River and turn last action make the most money but on few hands. Losing match 196 had river last action -8,397 chips (-2,624 mbb) and turn last action -2,350 (-1,022 mbb). Winning match 174 had huge river last action +81,502 (23,971 mbb).

Top teams reach about +2,800 mbb/hand. Recommended roadmap to close the gap:
1. Fix preflop leak: tighten late-position opens and reduce cheap calls that do not realize equity. Test raising `RFI_PCT` and lowering call percentages.
2. Exploit more on river: widen value bets vs stations, add polarized bluffs vs nits, use `river_bluff_r` to set `bluff_w` up to 0.48.
3. Improve turn aggression: more semi-bluffs and value raises on wet boards.
4. Use opponent stats more: `fold_to_steal`, `cbet_r`, `river_bluff_r` are tracked but not fully used in rules.
5. Raise simulation budget from 420 to 560 if time bank stays safe.
6. Run longer training (more generations, larger population) and promote best params/weights.
7. Check for bugs: tracker updates every hand; range narrowing does not over-tighten.

Other known notes:
- v35 total +671 vs top +2,800. Do not overfit to 6,000 hands. Results are noisy.
- v34 change was key. Keep v34 rules as baseline; measure every new change over the same 10 matches and more deals.
- `br`/street scripts output 0 if called with wrong argument order. Use `agg_streets.py <bot_dir> <root> "<ids>"`.

## 14. Pending Work

- Improve preflop ranges and sizing to remove the -94 mbb/hand preflop leak.
- Improve river value/bluff accuracy and turn aggression.
- Use tracked stats that are not fully used: `fold_to_steal_r`, `cbet_r`, `river_bluff_r`.
- Re-run longer training and test new params/weights.
- Re-test all 10 night-4 matches after every change.
- Keep only one `mybot/` folder. Clean up `best_bot/`, `variants/`, `champion/`, temp zips.
- Rebuild `mybot.zip` before any upload.
- Upload only when the user asks.

## 15. Working Procedure for You

1. Read `mybot/bot.py`, `mybot/params.json`, `mybot/nn_policy.py`, `mybot/tracker.py`, `mybot/ranges.py`, `mybot/eval_fast.py` before editing.
2. Check git status and git log. Commit baseline if needed.
3. Make one focused change at a time. Keep old version in git.
4. Run quick check: `python -m py_compile mybot/*.py` and `python localplay.py mybot --deals 2 --seed 1`.
5. Run the 10 night-4 matches with `eval_match.py` and compare total chips, mbb/hand, and wins/losses.
6. If change is good, commit with a clear message. Do not push unless asked.
7. If user asks to upload: rebuild zip with Python, upload with curl using `LEAGUE_TOKEN`, check `/api/me/submissions`, and report submission id/status/report.
8. Report only what you checked. State what failed and what you could not check.
