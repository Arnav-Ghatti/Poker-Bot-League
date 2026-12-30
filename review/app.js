/* Poker match review: upload a JSON of the hands of a match and step through the play. */
(function () {
  "use strict";

  const SUIT = { c: "♣", d: "♦", h: "♥", s: "♠" };
  const STREET_CARDS = { preflop: 0, flop: 3, turn: 4, river: 5 };
  const POSITIONS = ["SB", "BB", "UTG", "HJ", "CO", "BTN"];
  const CAT = ["High card", "One pair", "Two pair", "Three of a kind", "Straight", "Flush",
    "Full house", "Four of a kind", "Straight flush"];
  const CLS = ["Passive (fold/check)", "Call", "Aggressive (bet/raise)"];
  const BB = 100;

  let DATA = null;
  let hands = [];
  let visible = [];     // indexes into hands
  let vi = 0;           // index into visible
  let step = 0;         // moves done in the current hand (0..n_actions)
  let onlyChanged = false;
  let notes = [];
  let notesKey = "review_notes_v2_default";

  const $ = (id) => document.getElementById(id);

  /* ---------- small helpers ---------- */
  function loadNotes() {
    try { notes = JSON.parse(localStorage.getItem(notesKey) || "[]"); } catch (e) { notes = []; }
    if (!Array.isArray(notes)) notes = [];
  }
  function saveNotes() {
    try { localStorage.setItem(notesKey, JSON.stringify(notes)); } catch (e) { /* ignore */ }
  }
  function curHand() { return hands[visible[vi]]; }
  function signed(n) { return (n > 0 ? "+" : "") + Number(n).toLocaleString(); }
  function pct(x) { return x == null ? "—" : (x * 100).toFixed(1) + "%"; }
  function rankText(r) { return r === "T" ? "10" : r; }
  function cardHTML(card, opts) {
    const o = opts || {};
    if (!card || card.length < 2) {
      return '<span class="card back small"' + (o.title ? ` title="${o.title}"` : "") + '><span class="rank">?</span></span>';
    }
    const red = card[1] === "d" || card[1] === "h";
    const sampled = o.sampled ? " sampled" : "";
    const title = o.sampled ? ' title="Card not in the log (sampled from the deck)"' : "";
    return `<span class="card ${red ? "red" : "black"}${o.small ? " small" : ""}${sampled}"${title}>` +
      `<span class="rank">${rankText(card[0])}</span><span class="suit">${SUIT[card[1]]}</span></span>`;
  }
  function seatPos(seat) {
    const a = (90 + seat * 60) * Math.PI / 180;
    return { x: 50 + 40 * Math.cos(a), y: 50 + 37 * Math.sin(a) };
  }
  function actionLabel(a) {
    if (a.action === "raise") return a.amount != null ? `Raise to ${Number(a.amount).toLocaleString()}` : "Raise";
    if (a.action === "call") return a.amount != null ? `Call ${Number(a.amount).toLocaleString()}` : "Call";
    if (a.action === "fold") return "Fold";
    if (a.action === "check") return "Check";
    if (a.action === "allin") return "All-in";
    return a.action;
  }
  function ruleLabel(act) {
    if (!act) return "—";
    if (act.action === "raise") return act.amount != null ? `Raise to ${act.amount}` : "Raise";
    if (act.action === "call") return "Call";
    if (act.action === "fold") return "Fold";
    if (act.action === "check") return "Check";
    if (act.action === "allin") return "All-in";
    return act.action;
  }
  function playerOf(h, seat) { return h.players[seat] || { name: "Seat " + seat, position: POSITIONS[seat] || "" }; }
  function ourName(h) { return playerOf(h, h.our_seat).name; }

  /* ---------- load and normalize an uploaded file ---------- */
  function parseText(text) {
    const t = text.replace(/^\uFEFF/, "").trim();
    if (!t) throw new Error("The file is empty.");
    try { return JSON.parse(t); } catch (e) { /* try JSONL below */ }
    const lines = t.split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
    const out = [];
    lines.forEach((line, i) => {
      try { out.push(JSON.parse(line)); }
      catch (e) { throw new Error(`Line ${i + 1} is not valid JSON.`); }
    });
    return out;
  }

  function potTrace(history) {
    let pot = 50 + 100;
    const bets = [0, 0, 0, 0, 0, 0];
    bets[0] = 50; bets[1] = 100;
    let cur = "preflop";
    const out = [];
    history.forEach((h) => {
      if ((h.street || "preflop") !== cur) {
        cur = h.street || "preflop";
        for (let i = 0; i < 6; i++) bets[i] = 0;
      }
      const seat = Number(h.seat);
      const act = h.action;
      const amt = h.amount != null ? Number(h.amount) : 0;
      if (act === "call") { bets[seat] += amt; pot += amt; }
      else if (act === "raise") {
        const target = h.amount != null ? amt : bets[seat];
        pot += Math.max(0, target - bets[seat]);
        bets[seat] = target;
      }
      out.push(pot);
    });
    return out;
  }

  function padBoard(board) {
    const b = Array.isArray(board) ? board.slice(0, 5) : [];
    while (b.length < 5) b.push(null);
    return b;
  }

  function normReview(h, i) {
    const rawPlayers = Array.isArray(h.players) ? h.players : [];
    const seat = h.our_seat != null ? Number(h.our_seat) : 0;
    const players = rawPlayers.map((p, idx) => {
      const s = p.seat != null ? Number(p.seat) : idx;
      return {
        seat: s,
        name: p.name || ("Seat " + s),
        position: p.position || POSITIONS[s] || "",
        hole_cards: Array.isArray(p.hole_cards) ? p.hole_cards.slice(0, 2) : null,
        cards_source: p.cards_source || "log",
      };
    });
    for (let s = 0; s < 6 && players.length < 6; s++) {
      if (!players.some((p) => p.seat === s)) {
        players.push({ seat: s, name: "Seat " + s, position: POSITIONS[s], hole_cards: null, cards_source: "hidden" });
      }
    }
    players.sort((a, b) => a.seat - b.seat);
    const hist = Array.isArray(h.actions) ? h.actions : (Array.isArray(h.history) ? h.history : []);
    const pots = potTrace(hist);
    const actions = hist.map((a, idx) => {
      const rec = {
        step: a.step != null ? Number(a.step) : idx + 1,
        street: a.street || "preflop",
        seat: Number(a.seat),
        action: a.action,
        amount: a.amount != null ? Number(a.amount) : null,
        pot_after: a.pot_after != null ? Number(a.pot_after) : pots[idx],
        auto: !!a.auto,
      };
      if (a.decision != null) rec.decision = a.decision;
      return rec;
    });
    const payoffs = Array.isArray(h.payoffs) ? h.payoffs.map((x) => Number(x) || 0) : [0, 0, 0, 0, 0, 0];
    const ourPay = h.our_payoff_chips != null ? Number(h.our_payoff_chips) : (payoffs[seat] || 0);
    let loggedPay = null;
    if (h.logged_payoffs && h.logged_payoffs[seat] != null) loggedPay = Number(h.logged_payoffs[seat]);
    else if (h.logged_v5_payoff_chips != null) loggedPay = Number(h.logged_v5_payoff_chips);
    const handNo = h.hand != null ? Number(h.hand) : i;
    const session = h.session != null ? Number(h.session) : Math.floor(handNo / 100);
    return {
      hand: handNo,
      session: session,
      our_seat: seat,
      players: players,
      board_5: padBoard(h.board_5 || h.board),
      logged_board: h.logged_board || h.board || [],
      actions: actions,
      n_actions: actions.length,
      payoffs: payoffs,
      logged_payoffs: h.logged_payoffs || null,
      our_payoff_chips: ourPay,
      our_payoff_bb: +(ourPay / BB).toFixed(2),
      logged_payoff_chips: loggedPay,
      result: ourPay > 0 ? "won" : (ourPay < 0 ? "lost" : "even"),
      delta_vs_log_chips: loggedPay != null ? ourPay - loggedPay : 0,
      differs_from_log: !!h.differs_from_log || !!h.differs_from_v5,
      changed_our_action_numbers: h.changed_our_action_numbers || [],
      our_folded: actions.some((a) => a.seat === seat && a.action === "fold"),
    };
  }

  function normRaw(raw, i) {
    const seat = raw.seat != null ? Number(raw.seat) : (raw.our_seat != null ? Number(raw.our_seat) : 0);
    const ids = Array.isArray(raw.players) ? raw.players : [];
    const shown = raw.shown || {};
    const payoffs = [0, 0, 0, 0, 0, 0];
    if (Array.isArray(raw.payoffs)) raw.payoffs.forEach((v, k) => { if (k < 6) payoffs[k] = Number(v) || 0; });
    const players = [];
    for (let s = 0; s < 6; s++) {
      let hole = null;
      let src = "hidden";
      if (s === seat) {
        hole = raw.hole_cards || raw.our_hole_cards || null;
        src = "log";
      } else if (Array.isArray(shown[s]) || Array.isArray(shown[String(s)])) {
        hole = shown[s] || shown[String(s)];
        src = "log";
      }
      let nm = ids[s] != null ? String(ids[s]) : ("Seat " + s);
      if (s === seat) nm += " (us)";
      players.push({
        seat: s, name: nm, position: POSITIONS[s],
        hole_cards: Array.isArray(hole) ? hole.slice(0, 2) : null,
        cards_source: src,
      });
    }
    const history = Array.isArray(raw.history) ? raw.history : [];
    const pots = potTrace(history);
    const actions = history.map((h, idx) => ({
      step: idx + 1,
      street: h.street || "preflop",
      seat: Number(h.seat),
      action: h.action,
      amount: h.amount != null ? Number(h.amount) : null,
      pot_after: pots[idx],
      auto: !!h.auto,
    }));
    const board = Array.isArray(raw.board) ? raw.board : [];
    const ourPay = payoffs[seat] || 0;
    const handNo = raw.hand != null ? Number(raw.hand) : i;
    return {
      hand: handNo,
      session: Math.floor(handNo / 100),
      our_seat: seat,
      players: players,
      board_5: padBoard(board),
      logged_board: board,
      actions: actions,
      n_actions: actions.length,
      payoffs: payoffs,
      logged_payoffs: payoffs.slice(),
      our_payoff_chips: ourPay,
      our_payoff_bb: +(ourPay / BB).toFixed(2),
      logged_payoff_chips: ourPay,
      result: ourPay > 0 ? "won" : (ourPay < 0 ? "lost" : "even"),
      delta_vs_log_chips: 0,
      differs_from_log: false,
      changed_our_action_numbers: [],
      our_folded: actions.some((a) => a.seat === seat && a.action === "fold"),
    };
  }

  function isReviewHand(h) {
    if (!h || typeof h !== "object") return false;
    if (Array.isArray(h.actions)) return true;
    return Array.isArray(h.players) && h.players.length > 0 && typeof h.players[0] === "object";
  }

  function buildDataset(parsed, fileName) {
    let list = null;
    let meta = {};
    if (Array.isArray(parsed)) {
      list = parsed;
    } else if (parsed && Array.isArray(parsed.hands)) {
      meta = parsed;
      list = parsed.hands;
    } else if (parsed && Array.isArray(parsed.sessions)) {
      list = [];
      parsed.sessions.forEach((s) => (s.hand_list || []).forEach((h) => list.push(h)));
      meta = { match: parsed.match, source: parsed.source };
    } else if (parsed && Array.isArray(parsed.hand_list)) {
      list = parsed.hand_list;
      meta = { match: parsed.match, source: parsed.source };
    } else if (parsed && (Array.isArray(parsed.history) || Array.isArray(parsed.actions))) {
      list = [parsed];
    } else {
      throw new Error("No hands found in this file.");
    }
    const handsOut = list.filter((h) => h && typeof h === "object" && (h.type == null || h.type === "hand_end"))
      .map((h, i) => (isReviewHand(h) ? normReview(h, i) : normRaw(h, i)));
    if (!handsOut.length) throw new Error("No hands found in this file.");

    const total = handsOut.length;
    const chips = handsOut.reduce((s, h) => s + (Number(h.our_payoff_chips) || 0), 0);
    const mbb = meta.mbb_per_hand != null ? Number(meta.mbb_per_hand) : +(chips / total / BB * 1000).toFixed(1);
    const changed = handsOut.filter((h) => h.differs_from_log).length;
    return {
      label: fileName || "uploaded file",
      bot: meta.bot || null,
      match: meta.match != null ? meta.match : null,
      note: meta.note || "",
      total_hands: total,
      chips: chips,
      mbb_per_hand: mbb,
      changed: changed,
      hands: handsOut,
    };
  }

  /* ---------- what has happened up to the current step ---------- */
  function stateAt(h, s) {
    const st = {
      folded: new Set(),
      lastAct: {},       // seat -> action record
      street: "preflop",
      visibleCards: 0,
    };
    for (let i = 0; i < s && i < h.actions.length; i++) {
      const a = h.actions[i];
      if (a.action === "fold") st.folded.add(a.seat);
      st.lastAct[a.seat] = a;
      st.street = a.street;
      st.visibleCards = Math.max(st.visibleCards, STREET_CARDS[a.street] || 0);
    }
    return st;
  }

  /* ---------- rendering ---------- */
  function renderMeta() {
    $("changed-count").textContent = DATA.changed;
    let html = `<b>${DATA.total_hands}</b> hands · ${escapeHTML(DATA.label)} · ` +
      `score <b>${DATA.mbb_per_hand >= 0 ? "+" : ""}${DATA.mbb_per_hand} mbb/hand</b> ` +
      `(${signed(DATA.chips)} chips)`;
    if (DATA.changed) html += ` · our bot changed the play in <b>${DATA.changed}</b> hands`;
    $("meta").innerHTML = html;
  }

  function buildHandSelect() {
    const sel = $("hand-select");
    sel.innerHTML = "";
    visible.forEach((idx, i) => {
      const h = hands[idx];
      const opt = document.createElement("option");
      opt.value = String(i);
      opt.textContent = `Hand ${h.hand} · ${h.result} ${signed(h.our_payoff_chips)} chips · ` +
        `${h.n_actions} moves${h.differs_from_log ? " · changed" : ""}`;
      sel.appendChild(opt);
    });
    sel.value = String(vi);
  }

  function renderSeats(h, st) {
    const box = $("seats");
    box.innerHTML = "";
    const n = h.n_actions;
    const settled = step === n;
    const curAct = step >= 1 ? h.actions[step - 1] : null;
    h.players.forEach((p) => {
      const pos = seatPos(p.seat);
      const div = document.createElement("div");
      div.className = "seat";
      if (p.seat === h.our_seat) div.classList.add("us");
      if (p.seat === 5) div.classList.add("dealer");
      if (st.folded.has(p.seat)) div.classList.add("folded");
      if (curAct && curAct.seat === p.seat && !settled) div.classList.add("acting");
      if (settled && h.payoffs[p.seat] > 0) div.classList.add("winner");
      div.style.left = pos.x + "%";
      div.style.top = pos.y + "%";

      const cards = (Array.isArray(p.hole_cards) && p.hole_cards.length
        ? p.hole_cards
        : [null, null]).map((c) => cardHTML(c, {
          small: true,
          sampled: p.cards_source === "sampled",
          title: c ? "" : "Card not known (not in the log)",
        })).join("");
      const la = st.lastAct[p.seat];
      let bubbleCls = "bubble";
      let bubbleTxt = "";
      if (la) {
        bubbleTxt = actionLabel(la);
        if (la.action === "fold") bubbleCls += " fold";
        else if (la.action === "check") bubbleCls += " check";
        else if (la.action === "call") bubbleCls += " call";
        else bubbleCls += " aggr";
        bubbleCls += " has";
      }
      let deltaCls = "seat-delta";
      let deltaTxt = "";
      if (settled) {
        const pay = h.payoffs[p.seat];
        deltaTxt = signed(pay);
        deltaCls += pay > 0 ? " win" : (pay < 0 ? " lose" : " even");
      }
      div.innerHTML =
        `<div class="seat-head"><span class="pos">${p.position}</span><span class="pname">${escapeHTML(p.name)}</span></div>` +
        `<div class="hole">${cards}</div>` +
        `<div class="${bubbleCls}">${bubbleTxt}</div>` +
        `<div class="${deltaCls}">${deltaTxt}</div>`;
      box.appendChild(div);
    });
  }

  function renderTable(h, st) {
    const bc = st.visibleCards;
    let b = "";
    for (let i = 0; i < 5; i++) {
      if (i < bc && h.board_5[i]) b += cardHTML(h.board_5[i]);
      else b += '<span class="slot"></span>';
    }
    $("board").innerHTML = b;
    const pot = step === 0 ? 150 : h.actions[step - 1].pot_after;
    $("pot").textContent = "Pot " + Number(pot).toLocaleString();
    $("streetbadge").textContent = step === h.n_actions ? "hand end" : (step === 0 ? "preflop" : (h.actions[step - 1].street || "preflop"));

    const settle = $("settle");
    if (step === h.n_actions) {
      const winners = h.payoffs.map((p, i) => ({ p, i })).filter((x) => x.p > 0)
        .map((x) => `${escapeHTML(playerOf(h, x.i).name)} ${signed(x.p)}`).join(", ");
      const cls = h.our_payoff_chips > 0 ? "win" : (h.our_payoff_chips < 0 ? "lose" : "");
      let html = `Hand #${h.hand} · won by ${winners || "nobody"} · ${escapeHTML(ourName(h))}: ` +
        `<b class="${cls}">${signed(h.our_payoff_chips)} chips</b>`;
      if (h.logged_payoff_chips != null && h.logged_payoff_chips !== h.our_payoff_chips) {
        html += ` <span class="vs">(logged: ${signed(h.logged_payoff_chips)} chips)</span>`;
      }
      if (h.differs_from_log) html += ' <span class="badge changed">our bot changed the play</span>';
      settle.innerHTML = html;
      settle.classList.remove("hidden");
    } else {
      settle.classList.add("hidden");
    }
  }

  function renderControls(h) {
    const n = h.n_actions;
    let desc = "start of hand (blinds posted)";
    if (step === n) desc = "hand end";
    else if (step >= 1) {
      const a = h.actions[step - 1];
      const p = playerOf(h, a.seat);
      desc = `${p.name} (${p.position}) ${actionLabel(a).toLowerCase()} · ${a.street}`;
    }
    $("steplabel").innerHTML = `step <b>${step}</b> / ${n} · ${escapeHTML(desc)}`;
  }

  /* ---------- our bot's read panel ---------- */
  function findOurDecision(h, s) {
    for (let i = Math.min(s, h.actions.length) - 1; i >= 0; i--) {
      const a = h.actions[i];
      if (a.seat === h.our_seat && a.decision) return a;
    }
    return null;
  }

  function tag(label, on, cls) {
    return `<span class="tag ${on ? (cls || "on") : ""}">${label}</span>`;
  }

  function renderDecision(h) {
    const box = $("decision");
    const a = findOurDecision(h, step);
    if (!a) {
      const hasAny = h.actions.some((x) => x.seat === h.our_seat && x.decision);
      if (!hasAny) {
        box.innerHTML = `<p class="muted">This file has no bot read data (the numbers behind the moves). ` +
          `Load a review JSON with <code>decision</code> fields to see them.</p>`;
      } else {
        box.innerHTML = `<p class="muted">No bot move yet in this hand at step ${step}. Use <b>Forward ▶</b> to reach one of our moves.</p>`;
      }
      return;
    }
    const d = a.decision || {};
    const street = a.street;
    const actionTxt = actionLabel(a);
    const ourCards = (h.players[h.our_seat] && h.players[h.our_seat].hole_cards || []).join(" ");
    const nBoard = STREET_CARDS[street] || 0;
    let html = `<h3>Our move (step ${a.step}): ${actionTxt} <span class="muted">· ${street}</span></h3>`;
    html += `<div class="note-chips">Cards: ${ourCards || "—"}` +
      (nBoard ? " · board: " + h.board_5.slice(0, nBoard).join(" ") : " · preflop") +
      ` · pot ${Number(d.pot != null ? d.pot : 0).toLocaleString()} · to call ${d.to_call != null ? d.to_call : 0}</div>`;

    if (street === "preflop") {
      html += `<div class="section-title">Preflop (rule-based)</div>
        <div class="kv">
          <span class="k">Hand</span><span class="v">${d.hand_key || "—"}</span>
          <span class="k">Hand percentile (0 = best, 100 = worst)</span><span class="v">${d.hand_percentile != null ? d.hand_percentile : "—"}</span>
          <span class="k">Pot odds</span><span class="v">${pct(d.pot_odds)}</span>
        </div>
        <p class="muted" style="margin-top:8px">${d.rule_note || "Preflop is rule-based."}</p>`;
      box.innerHTML = html;
      return;
    }

    const hi = d.hand_info || {};
    const bi = d.board_info || {};
    const or = d.opponent_read || {};
    const ruleSay = ruleLabel(d.rule_action);
    const nnSay = d.nn_class != null ? CLS[d.nn_class] : "—";
    const changed = !!d.nn_changed_decision;

    html += `<div class="big-num">
      <div class="cell"><div class="n">${pct(d.equity)}</div><div class="l">Our equity (win chance)</div></div>
      <div class="cell"><div class="n">${pct(d.pot_odds)}</div><div class="l">Pot odds</div></div>
      <div class="cell"><div class="n">${Number(d.to_call || 0).toLocaleString()}</div><div class="l">To call</div></div>
    </div>`;
    html += `<div class="section-title">Rule vs neural net</div>
      <div class="rule-vs-nn">
        <div class="box"><div class="lbl">Rule says</div><div class="val">${ruleSay}</div></div>
        <div class="box ${changed ? "changed-box" : ""}"><div class="lbl">Neural net says</div><div class="val">${nnSay}</div></div>
      </div>
      <p class="muted" style="margin:6px 0 0">${changed
        ? "The neural net changed the action here."
        : "The neural net agreed with the rule here."}</p>`;

    html += `<div class="section-title">Hand read</div>
      <div class="kv">
        <span class="k">Made hand</span><span class="v">${hi.cat != null ? CAT[hi.cat] : "—"}</span>
        <span class="k">Equity method</span><span class="v">${d.equity_method === "river_bayesian_range_weighted_exact" ? "river Bayesian (exact)" : `Monte Carlo (${d.sims || "?"} sims)`}</span>
        <span class="k">Spot</span><span class="v">${d.heads_up ? "heads-up" : (d.opponents_in_hand || "?") + " opponents"} · ${d.in_position ? "in position" : "out of position"} · SPR ${d.spr != null ? d.spr : "—"}</span>
        <span class="k">Bet size</span><span class="v">${d.bet_frac_of_pot != null ? (d.bet_frac_of_pot * 100).toFixed(0) + "% pot" : "—"}</span>
      </div>
      <div class="tagrow">
        ${tag("top pair", hi.is_top_pair)}${tag("overpair", hi.is_overpair)}${tag("two pair", hi.is_two_pair)}
        ${tag("set", hi.is_set)}${tag("trips", hi.is_trips)}${tag("pocket pair", hi.pocket)}
        ${tag("flush draw", hi.fd)}${tag("nut flush draw", hi.nut_fd)}${tag("OESD", hi.oesd)}
        ${tag("gutshot", hi.gutshot)}${tag("strong draw", hi.strong_draw)}${tag("overcards", (hi.overcards || 0) > 0)}
        ${tag("flush blocker", hi.flush_blocker)}${tag("playing the board", hi.playing_board, "bad")}
      </div>`;

    html += `<div class="section-title">Board read</div>
      <div class="tagrow">
        ${tag("paired", bi.paired)}${tag("flush possible", bi.flush_possible)}
        ${tag("four-flush", bi.four_flush, "bad")}${tag("straight possible", bi.straight_possible)}
        ${tag("four-straight", bi.four_straight, "bad")}${tag("wet board", (bi.wet || 0) >= 0.45)}
        ${bi.wet != null ? `<span class="tag blue">wetness ${Number(bi.wet).toFixed(2)}</span>` : ""}
      </div>`;

    html += `<div class="section-title">Opponent read (last aggressor)</div>
      <div class="tagrow">
        ${tag("nit", or.is_nit)}${tag("calling station", or.is_station)}${tag("maniac", or.is_maniac)}
        ${tag("random-like", or.is_random_like)}
        <span class="tag blue">VPIP ${or.vpip_r != null ? Math.round(or.vpip_r * 100) + "%" : "—"}</span>
        <span class="tag blue">PFR ${or.pfr_r != null ? Math.round(or.pfr_r * 100) + "%" : "—"}</span>
        <span class="tag blue">${or.hands_seen != null ? or.hands_seen : "?"} hands seen</span>
      </div>`;
    box.innerHTML = html;
  }

  /* ---------- notes ---------- */
  function noteContext(h, s) {
    let desc = "start of hand";
    if (s === h.n_actions) desc = "hand end";
    else if (s >= 1) {
      const a = h.actions[s - 1];
      desc = `${playerOf(h, a.seat).name} ${actionLabel(a).toLowerCase()} (${a.street})`;
    }
    return `Hand #${h.hand} · step ${s}/${h.n_actions} · ${desc}`;
  }

  function notesFor(handNo, s) {
    return notes.filter((n) => n.hand === handNo && n.step === s);
  }

  function renderNotes(h) {
    $("notes-count").textContent = notes.length;
    $("note-context").textContent = "Note for: " + noteContext(h, step);
    const list = $("notes-list");
    if (!notes.length) {
      list.innerHTML = '<p class="muted">No notes yet. Move to a spot where you feel a change should happen, write it above and press Save note.</p>';
      return;
    }
    const sorted = notes.slice().sort((a, b) => (a.hand - b.hand) || (a.step - b.step));
    list.innerHTML = sorted.map((n) =>
      `<div class="note-card" data-id="${n.id}">
        <div class="ctx">${escapeHTML(n.label || `Hand #${n.hand} · step ${n.step}`)}</div>
        <div class="txt">${escapeHTML(n.text)}</div>
        <div class="row">
          <button data-act="go">Go to move</button>
          <button data-act="del">Delete</button>
        </div>
      </div>`).join("");
  }

  function escapeHTML(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  function saveNote() {
    const h = curHand();
    const ta = $("note-text");
    const text = ta.value.trim();
    if (!text) { ta.focus(); return; }
    notes.push({
      id: Date.now().toString(36) + Math.random().toString(36).slice(2, 7),
      hand: h.hand, step: step, text: text,
      label: noteContext(h, step),
      created: new Date().toISOString(),
    });
    saveNotes();
    ta.value = "";
    renderAll();
  }

  function exportNotes() {
    const base = (DATA && DATA.label ? DATA.label.replace(/\.[^.]+$/, "") : "review");
    const blob = new Blob([JSON.stringify({ source: DATA ? DATA.label : "review", notes: notes }, null, 2)],
      { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = base + "_notes.json";
    document.body.appendChild(a);
    a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 500);
  }

  /* ---------- move log ---------- */
  function renderMoveLog(h) {
    const box = $("movelog");
    const ourChanges = new Set(h.changed_our_action_numbers || []);
    let html = `<div class="mv-start ${step === 0 ? "current" : ""}" data-step="0">Start of hand · blinds 50 / 100</div>`;
    let ourNo = 0;
    h.actions.forEach((a) => {
      const p = playerOf(h, a.seat);
      const isUs = a.seat === h.our_seat;
      if (isUs) ourNo += 1;
      const cls = ["mv"];
      if (isUs) cls.push("us");
      if (a.step === step) cls.push("current");
      else if (a.step < step) cls.push("past");
      const actCls = a.action === "fold" ? "fold" : (a.action === "call" ? "call" : (a.action === "check" ? "check" : "aggr"));
      const flags = [];
      if (isUs && ourChanges.has(ourNo)) flags.push('<span class="badge changed">our bot changed the play</span>');
      if (isUs && a.decision && a.decision.nn_changed_decision) flags.push('<span class="badge changed">neural net overruled rule</span>');
      const nts = notesFor(h.hand, a.step);
      if (nts.length) flags.push(`<span class="badge note">note: ${escapeHTML(nts[0].text.slice(0, 42))}${nts[0].text.length > 42 ? "…" : ""}</span>`);
      html += `<div class="${cls.join(" ")}" data-step="${a.step}">
        <span class="n">${a.step}</span>
        <span class="who"><b>${escapeHTML(p.name)}</b> <span class="muted">${p.position} · ${a.street}</span> <span class="act">${escapeHTML(actionLabel(a))}</span></span>
        <span class="pot">pot ${Number(a.pot_after).toLocaleString()}</span>
        ${flags.length ? `<span class="flags">${flags.join("")}</span>` : ""}
      </div>`;
    });
    box.innerHTML = html;
  }

  /* ---------- full render ---------- */
  function renderAll() {
    const h = curHand();
    if (!h) return;
    if (step > h.n_actions) step = h.n_actions;
    if (step < 0) step = 0;
    const st = stateAt(h, step);
    $("hand-select").value = String(vi);
    renderSeats(h, st);
    renderTable(h, st);
    renderControls(h);
    renderDecision(h);
    renderNotes(h);
    renderMoveLog(h);
  }

  /* ---------- navigation ---------- */
  function goStep(s) {
    const h = curHand();
    if (s > h.n_actions) {
      if (vi < visible.length - 1) { vi += 1; step = 0; }
      else step = h.n_actions;
    } else if (s < 0) {
      if (vi > 0) { vi -= 1; step = curHand().n_actions; }
      else step = 0;
    } else step = s;
    renderAll();
  }
  function goHand(delta) {
    const nv = Math.min(visible.length - 1, Math.max(0, vi + delta));
    vi = nv;
    step = 0;
    renderAll();
  }
  function jumpToHand(handNo, wantedStep) {
    let idx = hands.findIndex((h) => h.hand === handNo);
    if (idx < 0) return;
    let pos = visible.indexOf(idx);
    if (pos < 0) {
      onlyChanged = false;
      $("only-changed").checked = false;
      rebuildVisible();
      pos = visible.indexOf(idx);
    }
    vi = pos;
    step = Math.max(0, Math.min(wantedStep || 0, hands[idx].n_actions));
    renderAll();
  }
  function rebuildVisible() {
    visible = [];
    hands.forEach((h, i) => { if (!onlyChanged || h.differs_from_log) visible.push(i); });
    if (!visible.length) visible = hands.map((_, i) => i);
    if (vi >= visible.length) vi = visible.length - 1;
    buildHandSelect();
  }

  /* ---------- events ---------- */
  function bind() {
    $("btn-fwd").addEventListener("click", () => goStep(step + 1));
    $("btn-back").addEventListener("click", () => goStep(step - 1));
    $("btn-first").addEventListener("click", () => { step = 0; renderAll(); });
    $("btn-last").addEventListener("click", () => { step = curHand().n_actions; renderAll(); });
    $("btn-prev-hand").addEventListener("click", () => goHand(-1));
    $("btn-next-hand").addEventListener("click", () => goHand(1));
    $("hand-select").addEventListener("change", (e) => { vi = parseInt(e.target.value, 10) || 0; step = 0; renderAll(); });
    $("only-changed").addEventListener("change", (e) => {
      onlyChanged = e.target.checked;
      const keepHand = curHand().hand;
      rebuildVisible();
      const idx = hands.findIndex((h) => h.hand === keepHand);
      const pos = visible.indexOf(idx);
      vi = pos >= 0 ? pos : 0;
      step = 0;
      renderAll();
    });

    document.querySelectorAll(".tab").forEach((t) => {
      t.addEventListener("click", () => {
        document.querySelectorAll(".tab").forEach((x) => x.classList.remove("active"));
        document.querySelectorAll(".tabpane").forEach((x) => x.classList.remove("active"));
        t.classList.add("active");
        $("tab-" + t.dataset.tab).classList.add("active");
      });
    });

    $("note-save").addEventListener("click", saveNote);
    $("notes-export").addEventListener("click", exportNotes);
    $("note-text").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); saveNote(); }
    });

    $("notes-list").addEventListener("click", (e) => {
      const btn = e.target.closest("button");
      if (!btn) return;
      const card = e.target.closest(".note-card");
      const id = card && card.dataset.id;
      const note = notes.find((n) => n.id === id);
      if (!note) return;
      if (btn.dataset.act === "go") jumpToHand(note.hand, note.step);
      else if (btn.dataset.act === "del") {
        notes = notes.filter((n) => n.id !== id);
        saveNotes();
        renderAll();
      }
    });

    $("movelog").addEventListener("click", (e) => {
      const row = e.target.closest("[data-step]");
      if (!row) return;
      step = parseInt(row.dataset.step, 10) || 0;
      renderAll();
    });

    document.addEventListener("keydown", (e) => {
      const t = e.target;
      if (t && (t.tagName === "TEXTAREA" || t.tagName === "INPUT" || t.tagName === "SELECT")) return;
      if (!DATA) return;
      if (e.key === "ArrowRight") { e.preventDefault(); goStep(step + 1); }
      else if (e.key === "ArrowLeft") { e.preventDefault(); goStep(step - 1); }
      else if (e.key === "Home") { e.preventDefault(); step = 0; renderAll(); }
      else if (e.key === "End") { e.preventDefault(); step = curHand().n_actions; renderAll(); }
      else if (e.key === "p" || e.key === "P") { goHand(-1); }
      else if (e.key === "n" || e.key === "N") { goHand(1); }
    });
  }

  function loadFile(file) {
    const dzError = $("dz-error");
    dzError.textContent = "";
    const reader = new FileReader();
    reader.onerror = () => { dzError.textContent = "Could not read the file."; };
    reader.onload = () => {
      try {
        const parsed = parseText(String(reader.result));
        const ds = buildDataset(parsed, file.name);
        DATA = ds;
        hands = DATA.hands;
        onlyChanged = false;
        $("only-changed").checked = false;
        vi = 0;
        step = 0;
        notesKey = "review_notes_v2_" + file.name + "_" + DATA.total_hands;
        loadNotes();
        rebuildVisible();
        const firstChanged = hands.findIndex((h) => h.differs_from_log);
        if (firstChanged >= 0) vi = visible.indexOf(firstChanged);
        $("dropzone").classList.add("hidden");
        $("review").classList.remove("hidden");
        renderMeta();
        renderAll();
      } catch (err) {
        dzError.textContent = "Could not load " + file.name + ": " + err.message;
      }
    };
    reader.readAsText(file);
  }

  /* ---------- start ---------- */
  function init() {
    bind();
    const input = $("file-input");
    input.addEventListener("change", () => {
      if (input.files && input.files[0]) loadFile(input.files[0]);
      input.value = "";
    });
    const dz = $("dropzone");
    dz.addEventListener("click", () => input.click());
    ["dragenter", "dragover"].forEach((ev) => {
      dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("over"); });
    });
    ["dragleave", "drop"].forEach((ev) => {
      dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("over"); });
    });
    dz.addEventListener("drop", (e) => {
      const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) loadFile(f);
    });
  }

  init();
})();
