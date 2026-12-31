/* Poker match review: upload a match hands file, the server replays it with the
   latest bot (v10) in our seat, then step through the play. */
(function () {
  "use strict";

  const SUIT = { c: "♣", d: "♦", h: "♥", s: "♠" };
  const STREET_CARDS = { preflop: 0, flop: 3, turn: 4, river: 5 };
  const POSITIONS = ["SB", "BB", "UTG", "HJ", "CO", "BTN"];
  const BB = 100;

  let DATA = null;
  let hands = [];
  let handsNew = [];
  let handsLog = [];
  let visible = [];     // indexes into hands
  let vi = 0;           // index into visible
  let step = 0;         // moves done in the current hand (0..n_actions)
  let onlyChanged = false;
  let viewMode = "new";  // "new" = current bot replay, "log" = uploaded bot log
  let revealCards = true;

  const $ = (id) => document.getElementById(id);

  /* ---------- small helpers ---------- */
  function curHand() { return hands[visible[vi]]; }
  function signed(n) { return (n > 0 ? "+" : "") + Number(n).toLocaleString(); }
  function pct(x) { return x == null ? "—" : (x * 100).toFixed(1) + "%"; }
  function rankText(r) { return r === "T" ? "10" : r; }
  function escapeHTML(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }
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
  function playerOf(h, seat) { return h.players[seat] || { name: "Seat " + seat, position: POSITIONS[seat] || "" }; }
  function ourName(h) { return playerOf(h, h.our_seat).name; }

  /* ---------- normalize a hand (review format from the server) ---------- */
  function potTrace(history) {
    let pot = 150;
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

  function normPlayers(rawPlayers) {
    const players = rawPlayers.map((p, idx) => {
      const s = p.seat != null ? Number(p.seat) : idx;
      return {
        seat: s,
        name: p.name || ("Seat " + s),
        position: p.position || POSITIONS[s] || "",
        hole_cards: Array.isArray(p.hole_cards) ? p.hole_cards.slice(0, 2) : null,
        cards_source: p.cards_source || (p.hole_cards ? "log" : "hidden"),
        sim_cards: Array.isArray(p.sim_cards) ? p.sim_cards.slice(0, 2) : null,
      };
    });
    for (let s = 0; s < 6 && players.length < 6; s++) {
      if (!players.some((p) => p.seat === s)) {
        players.push({ seat: s, name: "Seat " + s, position: POSITIONS[s], hole_cards: null, cards_source: "hidden", sim_cards: null });
      }
    }
    players.sort((a, b) => a.seat - b.seat);
    return players;
  }

  function normActions(hist, withDecisions) {
    const pots = potTrace(hist);
    return hist.map((a, idx) => {
      const rec = {
        step: a.step != null ? Number(a.step) : idx + 1,
        street: a.street || "preflop",
        seat: Number(a.seat),
        action: a.action,
        amount: a.amount != null ? Number(a.amount) : null,
        pot_after: a.pot_after != null ? Number(a.pot_after) : pots[idx],
        auto: !!a.auto,
      };
      if (withDecisions && a.decision != null) rec.decision = a.decision;
      return rec;
    });
  }

  function normReview(h, i, mode) {
    const rawPlayers = Array.isArray(h.players) ? h.players : [];
    const seat = h.our_seat != null ? Number(h.our_seat) : 0;
    const players = normPlayers(rawPlayers);
    const log = h.logged || null;
    const useLog = mode === "log" && !!log;
    const hist = useLog
      ? (Array.isArray(log.actions) ? log.actions : [])
      : (Array.isArray(h.actions) ? h.actions : (Array.isArray(h.history) ? h.history : []));
    const actions = normActions(hist, !useLog);
    const loggedBoard = useLog
      ? (Array.isArray(log.board) ? log.board : [])
      : (Array.isArray(h.logged_board) ? h.logged_board : (Array.isArray(h.board) ? h.board : []));
    const activeBoard = useLog ? loggedBoard : (h.board_5 || h.board || []);
    const payoffs = useLog && Array.isArray(log.payoffs)
      ? log.payoffs.map((x) => Number(x) || 0)
      : (Array.isArray(h.payoffs) ? h.payoffs.map((x) => Number(x) || 0) : [0, 0, 0, 0, 0, 0]);
    let ourPay;
    if (useLog && log.our_payoff_chips != null) ourPay = Number(log.our_payoff_chips);
    else if (!useLog && h.our_payoff_chips != null) ourPay = Number(h.our_payoff_chips);
    else ourPay = Number(payoffs[seat] || 0);
    let loggedPay = null;
    if (log && log.our_payoff_chips != null) loggedPay = Number(log.our_payoff_chips);
    else if (h.logged_payoffs && h.logged_payoffs[seat] != null) loggedPay = Number(h.logged_payoffs[seat]);
    else if (h.logged_v5_payoff_chips != null) loggedPay = Number(h.logged_v5_payoff_chips);
    else if (h.logged_payoff_chips != null) loggedPay = Number(h.logged_payoff_chips);
    const handNo = h.hand != null ? Number(h.hand) : i;
    const session = h.session != null ? Number(h.session) : Math.floor(handNo / 100);
    return {
      hand: handNo,
      session: session,
      our_seat: seat,
      players: players,
      board_5: padBoard(activeBoard),
      logged_board: loggedBoard,
      actions: actions,
      n_actions: actions.length,
      payoffs: payoffs,
      logged_payoffs: h.logged_payoffs || null,
      our_payoff_chips: ourPay,
      our_payoff_bb: +(ourPay / BB).toFixed(2),
      logged_payoff_chips: loggedPay,
      result: ourPay > 0 ? "won" : (ourPay < 0 ? "lost" : "even"),
      differs_from_log: !!h.differs_from_log || !!h.differs_from_v5,
      changed_our_action_numbers: h.changed_our_action_numbers || [],
      our_folded: actions.some((a) => a.seat === seat && a.action === "fold"),
    };
  }

  function buildDataset(parsed, fileName) {
    const list = Array.isArray(parsed) ? parsed
      : (parsed && Array.isArray(parsed.hands) ? parsed.hands : null);
    if (!list || !list.length) throw new Error("No hands found in this file.");
    const handsOut = list.map((h, i) => normReview(h, i, "new"));
    const loggedOut = list.map((h, i) => normReview(h, i, "log"));
    const total = handsOut.length;
    const chips = handsOut.reduce((s, h) => s + (Number(h.our_payoff_chips) || 0), 0);
    const loggedChips = loggedOut.reduce((s, h) => s + (Number(h.our_payoff_chips) || 0), 0);
    const mbb = parsed && parsed.mbb_per_hand != null
      ? Number(parsed.mbb_per_hand) : +(chips / total / BB * 1000).toFixed(1);
    const loggedMbb = +(loggedChips / total / BB * 1000).toFixed(1);
    const changed = handsOut.filter((h) => h.differs_from_log).length;
    return {
      label: (parsed && parsed.label) || fileName || "uploaded file",
      bot: (parsed && parsed.bot) || null,
      total_hands: total,
      chips: chips,
      mbb_per_hand: mbb,
      logged_chips: loggedChips,
      logged_mbb_per_hand: loggedMbb,
      changed: changed,
      hands: handsOut,
      loggedHands: loggedOut,
    };
  }

  /* ---------- what has happened up to the current step ---------- */
  function stateAt(h, s) {
    const st = {
      folded: new Set(),
      lastAct: {},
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
    let html = `<b>${DATA.total_hands}</b> hands · ${escapeHTML(DATA.label)}`;
    html += ` · <b>New bot</b>: ${DATA.mbb_per_hand >= 0 ? "+" : ""}${DATA.mbb_per_hand} mbb/hand (${signed(DATA.chips)})`;
    html += ` · <b>Uploaded bot</b>: ${DATA.logged_mbb_per_hand >= 0 ? "+" : ""}${DATA.logged_mbb_per_hand} mbb/hand (${signed(DATA.logged_chips)})`;
    if (DATA.changed) html += ` · new bot changed <b>${DATA.changed}</b> hands`;
    html += ` · viewing <b>${viewMode === "log" ? "uploaded bot log" : "new bot replay"}</b>`;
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

      const knownCards = Array.isArray(p.hole_cards) && p.hole_cards.length;
      let shownCards = knownCards ? p.hole_cards : [null, null];
      let sampledCards = p.cards_source === "sampled";
      if (!knownCards && revealCards && Array.isArray(p.sim_cards) && p.sim_cards.length) {
        shownCards = p.sim_cards;
        sampledCards = true;
      }
      const cards = shownCards.map((c) => cardHTML(c, {
        small: true,
        sampled: sampledCards,
        title: c
          ? (sampledCards ? "Simulated card (not in the log)" : "")
          : "Card not known (not in the log)",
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
      if (i < bc && h.board_5[i]) b += cardHTML(h.board_5[i], { sampled: i >= (h.logged_board || []).length });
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
      const shown = h.players
        .filter((p) => Array.isArray(p.hole_cards) && p.hole_cards.length === 2)
        .map((p) => `${escapeHTML(p.name)}: ${p.hole_cards.join(" ")}`)
        .join("  ·  ");
      const cls = h.our_payoff_chips > 0 ? "win" : (h.our_payoff_chips < 0 ? "lose" : "");
      let html = `Hand #${h.hand} · won by ${winners || "nobody"} · ${escapeHTML(ourName(h))}: ` +
        `<b class="${cls}">${signed(h.our_payoff_chips)} chips</b>`;
      if (shown) html += `<div class="shown-cards">Shown: ${shown}</div>`;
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

  /* ---------- decision JSON panel ---------- */
  function findOurDecision(h, s) {
    for (let i = Math.min(s, h.actions.length) - 1; i >= 0; i--) {
      const a = h.actions[i];
      if (a.seat === h.our_seat && a.decision) return a;
    }
    return null;
  }

  function renderDecision(h) {
    const box = $("decision");
    if (viewMode === "log") {
      box.innerHTML = `<p class="muted">Viewing the uploaded bot's logged play. Switch to <b>New bot replay</b> to see the current bot's decisions.</p>`;
      return;
    }
    const a = findOurDecision(h, step);
    if (!a) {
      const hasAny = h.actions.some((x) => x.seat === h.our_seat && x.decision);
      if (!hasAny) {
        box.innerHTML = `<p class="muted">No decision data in this file. Upload a match log and let the server replay it with the bot.</p>`;
      } else {
        box.innerHTML = `<p class="muted">Our bot has not acted yet in this hand. Use <b>Forward ▶</b> to reach one of our moves.</p>`;
      }
      return;
    }
    const d = a.decision || {};
    let html = `<h3>Our move (step ${a.step}): ${escapeHTML(actionLabel(a))} <span class="muted">· ${a.street}</span></h3>`;
    if (d.reason) html += `<p class="reason">${escapeHTML(d.reason)}</p>`;

    const kv = [];
    if (d.spot && typeof d.spot === "string") kv.push(["Spot", d.spot]);
    if (d.hand_key) kv.push(["Hand", d.hand_key]);
    if (d.hand_percentile != null) kv.push(["Hand percentile", d.hand_percentile]);
    if (d.equity != null) kv.push(["Equity (win chance)", pct(d.equity)]);
    if (d.equity_method) kv.push(["Equity method", d.equity_method]);
    if (d.pot_odds != null) kv.push(["Pot odds", pct(d.pot_odds)]);
    if (d.call_math) kv.push(["Call line (equity needed)", pct(d.call_math.call_threshold)]);
    if (d.call_threshold_percentile != null) kv.push(["Call line (hand percentile)", d.call_threshold_percentile]);
    if (d.open_threshold_percentile != null) kv.push(["Open range (percentile)", d.open_threshold_percentile]);
    if (d.iso_threshold_percentile != null) kv.push(["Isolate range (percentile)", d.iso_threshold_percentile]);
    kv.push(["Pot", Number(d.pot || 0).toLocaleString()]);
    kv.push(["To call", Number(d.to_call || 0).toLocaleString()]);
    if (kv.length) {
      html += `<div class="section-title">Key numbers</div><div class="kv">` +
        kv.map(([k, v]) => `<span class="k">${escapeHTML(k)}</span><span class="v">${escapeHTML(v)}</span>`).join("") +
        `</div>`;
    }
    if (d.rule_says || d.neural_net) {
      const rule = d.rule_says ? d.rule_says.label : "—";
      const net = d.neural_net ? d.neural_net.chosen_label : "—";
      const changed = d.neural_net && d.neural_net.changed_decision;
      html += `<div class="section-title">Rule vs neural net</div>
        <div class="rule-vs-nn">
          <div class="box"><div class="lbl">Rule says</div><div class="val">${escapeHTML(rule)}</div></div>
          <div class="box ${changed ? "changed-box" : ""}"><div class="lbl">Neural net says</div><div class="val">${escapeHTML(net)}</div></div>
        </div>`;
    }
    html += `<div class="section-title">Decision JSON (our move)</div>` +
      `<pre class="jsonbox">${escapeHTML(JSON.stringify(d, null, 2))}</pre>`;
    box.innerHTML = html;
  }

  /* ---------- move log ---------- */
  function renderMoveLog(h) {
    const box = $("movelog");
    const ourChanges = viewMode === "new" ? new Set(h.changed_our_action_numbers || []) : new Set();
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
      const flags = [];
      if (isUs && ourChanges.has(ourNo)) flags.push('<span class="badge changed">our bot changed the play</span>');
      if (isUs && a.decision && a.decision.neural_net && a.decision.neural_net.changed_decision) flags.push('<span class="badge changed">neural net overruled rule</span>');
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
      const keepHand = curHand() ? curHand().hand : null;
      rebuildVisible();
      const idx = hands.findIndex((h) => h.hand === keepHand);
      const pos = visible.indexOf(idx);
      vi = pos >= 0 ? pos : 0;
      step = 0;
      if (DATA) renderAll();
    });
    $("view-mode").addEventListener("change", (e) => {
      if (!DATA) return;
      viewMode = e.target.value === "log" ? "log" : "new";
      const keepHand = curHand() ? curHand().hand : null;
      const keepStep = step;
      hands = viewMode === "log" ? handsLog : handsNew;
      rebuildVisible();
      const idx = hands.findIndex((h) => h.hand === keepHand);
      const pos = visible.indexOf(idx);
      vi = pos >= 0 ? pos : 0;
      step = keepStep;
      renderMeta();
      renderAll();
    });
    $("reveal-cards").checked = true;
    $("reveal-cards").addEventListener("change", (e) => {
      revealCards = e.target.checked;
      if (DATA) renderAll();
    });

    document.querySelectorAll(".tab").forEach((t) => {
      t.addEventListener("click", () => {
        document.querySelectorAll(".tab").forEach((x) => x.classList.remove("active"));
        document.querySelectorAll(".tabpane").forEach((x) => x.classList.remove("active"));
        t.classList.add("active");
        $("tab-" + t.dataset.tab).classList.add("active");
      });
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

  async function loadFile(file) {
    const err = $("dz-error");
    const status = $("dz-status");
    err.textContent = "";
    status.textContent = `Running the bot on ${file.name}…`;
    $("review").classList.add("hidden");
    $("dropzone").classList.remove("hidden");
    try {
      const text = await file.text();
      const res = await fetch("/api/replay", {
        method: "POST",
        headers: {
          "Content-Type": "text/plain; charset=utf-8",
          "X-File-Name": encodeURIComponent(file.name),
        },
        body: text,
      });
      let payload;
      try { payload = await res.json(); }
      catch (e) { throw new Error("Server reply was not JSON. Is review/server.py running?"); }
      if (!res.ok || payload.error) throw new Error(payload.error || ("HTTP " + res.status));
      DATA = buildDataset(payload, file.name);
      handsNew = DATA.hands;
      handsLog = DATA.loggedHands;
      hands = handsNew;
      viewMode = "new";
      $("view-mode").value = "new";
      onlyChanged = false;
      $("only-changed").checked = false;
      revealCards = true;
      $("reveal-cards").checked = true;
      vi = 0;
      step = 0;
      rebuildVisible();
      const firstChanged = hands.findIndex((h) => h.differs_from_log);
      if (firstChanged >= 0) vi = visible.indexOf(firstChanged);
      status.textContent = "";
      $("dropzone").classList.add("hidden");
      $("review").classList.remove("hidden");
      renderMeta();
      renderAll();
    } catch (e) {
      status.textContent = "";
      err.textContent = "Could not load " + file.name + ": " + e.message;
    }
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
