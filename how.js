/* How it works: the harness loop, one turn of one episode as one plain chat (schematic; chat rows verbatim from
   the uncut drawer run). Time drives everything: t in [0, T) sets what is visible, so the scrubber can seek anywhere. */
(() => {
  const fig = document.getElementById('howFig');
  if (!fig) return;
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const $ = s => fig.querySelector(s), $$ = s => [...fig.querySelectorAll(s)];
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const cl = v => Math.max(0, Math.min(1, v));
  const ease = v => { v = cl(v); return v * v * (3 - 2 * v); };
  const within = (x, a, b) => x >= a && x < b;

  // phases: key, label, start, end, the point, its chips (kmin: minimal; kllm: LLM-native)
  const PH = [
    ['open', 'Open', 0, 3.0, 'Open with the contract.', [['kllm', 'contract = system prompt'], ['kmin', 'raw camera views'], ['kmin', 'no task rules']]],
    ['call', 'Call', 3.0, 6.6, 'Think, then call a tool.', [['kllm', 'standard tool calls'], ['kllm', 'cm · degrees · 0–1000'], ['kllm', 'SGLang · vLLM']]],
    ['check', 'Check', 6.6, 9.2, 'Read leniently, check strictly.', [['kllm', '“1, 2, 3” parses'], ['kllm', 'BAD_ARGS gives the fix'], ['kmin', 'bad calls never move']]],
    ['run', 'Run', 9.2, 12.0, 'Observe freely. Act once.', [['kmin', 'observing is free'], ['kmin', '≤ 1 action a turn'], ['kmin', 'the robot’s own controller']]],
    ['reply', 'Reply', 12.0, 15.0, 'Facts back, status first.', [['kmin', 'DONE · BLOCKED · SLIPPED …'], ['kmin', '± error'], ['kmin', 'never “task done”']]],
    ['append', 'Append', 15.0, 18.4, 'Append. Never edit.', [['kllm', 'append-only'], ['kllm', 'prefix cache reused'], ['kllm', 'RL sees the same tokens']]],
    ['end', 'End', 18.4, 22.0, 'The model ends it.', [['kmin', 'finish, alone'], ['kmin', 'simulator truth locked'], ['kmin', 'judged afterwards']]],
  ];
  const P = Object.fromEntries(PH.map(p => [p[0], p[2]]));
  const HOLD = 1.8, T = PH.at(-1)[3] + HOLD;

  const sub = $('.lp-sub'), add = $('.lp-add'), tip = $('.rp-tip'), track = $('.rp-track'), btn = $('#hwPlay');
  track.innerHTML = PH.map(([, lab, a, b], k) => `<span class="rp-seg" style="flex:${(b - a).toFixed(2)}"><b><i>${k + 1}</i><em>${lab}</em></b></span>`).join('') + `<span class="rp-seg rest" style="flex:${HOLD}"></span><i class="rp-hd"></i>`;
  const head = track.querySelector('.rp-hd'), segs = [...track.querySelectorAll('.rp-seg')];
  track.setAttribute('aria-valuemax', T.toFixed(1));

  const rows = $$('.lp-m');               // 0 system, 1 opening, 2 turn 1, 3 turn 2, 4-6 turn 3, 7 gap, 8-9 turn 84
  const ON = [0.3, 0.8, 1.5, 2.2, P.call + 0.1, P.reply + 1.3, P.reply + 2.1, P.append + 2.0, P.end + 0.3, P.end + 1.1];
  const chat = $('.lp-chat'), srv = $('.lp-srv'), bot = $('.lp-bot'), judge = $('#lpJudge'), note = $('#lpChatNote');
  const call = $('#lpCall'), rc = $('#lpRc'), th3 = rows[4].querySelector('.lp-th i');
  const CALL = call.textContent, RC = rc.innerHTML, RCT = rc.textContent;
  const S = [$('#lpS1'), $('#lpS2'), $('#lpS3')], done = $('#lpCodes i.ok'), ik = $('#lpIK'), lock = $('#lpLock');
  const A = [$('#lpA1'), $('#lpA2'), $('#lpA3'), $('#lpA4')].map(el => ({ el, dot: el.querySelector('i') }));
  const NOTE = note.textContent;
  let t = 0, last = -1, playing = !reduce, inView = false, held = false, raf = 0, t0 = 0, typedC = -1, typedR = -1;

  const phaseAt = x => { for (let k = PH.length - 1; k >= 0; k--) if (x >= PH[k][2]) return k; return 0; };
  // a dot along one arrow: right / down arrows run 0 -> 100%, left / up ones 100% -> 0
  const run = (a, x, s, d, back) => {
    const p = (x - s) / d, on = p > 0 && p < 1, v = a.el.classList.contains('lp-va');
    a.el.classList.toggle('go', on);
    a.dot.style.opacity = on ? '1' : '0';
    if (on) a.dot.style[v ? 'top' : 'left'] = ((back ? 1 - ease(p) : ease(p)) * 100).toFixed(1) + '%';
  };

  const draw = (x, force) => {
    const k = phaseAt(x);
    if (k !== last || force) {
      last = k;
      sub.innerHTML = `<span class="rp-pn">${k + 1}</span><span>${PH[k][4]}</span>`;
      add.innerHTML = PH[k][5].map(([c, s]) => `<i class="${c}">${s}</i>`).join('');
      segs.forEach((el, j) => { el.classList.toggle('on', j === k); el.classList.toggle('done', j < k); });
    }
    // the chat fills up
    rows.forEach((r, i) => r.classList.toggle('on', x >= ON[i]));
    const nowRow = within(x, P.call, P.run) ? 4 : within(x, P.reply + 1.3, P.append) ? (x >= P.reply + 2.1 ? 6 : 5)
      : within(x, P.end + 0.3, P.end + 1.1) ? 8 : within(x, P.end + 1.1, P.end + 2.0) ? 9 : -1;
    rows.forEach((r, i) => r.classList.toggle('cur', i === nowRow));
    th3.style.setProperty('--p', String(Math.max(0.06, ease((x - P.call - 0.3) / 1.4))));
    const nc = x < P.call ? 0 : Math.floor(CALL.length * cl((x - P.call - 1.9) / 1.3));
    if (nc !== typedC) { typedC = nc; call.innerHTML = esc(CALL.slice(0, nc)) + `<span class="inv">${esc(CALL.slice(nc))}</span>`; }
    const nr = Math.floor(RCT.length * cl((x - P.reply - 1.3) / 0.8));
    if (nr !== typedR) { typedR = nr; const m = Math.max(4, nr); rc.innerHTML = nr >= RCT.length ? RC : `<span class="st">DONE</span>${esc(RCT.slice(4, m))}<span class="inv">${esc(RCT.slice(m))}</span>`; }
    // the server checks, the robot moves, the receipt comes back
    chat.classList.toggle('on', x < P.check || x >= P.reply + 1.2);
    srv.classList.toggle('on', within(x, P.check, P.run + 0.9) || within(x, P.reply + 0.4, P.reply + 1.3));
    bot.classList.toggle('on', within(x, P.run + 0.9, P.reply + 0.6));
    const okUntil = P.append;
    S[0].classList.toggle('on', within(x, P.check + 0.2, P.check + 1.3)); S[0].classList.toggle('ok', within(x, P.check + 1.3, okUntil));
    S[1].classList.toggle('on', within(x, P.check + 1.3, P.run)); S[1].classList.toggle('ok', within(x, P.run, okUntil));
    S[2].classList.toggle('on', within(x, P.run, P.run + 0.9)); S[2].classList.toggle('ok', within(x, P.run + 0.9, okUntil));
    done.classList.toggle('on', within(x, P.reply + 0.4, okUntil));
    ik.classList.toggle('hot', within(x, P.run + 0.9, P.reply));
    lock.classList.toggle('hot', within(x, P.run + 0.9, P.reply) || within(x, P.end, P.end + 2.0));
    run(A[0], x, P.check, 0.9, false);
    run(A[1], x, P.run + 0.9, 0.8, false);
    run(A[2], x, P.reply, 0.5, true);
    run(A[3], x, P.reply + 0.6, 0.7, true);
    // append: everything up to the last reply is sent again (prefix cache); the receipt and images are new
    const ap = within(x, P.append + 0.3, P.end);
    rows.forEach((r, i) => { r.classList.toggle('pre', ap && i <= 4); r.classList.toggle('new', ap && (i === 5 || i === 6)); });
    const nt = ap ? 'turn 4 resends all of this (cached) + 2 new' : NOTE;
    if (note.textContent !== nt) { note.textContent = nt; note.classList.toggle('hot', ap); }
    judge.classList.toggle('on', x >= P.end + 2.0);
    judge.classList.toggle('hot', x >= P.end + 2.0);
    head.style.left = (x / T * 100) + '%';
    track.setAttribute('aria-valuenow', x.toFixed(1));
  };

  // ---------- clock ----------
  const tick = now => {
    if (!t0) t0 = now - t * 1000;
    t = (now - t0) / 1000;
    if (t >= T) { t = 0; t0 = now; }
    draw(t);
    raf = playing && inView && !held ? requestAnimationFrame(tick) : 0;
  };
  const go = () => { if (!raf && playing && inView && !held) { t0 = 0; raf = requestAnimationFrame(tick); } };
  const stop = () => { cancelAnimationFrame(raf); raf = 0; };
  const seek = x => { t = Math.max(0, Math.min(T - 0.01, x)); t0 = 0; draw(t); };
  const setPlay = p => { playing = p; btn.textContent = p ? 'Pause' : 'Play'; if (p) go(); else stop(); };

  // scrubber: click or drag to seek, arrows step, space plays
  const at = e => { const b = track.getBoundingClientRect(); return (e.clientX - b.left) / b.width * T; };
  let drag = false;
  track.addEventListener('pointerdown', e => { drag = true; track.setPointerCapture(e.pointerId); stop(); seek(at(e)); });
  track.addEventListener('pointermove', e => { if (drag) seek(at(e)); });
  const up = () => { if (!drag) return; drag = false; go(); };
  track.addEventListener('pointerup', up); track.addEventListener('pointercancel', up);
  track.addEventListener('keydown', e => {
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { e.preventDefault(); stop(); seek(t + (e.key === 'ArrowRight' ? 0.5 : -0.5)); go(); }
    else if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); setPlay(!playing); }
  });
  btn.addEventListener('click', () => setPlay(!playing));

  // hover: one tooltip; a term of the loop line holds the figure on the phase it names
  const HL = { call: P.call + 3.3, append: P.append + 2.6, reply: P.reply + 2.4, end: P.end + 2.6 };
  const showTip = (el, text, e) => {
    const r = fig.getBoundingClientRect(), b = el.getBoundingClientRect();
    tip.textContent = text; tip.classList.add('on');
    const w = tip.offsetWidth, cx = e && e.clientX ? e.clientX : b.left + b.width / 2;
    tip.style.left = Math.max(8, Math.min(r.width - w - 8, cx - r.left - w / 2)) + 'px';
    tip.style.top = (b.bottom - r.top + 8) + 'px';
  };
  let resume = null;
  const enter = (c, e) => {
    showTip(c, c.dataset.tip, e);
    if (c.dataset.hl) { held = true; stop(); if (resume == null) resume = t; seek(HL[c.dataset.hl]); }
  };
  const leave = c => {
    tip.classList.remove('on');
    if (c.dataset.hl) { held = false; if (resume != null) { seek(resume); resume = null; } go(); }
  };
  fig.addEventListener('pointerover', e => { const c = e.target.closest('[data-tip]'); if (c && fig.contains(c)) enter(c, e); });
  fig.addEventListener('pointerout', e => { const c = e.target.closest('[data-tip]'); if (c && !c.contains(e.relatedTarget)) leave(c); });
  fig.addEventListener('focusin', e => { const c = e.target.closest('[data-tip]'); if (c) enter(c); });
  fig.addEventListener('focusout', e => { const c = e.target.closest('[data-tip]'); if (c) leave(c); });

  if (reduce) { btn.hidden = true; seek(T - 0.02); return; }
  draw(0, true);
  if ('IntersectionObserver' in window) new IntersectionObserver(es => es.forEach(e => { inView = e.isIntersecting; if (inView) go(); else stop(); }), { threshold: 0.25 }).observe($('.lp-main'));
  else { inView = true; go(); }
})();
