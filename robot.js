/* Real-robot runs as a ledger of setbacks: the plan the model wrote at turn 1, and each time a move
   failed, what it concluded (verbatim) and what it changed, revealed as the uncut video reaches it. */
(() => {
  const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const mmss = s => { s = Math.max(0, Math.round(s)); return `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`; };
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const root = $('#player');
  if (!root) return;

  // kind: x = a move failed, ok = a step done, eye = it double-checks. a..b = turns. q = [turn, from, to] cut verbatim.
  const RUNS = [
    {
      key: 'drawer', json: 'data/episode_drawer.json',
      keys: [[19, 'Slips off the handle'], [35, 'Closes on air, twice'], [60, 'Clear plastic: no depth'], [69, 'Calls it closed, looks again: still open', 'chk'], [83, 'Checks both cameras, then says done', 'chk']],
      steps: [['Open the bottom drawer', 1, 55], ['Pick up the green block', 56, 58], ['Put it in the drawer', 59, 66], ['Push the drawer closed', 67, 82], ['Check, then finish', 83, 84]],
      events: [
        { s: 0, kind: 'x', a: 6, b: 7, what: 'The reach toward the handle stops after 0.4 cm: the next step is out of reach.', q: [[7, "maybe I'm misjudging the handle's height", 'height.']], fix: 'Measures the handle again at three points.' },
        { s: 0, kind: 'x', a: 19, b: 20, what: 'The pull stops after 2.1 cm: the fingers slipped off the handle.', q: [[20, 'SLIPPED: lost the handle during the pull', 'during the pull'], [20, 'Better pull strategy:', 'and check.']], fix: 'Opens, grips again, plans a shorter pull.' },
        { s: 0, kind: 'x', a: 26, b: 27, what: 'With the wrist level, that low a pose is out of reach.', q: [[27, 'with a horizontal wrist, z=3.6 is unreachable', 'unreachable'], [27, 'pitch 15-20 is nearly horizontal', 'left-right.']], fix: 'Tilts the wrist 10°; the fingers still close left-right, as the task asks.' },
        { s: 0, kind: 'x', a: 35, b: 36, what: 'Closes on air: the fingers shut all the way.', q: [[36, 'the closed finger tips are touching just below the bar', 'below the bar'], [36, 'So the bar is about 1 cm above', 'pad center']], fix: 'Raises the hand about 1 cm.' },
        { s: 0, kind: 'x', a: 46, b: 47, what: 'Closes on air again.', q: [[47, 'Missed again', 'held=none)'], [47, 'So the bar is about 1 cm above', 'pad center.']], fix: 'Raises 1.2 cm and nudges in only 0.8 cm before closing.' },
        { s: 0, kind: 'ok', a: 53, b: 55, what: 'Grips the handle and pulls slowly. The drawer opens.', q: [[54, 'Last time the pull slipped after 2.1 cm', 'Pull slowly'], [55, 'The drawer is open!', 'open!']] },
        { s: 1, kind: 'ok', a: 56, b: 58, what: 'Grips the green block.', q: [[58, 'Close now:', 'Close.']] },
        { s: 2, kind: 'x', a: 60, b: 63, what: 'Asks where the open drawer is. It is clear plastic: depth returns no point.', q: [[60, 'agentview has no depth here', 'no depth here', 'r'], [63, 'The ray goes into the tray interior', 'tray floor or interior.']], fix: 'Zooms in and aims at the tray floor, which depth can see.' },
        { s: 2, kind: 'ok', a: 64, b: 66, what: 'Checks through the wrist camera that the block is over the drawer, then lets go.', q: [[66, 'I can see the opened drawer', 'interior'], [66, 'Good enough: release here', 'into the tray.']] },
        { s: 3, kind: 'x', a: 69, b: 71, what: 'Sees the block through the see-through front and calls the drawer closed, then checks once more: it is still open.', q: [[70, 'the green block is visible through the translucent front', 'translucent front'], [70, 'Yes! The drawer is closed', 'inside.'], [70, 'One more check:', 'only partially?'], [71, 'Wait', 'inside it?!']], fix: 'Goes back to push it again.' },
        { s: 3, kind: 'x', a: 74, b: 75, what: 'Closes on air at the handle.', q: [[75, 'Missed by a slight margin', 'margin.']], fix: 'Shifts about 1 cm and tries again.' },
        { s: 3, kind: 'x', a: 77, b: 79, what: 'The hand meets resistance above the open tray.', q: [[78, 'the hand is pressing against something from above', 'from above'], [78, 'Reposition: lower the hand in front of the handle', 'in front of the handle']], fix: 'Backs out, drops in front of the handle, pushes it straight in.' },
        { s: 3, kind: 'ok', a: 80, b: 82, what: 'Pushes in two stages until the front is flush.', q: [[81, 'Progress: The push dragged 5.7 cm', 'inward?'], [82, 'the drawer is closed!', 'closed!']] },
        { s: 4, kind: 'eye', a: 83, b: 84, what: 'Checks both cameras, then calls finish.', q: [[83, 'Agent view: The cabinet front is flush', 'aligned.'], [84, 'Final state confirmed:', 'inside the bottom drawer']] },
      ],
    },
    {
      key: 'trash', json: 'data/episode_trash.json',
      keys: [[2, 'Blocked by a bin rim'], [11, 'Not sure the cube went in', 'chk'], [22, 'Checks from above, then says done', 'chk']],
      steps: [['Light-blue block into the blue bin', 1, 15], ['Green block into the green bin', 15, 21], ['Check both bins, then finish', 22, 25]],
      events: [
        { s: 0, kind: 'x', a: 2, b: 5, what: 'Three moves in a row stop at a bin rim.', q: [[3, 'The move was BLOCKED', 'BLOCKED'], [5, 'The hand seems to be colliding with the near rim/wall of the blue bin', 'blue bin.']], fix: 'Comes in low from the front, wrist tilted 15°.' },
        { s: 0, kind: 'ok', a: 6, b: 8, what: 'Centers the cube between the fingers and grips it.', q: [[8, 'Held = something', 'holding cube)']] },
        { s: 0, kind: 'ok', a: 9, b: 10, what: 'Lifts it over the rims and drops it over the blue bin.', q: [[10, 'Now drop:', 'into bin.']] },
        { s: 0, kind: 'eye', a: 11, b: 15, what: 'Cannot see the cube in the bin, so it keeps looking with other cameras.', q: [[12, "I don't see the light-blue cube inside clearly", 'clearly.'], [14, "maybe the cube didn't go in", '(between our hand and bin)?'], [15, 'the light-blue cube clearly INSIDE', 'first drop confirmed.']] },
        { s: 1, kind: 'x', a: 14, b: 15, what: 'On the way to the green block, the hand hits the green bin rim.', q: [[15, 'it hit the green bin rim?', 'rim?'], [15, 'Now reposition: go up first', 'outside bins.']], fix: 'Goes up above the rims first, then down to the block.' },
        { s: 1, kind: 'ok', a: 16, b: 18, what: 'Centers the green block and grips it.', q: [[18, 'The green block is centered between the pads', 'Close gripper now.']] },
        { s: 1, kind: 'ok', a: 19, b: 21, what: 'Drops it over the green bin.', q: [[21, 'Agentview shows the held green block', 'good alignment.']] },
        { s: 2, kind: 'eye', a: 22, b: 25, what: 'Unsure from the side, it lifts the hand and looks straight down into both bins.', q: [[24, 'To be more certain', 'from higher'], [25, 'green bin with a green block standing inside', 'inside'], [25, 'Both drops confirmed.', 'confirmed.']] },
      ],
    },
  ];
  const ICON = { x: '✕', ok: '✓', eye: '' };
  const FF = 16, CPS = reduce ? 1e9 : 52;

  const V = $('#rbV'), led = $('#rbLed'), tl = $('#rbTl'), track = $('.tltrack', tl), tip = $('#rbTip');
  let EP = null, R = null, EV = [], mode = 'hl', manual = 1, raf = 0;
  const cache = {};
  const view = { turn: -1, phase: '', img: '', rate: '', ck: -2, tk: -1 };

  const T = n => EP.turns.find(t => t.n === n);
  const span = () => EP.turns.at(-1).t1;
  const etNow = () => V.currentTime - EP.video_offset_s;
  const turnAt = et => { let i = 0; for (let k = 0; k < EP.turns.length; k++) if (EP.turns[k].t0 <= et) i = k; return i; };
  const callText = t => `${t.tool}(${t.args && t.args !== '{}' ? t.args.replace(/^\{|\}$/g, '').replace(/"/g, '').replace(/,(?=\S)/g, ', ') : ''})`;
  const rateAt = et => {
    if (mode !== 'hl') return manual;
    const on = EV.filter(e => et >= e.w0 && et < e.w1);
    return on.length ? Math.min(...on.map(e => e.rate)) : FF;
  };

  function build(ep, run) {
    EP = ep; R = run;
    view.turn = -1; view.img = ''; view.phase = ''; view.rate = ''; view.ck = -2; view.tk = -1; thought(null);
    $('#rbTask').textContent = ep.instruction;
    if (V.getAttribute('src') !== ep.video) { V.poster = ep.poster || 'media/drawer_poster.jpg'; V.src = ep.video; }
    // events: verbatim quotes and a reading-pace window each
    EV = run.events.map((e, k) => {
      const quotes = e.q.map(([n, from, to, src]) => {
        const s = (src === 'r' ? T(n).receipt : T(n).think) || '', i = s.indexOf(from), j = i < 0 ? -1 : s.indexOf(to, i);
        return i < 0 || j < 0 ? null : { n, r: src === 'r', text: s.slice(i, j + to.length) };
      }).filter(Boolean);
      const w0 = Math.max(0, T(e.a).t0 - 1), w1 = T(e.b).t1 + 0.3;
      const chars = quotes.reduce((a, q) => a + q.text.length, 0) + (e.fix ? e.fix.length : 0);
      const want = 3 + chars / 26;
      const rate = Math.max(1, Math.min(8, Math.round((w1 - w0) / want * 2) / 2));
      return { ...e, k, quotes, w0, w1, rate, st: '' };
    });
    const nx = EV.filter(e => e.kind === 'x').length;
    $('#rbStats').innerHTML = `<b>${ep.turns_total}</b> turns · <b>${mmss(ep.seconds)}</b> uncut · <b class="x">${nx}</b> setback${nx === 1 ? '' : 's'} shown`;
    // ledger: the plan, steps, and events (hidden until the video reaches them)
    $('#rbSteps').innerHTML = run.steps.map(([name, a, b], s) => `<li class="rb-step" data-s="${s}">
      <div class="rb-sh"><i class="rb-sd"></i><b>${esc(name)}</b><small>turn${a === b ? '' : 's'} ${a}${a === b ? '' : '–' + b}</small></div>
      <ol class="rb-evs">${EV.filter(e => e.s === s).map(e => `<li class="rb-ev k-${e.kind} rb-fut" data-k="${e.k}">
        <button class="rb-eh" type="button"><i class="rb-ic">${ICON[e.kind]}</i><span class="rb-what">${esc(e.what)}</span><small>turn${e.a === e.b ? '' : 's'} ${e.a}${e.a === e.b ? '' : '–' + e.b}</small></button>
        <div class="rb-body">${e.quotes.map(q => `<p class="rb-q${q.r ? ' r' : ''}"><span class="rb-qt">turn ${q.n}${q.r ? ' · tool' : ''}</span><q data-full="${esc(q.text)}"${q.r ? ' data-r="1"' : ''}></q></p>`).join('')}${e.fix ? `<p class="rb-fix"><span>Fix</span>${esc(e.fix)}</p>` : ''}</div>
      </li>`).join('')}</ol></li>`).join('');
    led.scrollTop = 0;
    // timeline: every turn, the event windows, a marker per event
    const pct = v => (v / span() * 100).toFixed(3) + '%';
    track.innerHTML = ep.turns.map(t => `<div class="ts ${t.group}" style="left:${pct(t.t0)};width:calc(${pct(t.t1 - t.t0)} - 1px)"><i style="width:${((t.tr - t.t0) / Math.max(0.01, t.t1 - t.t0) * 100).toFixed(1)}%"></i></div>`).join('');
    const keys = (run.keys || []).map(([n, label, cls], j) => ({ n, label, j, chk: cls === 'chk', t0: T(n).t0 }));
    R.K = keys;
    $('#rbKeys').innerHTML = keys.length ? `<span class="rb-kl">Key moments</span>` + keys.map(c => `<button type="button" class="rb-kb${c.chk ? ' chk' : ''}" data-j="${c.j}"><i>${c.j + 1}</i>${esc(c.label)}</button>`).join('') : '';
    const chOf = e => keys.find(c => c.n === e.a);
    $('.tlbands', tl).innerHTML = EV.map(e => `<div class="rb-band k-${e.kind}" style="left:${pct(e.w0)};width:${pct(e.w1 - e.w0)}"></div><button class="rb-mk k-${e.kind}${chOf(e) ? ' ch' : ''}${chOf(e) && chOf(e).chk ? ' chk' : ''}" data-k="${e.k}"${chOf(e) ? ` data-j="${chOf(e).j}"` : ''} style="left:${pct(T(e.a).t0)}" aria-label="${esc(e.what)}">${chOf(e) ? chOf(e).j + 1 : ICON[e.kind]}</button>`).join('');
    const step = span() > 420 ? 120 : 60;
    $('.tlaxis', tl).innerHTML = Array.from({ length: Math.floor(span() / step) + 1 }, (_, k) => k * step).map(v => `<span style="left:${pct(v)}">${mmss(v)}</span>`).join('');
    const go = () => { V.currentTime = Math.max(0, ep.turns[0].t0 + ep.video_offset_s); update(true); };
    if (V.readyState >= 1) go(); else V.addEventListener('loadedmetadata', go, { once: true });
    update(true);
  }

  // type one event's quotes, then show its fix
  function typeEvent(e, el) {
    const qs = $$('q', el), t0 = performance.now(), offs = [];
    let acc = 150;
    qs.forEach(q => { offs.push(acc); acc += q.dataset.full.length / CPS * 1000 + 350; });
    el.classList.remove('typed');
    qs.forEach(q => (q.textContent = ''));
    cancelAnimationFrame(e.typing);
    const stepT = now => {
      let more = false;
      qs.forEach((q, k) => {
        const tx = q.dataset.full, n = Math.max(0, Math.min(tx.length, Math.floor((now - t0 - offs[k]) / 1000 * CPS)));
        if (n < tx.length) more = true;
        if (q.dataset.n !== String(n)) { q.dataset.n = n; q.innerHTML = esc(tx.slice(0, n)) + (n > 0 && n < tx.length ? '<span class="rb-cur"></span>' : ''); }
      });
      if (e.st === 'now') mirror(e, el);
      if (more) e.typing = requestAnimationFrame(stepT); else el.classList.add('typed');
    };
    e.typing = requestAnimationFrame(stepT);
  }
  // the model's own words of the event under way, large, on the video
  const TH = $('#rbThink');
  function thought(e, html, n) {
    if (!e) { if (TH.classList.contains('on')) { TH.classList.remove('on'); view.tk = -1; } return; }
    TH.className = `rb-think on k-${e.kind}`;
    TH.innerHTML = `<span class="rb-tk"><i>${ICON[e.kind] || '◉'}</i>turn ${n} · in its own words</span><q>${html}</q>`;
  }
  function mirror(e, el) {
    const qs = $$('q', el).filter(q => !q.dataset.r), started = qs.filter(q => +q.dataset.n > 0 || q.textContent);
    const q = started.pop() || qs[0];
    if (!q) return thought(null);
    const n = e.quotes.filter(x => !x.r)[qs.indexOf(q)].n;
    const html = q.innerHTML || '<span class="rb-cur"></span>';
    if (TH.dataset.h !== html) { TH.dataset.h = html; thought(e, html, n); }
  }
  function fill(e, el) { cancelAnimationFrame(e.typing); $$('q', el).forEach(q => { q.textContent = q.dataset.full; q.dataset.n = q.dataset.full.length; }); el.classList.add('typed'); if (e.st === 'now') mirror(e, el); }

  function update(force) {
    if (!EP) return;
    const et = etNow(), x = Math.min(1, Math.max(0, et / span()));
    $('.tlhead', tl).style.left = (x * 100) + '%';
    $('.tlfuture', tl).style.left = (x * 100) + '%';
    $('#rbClock').textContent = `${mmss(Math.max(0, et))} / ${mmss(EP.seconds)}`;
    const r = rateAt(et);
    if (!V.paused && Math.abs(V.playbackRate - r) > 0.01) V.playbackRate = r;
    // events: future (hidden), now (expanded, typing), past (one line)
    let newest = null;
    for (const e of EV) {
      const st = et < e.w0 ? 'fut' : et < e.w1 ? 'now' : 'past';
      if (st === e.st && !force) continue;
      const el = $(`.rb-ev[data-k="${e.k}"]`, led), was = e.st;
      e.st = st;
      el.classList.remove('rb-fut', 'rb-now', 'rb-past'); el.classList.add('rb-' + st);
      if (st === 'now') { newest = el; if (was !== 'now') (V.paused ? fill : typeEvent)(e, el); }
      else if (st === 'past') { fill(e, el); if (was === 'fut') newest = el; }
      else cancelAnimationFrame(e.typing);
      $(`.rb-mk[data-k="${e.k}"]`, tl).classList.toggle('on', st !== 'fut');
    }
    let ck = -1; (R.K || []).forEach(c => { if (et >= c.t0 - 1) ck = c.j; });
    if (ck !== view.ck) { view.ck = ck; $$('.rb-kb', root).forEach(b => b.classList.toggle('on', +b.dataset.j === ck)); $$('.rb-mk.ch', tl).forEach(b => b.classList.toggle('cur', +b.dataset.j === ck)); }
    const live = EV.filter(e => e.st === 'now').pop();
    if (!live) thought(null);
    else if (live.k !== view.tk || force) { view.tk = live.k; mirror(live, $(`.rb-ev[data-k="${live.k}"]`, led)); }
    const nx = EV.filter(e => e.kind === 'x' && e.st !== 'fut').length, fixed = EV.filter(e => e.kind === 'x' && e.st === 'past').length;
    $('#rbNx').textContent = nx; $('#rbFixed').textContent = fixed;
    // steps: to do, doing, done
    R.steps.forEach(([, a, b], s) => {
      const st = et >= T(b).t1 ? 'done' : et >= T(a).t0 ? 'doing' : 'todo';
      const li = $(`.rb-step[data-s="${s}"]`, led);
      if (li.dataset.st !== st) { li.dataset.st = st; }
    });
    if (newest) {
      const top = newest.getBoundingClientRect().top - led.getBoundingClientRect().top + led.scrollTop - led.clientHeight * 0.3;
      led.scrollTo({ top: Math.max(0, top), behavior: reduce || force ? 'auto' : 'smooth' });
    }
    // video overlay: this turn, thinking or calling, the last reply's status; what the model sees
    const i = turnAt(et), t = EP.turns[i], prev = EP.turns[i - 1];
    const phase = et < t.tr ? 'think' : 'call';
    const rl = V.paused ? 'paused' : mode === 'hl' ? (r < FF ? `slowed to ${r}×` : `${FF}× fast-forward`) : `${r}×`;
    if (rl !== view.rate) { view.rate = rl; const b = $('#rbRate'); b.textContent = rl; b.className = 'rb-rate' + (mode === 'hl' && r < FF && !V.paused ? ' slow' : ''); }
    if (i !== view.turn || phase !== view.phase || force) {
      const bad = prev && prev.status !== 'DONE' ? `<span class="rb-bad">${esc(prev.status.replace('_', ' '))}</span>` : '';
      $('#rbSub').innerHTML = `<b>turn ${t.n}</b>` + (phase === 'think'
        ? `${bad}<span class="rb-ph">thinking · ${t.tok.toLocaleString('en-US')} tokens</span>`
        : `<code>${esc(callText(t))}</code>`);
      view.turn = i; view.phase = phase;
      const src = prev ? prev.img : EP.img0;
      if (src && src !== view.img) {
        view.img = src;
        const img = $('#rbImg'), n = new Image();
        n.onload = () => { img.src = src; }; n.src = src;
      }
      $('#rbImgCap').textContent = `what it sees at turn ${t.n}`;
    }
  }
  const loop = () => { update(); raf = V.paused ? 0 : requestAnimationFrame(loop); };
  V.addEventListener('play', () => { if (EP) V.playbackRate = rateAt(etNow()); if (!raf) raf = requestAnimationFrame(loop); });
  V.addEventListener('pause', () => update(true));
  for (const ev of ['seeked', 'loadeddata']) V.addEventListener(ev, () => update(true));
  const seek = (et, play) => { V.currentTime = Math.max(0, et + EP.video_offset_s); update(true); if (play) { delete V.dataset.held; V.play().catch(() => {}); } };

  // clicks: an event in the ledger or on the timeline jumps there
  led.addEventListener('click', e => { const b = e.target.closest('.rb-eh'); if (b) { const ev = EV[+b.parentElement.dataset.k]; seek(ev.w0 + 0.05, true); } });
  tl.addEventListener('click', e => { const b = e.target.closest('.rb-mk'); if (b) { e.stopPropagation(); seek(EV[+b.dataset.k].w0 + 0.05, true); } });
  const etFrom = e => { const r = track.getBoundingClientRect(); return Math.min(span(), Math.max(0, (e.clientX - r.left) / r.width * span())); };
  tl.addEventListener('pointerdown', e => { if (!EP || e.target.closest('.rb-mk')) return; seek(etFrom(e), false); tl.setPointerCapture(e.pointerId); });
  tl.addEventListener('pointermove', e => {
    if (!EP) return;
    const et = etFrom(e), t = EP.turns[turnAt(et)], r = tl.getBoundingClientRect(), mk = e.target.closest('.rb-mk');
    tip.textContent = mk ? EV[+mk.dataset.k].what : `turn ${t.n} · ${t.tool} · ${mmss(et)}`;
    tip.style.left = (e.clientX - r.left) + 'px'; tip.classList.add('on');
    if (tl.hasPointerCapture(e.pointerId)) seek(et, false);
  });
  tl.addEventListener('pointerleave', () => tip.classList.remove('on'));

  // controls
  {
    const box = $('#rbSpeeds'), btn = $('#rbPlay');
    box.addEventListener('click', e => {
      const b = e.target.closest('button');
      if (!b) return;
      if (b === btn) { if (V.paused) { delete V.dataset.held; V.play().catch(() => {}); } else { V.dataset.held = '1'; V.pause(); } return; }
      mode = b.dataset.m; manual = +b.dataset.r || 1;
      $$('[data-m]', box).forEach(x => x.classList.toggle('on', x === b));
      if (!V.paused && EP) V.playbackRate = rateAt(etNow());
      update(true);
    });
    const sync = () => { btn.textContent = V.paused ? 'Play' : 'Pause'; };
    V.addEventListener('play', sync); V.addEventListener('pause', sync); sync();
  }
  $('#rbKeys').addEventListener('click', e => { const b = e.target.closest('.rb-kb'); if (b && R.K) seek(Math.max(0, R.K[+b.dataset.j].t0 - 0.6), true); });
  $('#rbTask').addEventListener('click', e => e.currentTarget.classList.toggle('open'));
  if ('IntersectionObserver' in window && !reduce) {
    new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { if (!V.dataset.held) V.play().catch(() => {}); } else V.pause(); }), { threshold: 0.3 }).observe($('.rb-grid', root));
  }
  function load(k, play) {
    const run = RUNS[k];
    return (cache[run.key] ? Promise.resolve(cache[run.key]) : fetch(run.json).then(r => r.json()).then(ep => (cache[run.key] = ep)))
      .then(ep => { build(ep, run); if (play) { delete V.dataset.held; V.play().catch(() => {}); } })
      .catch(() => { $('#rbStats').textContent = 'The episode data could not be loaded.'; });
  }
  {
    const tabs = $$('.rb-tabs button', root);
    tabs.forEach((b, k) => b.addEventListener('click', () => {
      if (b.classList.contains('on')) return;
      tabs.forEach(x => { x.classList.toggle('on', x === b); x.setAttribute('aria-selected', x === b ? 'true' : 'false'); });
      const playing = !V.paused; V.pause();
      load(k, playing);
    }));
  }
  load(0, false);
  // the case study above jumps here: show the drawer run at turn n
  window.rbJump = n => {
    const at = () => { const t = EP.turns.find(x => +x.n === +n); if (t) seek(+t.t0 + 0.05, true); };
    root.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'start' });
    if (EP && R && R.key === 'drawer') return at();
    $$('.rb-tabs button', root).forEach((x, i) => { x.classList.toggle('on', !i); x.setAttribute('aria-selected', !i ? 'true' : 'false'); });
    V.pause(); load(0, false).then(at);
  };
})();
