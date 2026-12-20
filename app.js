{
const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const mmss = s => { s = Math.max(0, Math.round(s)); return String(Math.floor(s / 60)).padStart(2, '0') + ':' + String(s % 60).padStart(2, '0'); };
const kfmt = n => n >= 1000 ? (n / 1000).toFixed(1) + 'K' : String(n);
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;

/* ---------- fixed data (verified numbers) ---------- */
const TOOLS = [
  ['look', 'Observe', [['perceive', 'list objects with 3D boxes'], ['locate', 'pixel to 3D point'], ['zoom', 'crop a camera view']]],
  ['act', 'Act', [['move_to', 'hand to a pose'], ['move_by', 'relative move, optionally compliant'], ['home', 'back to the start pose'], ['wait', 'let the scene settle'], ['gripper', 'open or close']]],
  ['end', 'Stop', [['finish', 'end the episode; the model decides when']]],
];
const STEPS = [0, 20, 40, 60, 80, 90, 100, 110, 120];  // site_data/curves/lineage.csv
const SUCC = [49.75, 59.5, 59.25, 67.5, 71.0, 69.0, 71.0, 70.5, 72.0];
const TOK = [46.8, 44.6, 33.9, 28.4, 25.6, 22.0, 22.2, 22.3, 22.7];
const OOB = [44.5, 13.8, 1.75, 0.5, 0.25, 0, 0, 0, 0];
const DUMB = [
  ['In-domain'],
  ['LIBERO-2000', 'four suites, 2,000 episodes', 47.45, 70.4],
  ['Perturbed'],
  ['LIBERO-PRO', 'objects, layouts, instructions', 44.1, 67.2],
  ['LIBERO-Plus', 'cameras, lighting, noise', 34.6, 65.7],
  ['New simulators'],
  ['RoboTwin 2.0', 'different simulator, 500 episodes', 31.2, 35.8],
  ['RoboLab', 'different task suite', 23.3, 39.2],
  ['RoboDojo', 'two-arm robot, 42 tasks', 4.76, 11.9],
  ['New robots'],
  ['G1-D digital twin', 'humanoid, tall bin, 40 trials', 0, 50],
  ['Real G1-D', 'Unitree humanoid', null, null, 'media/drawer_poster.jpg', '84 turns, uncut, see the run above'],
  ['General & Agent'],
  ['General', 'GSM8K and IFEval, average', 89.4, 90.65],
  ['Spatial understanding', '7 benchmarks, average', 78.45, 78.15],
  ['Agent', '5 agent benchmarks, average', 71.57, 73.16]
];
const COMPUTE = [  // [name, H100-eq GPU-hours (solid), trained on, recipe, class, full total if only part is solid]
  ['Simple-RUA', 82, 'LIBERO only', 'RL only', 'us'],
  ['Fast-RUA', 650, 'RL on LIBERO', 'after SFT on 4 simulators (not counted)'],
  ['Neso', 1000, 'LIBERO-Spatial only', 'RL only'],
  ['PyRUA-Coder', 12000, 'LIBERO + RoboDojo', 'SFT + RL'],
  ['PEAR', 50000, 'LIBERO + two-arm RoboDojo', 'RL only'],
];
const TABLE = [
  ['LIBERO-2000', 'native, 10× steps', '47.5', '70.8'], ['LIBERO-2000', 'native, official steps', '25.9', '38.4'],
  ['LIBERO-PRO', 'native, 10× steps', '44.2', '67.5'], ['LIBERO-Plus', 'native, 10× steps', '34.6', '65.7'],
  ['RoboLab-120', 'native', '23.3', '39.2'], ['RoboTwin val-100', 'success', '33', '44'],
  ['RoboDojo-42', 'wins', '2', '5'], ['G1-D twin, tall bin', 'success', '0/40', '20/40'],
  ['8 reasoning benchmarks', 'macro average', '80.85', '80.57'], ['Tokens per reasoning question', 'mean', '3,373', '2,464'],
  ['Tokens per LIBERO episode', 'mean', '46.6K', '23.1K'], ['τ²-bench, 278 tasks', 'pass@1', '85.61', '85.97'],
];
/* ---------- entrance and reveal ---------- */
$$('.ld').forEach((e, i) => e.style.setProperty('--d', i * 90 + 'ms'));
const onShow = new Map();
const canIO = 'IntersectionObserver' in window && !reduce;
const revealIO = canIO ? new IntersectionObserver(es => {
  let k = 0;
  for (const e of es) {
    if (!e.isIntersecting) continue;
    const el = e.target;
    el.style.setProperty('--d', (k++ * 70) + 'ms');
    el.classList.add('in');
    revealIO.unobserve(el);
    onShow.get(el)?.();
  }
}, { rootMargin: '0px 0px -8% 0px', threshold: 0.12 }) : null;
const whenShown = (el, fn) => { onShow.set(el, fn); if (!canIO) { el.classList.add('in'); fn(); } };
$$('.rv').forEach(el => canIO ? revealIO.observe(el) : el.classList.add('in'));

/* ---------- harness board ---------- */
/* ---------- the nine tools: one animated card each ---------- */
const HAND = (cls = '') => `<g class="hand ${cls}"><rect x="-13" y="-16" width="26" height="9" rx="2.5" class="wr"/><rect x="-12" y="-7" width="6" height="16" rx="2" class="fl"/><rect x="6" y="-7" width="6" height="16" rx="2" class="fr"/></g>`;
const FRAME = '<rect class="frm" x="6" y="6" width="128" height="84" rx="7"/>';
const PIC = {
  perceive: `${FRAME}<rect class="cube" x="30" y="50" width="16" height="16" rx="2"/><ellipse class="plate" cx="92" cy="60" rx="22" ry="11"/>
    <rect class="bx b1" x="25" y="45" width="26" height="26" rx="3"/><rect class="bx b2" x="66" y="45" width="52" height="30" rx="3"/>
    <text class="bl l1" x="25" y="40">cube</text><text class="bl l2" x="66" y="40">plate</text>`,
  locate: `${FRAME}<rect class="cube" x="74" y="46" width="16" height="16" rx="2"/>
    <g class="xh" transform="translate(82 54)"><circle r="7"/><path d="M-12 0H-4M4 0H12M0 -12V-4M0 4V12"/></g>
    <text class="rd" x="70" y="84" text-anchor="middle">(38, 10, 3) cm</text>`,
  zoom: `${FRAME}<g class="zsrc"><rect class="cube" x="98" y="26" width="8" height="8" rx="1"/><rect class="sel" x="88" y="18" width="28" height="22" rx="2"/></g>
    <g class="zout"><rect class="zbg" x="6" y="6" width="128" height="84" rx="7"/><rect class="cube" x="56" y="34" width="30" height="30" rx="3"/><text class="rd" x="70" y="84" text-anchor="middle">crop, sharper</text></g>`,
  move_to: `${FRAME}<circle class="tgt" cx="108" cy="30" r="9"/><path class="tgt2" d="M108 18V24M108 36V42M96 30H102M114 30H120"/><path class="trail" d="M32 70L108 30"/><g class="mv1" transform="translate(32 70)">${HAND()}</g>`,
  move_by: `${FRAME}<rect class="cab" x="62" y="24" width="56" height="54" rx="2"/><g class="drw"><rect class="dfr" x="64" y="52" width="52" height="22" rx="1.5"/><rect class="dhd" x="84" y="61" width="12" height="4" rx="1"/>
    <g transform="translate(90 63) rotate(90)">${HAND()}</g></g><path class="arr" d="M58 88H22M28 83L22 88L28 93"/><text class="rd" x="40" y="20" text-anchor="middle">compliant</text>`,
  home: `${FRAME}<path class="hm" d="M18 34L30 24L42 34V46H18Z"/><path class="trail" d="M104 68Q70 72 34 42"/><g class="mv3" transform="translate(104 68)">${HAND()}</g>`,
  wait: `${FRAME}<g transform="translate(50 50)">${HAND()}</g><circle class="ring0" cx="100" cy="48" r="14"/><circle class="ring" cx="100" cy="48" r="14"/><text class="rd" x="100" y="80" text-anchor="middle">settle</text>`,
  gripper: `${FRAME}<rect class="cube" x="61" y="48" width="18" height="18" rx="2"/><g class="gr" transform="translate(70 48)"><rect x="-16" y="-22" width="32" height="9" rx="2.5" class="wr"/><rect x="-22" y="-13" width="6" height="24" rx="2" class="fl"/><rect x="16" y="-13" width="6" height="24" rx="2" class="fr"/></g>
    <text class="rd" x="70" y="88" text-anchor="middle">8.0 → 1.8 cm</text>`,
  finish: `${FRAME}<ellipse class="plate" cx="58" cy="62" rx="24" ry="12"/><rect class="cube g" x="49" y="44" width="18" height="16" rx="2"/><rect class="cube" x="50" y="30" width="16" height="14" rx="2"/>
    <g class="ok"><circle cx="104" cy="34" r="14"/><path d="M97 34L102 39L111 29"/></g>`,
};
// tool text: signature and description from the served tool list; call and receipt verbatim from real-robot runs (cuts marked …)
const TC = {
  perceive: ['perceive(target?, cam?)', 'Find objects. Each one comes back with a 3D centre and size.',
    'perceive(cam="agentview", target="blue block")', "DONE: 1 object matching 'blue block' in agentview. #13: blue block (0.96) | centre=(42.5, 27.7, 1.4) ±1.0 cm | size=(5.6, 5.0, 3.6) cm …", 'stacking, turn 2'],
  locate: ['locate(cam, x, y)', 'Point at a pixel; get the 3D point behind it and what it lies on.',
    'locate(cam="agentview", x=520, y=533)', 'DONE: agentview (520, 533) by depth. point=(37.9, 9.6, -3.0) ±0.6 cm | on #12 white plate (0.84) …', 'stacking, turn 10'],
  zoom: ['zoom(cam, box? | id?)', 'Look closer: a full-resolution view, or a crop around an object or box.',
    'zoom(cam="agentview", box=[200, 280, 540, 500])', 'DONE: box in agentview, crop box [192, 152, 548, 627] of 0..1000. (plus the image)', 'drawer, turn 1'],
  move_to: ['move_to(xyz_cm, rpy_deg?)', 'Hand to a position in cm and an angle in degrees. Stops early if it meets resistance.',
    'move_to(xyz_cm=[41, 27.8, 14], rpy_deg=[0, 40, 0])', 'DONE: moved 12.3 of 12.4 cm and turned 41 of 40 deg in a straight line.', 'stacking, turn 4'],
  move_by: ['move_by(delta_xyz_cm, compliant?)', 'Relative move. With compliant=true the hand follows a drawer or door along its own track.',
    'move_by(delta_xyz_cm=[6, 0, 0], compliant=true)', 'DONE: dragged 5.7 of 6.0 cm along a straight line … compliant travel stopped at resistance after 5.7 cm / 2 deg; end-stop or contact', 'drawer, turn 80'],
  home: ['home()', 'Back to the start pose. Anything held stays held.',
    'home()', 'DONE: moved 8.1 cm back to the start pose.', 'drawer, turn 70'],
  wait: ['wait(seconds)', 'Let time pass so the scene settles. The robot does not move.',
    'wait(seconds=2)', 'DONE: waited 2.0 s; the hand did not move.', 'drawer, another run'],
  gripper: ['gripper(open | close)', 'Open or close. The reply says how far the fingers really closed, so a miss is plain.',
    'gripper(action="close")', 'DONE: closed from 8.0 to 4.7 cm; the fingers stopped before closing fully (opening=0.58).', 'stacking, turn 7'],
  finish: ['finish(summary)', 'End the episode with a summary. Only the model decides when.',
    'finish(summary="Completed the task: grasped the blue block …")', 'DONE: the episode ends.', 'stacking, turn 46'],
};
$('#tools').innerHTML = TOOLS.flatMap(([g, gname, list]) => list.map(([t]) => ({ g, gname, t }))).map(({ g, gname, t }, i) => {
  const [sig, d, call, back, src] = TC[t];
  return `<div class="tcard tool ${g}" tabindex="0" data-tool="${t}" style="--d:${i * 0.35}s">
     <svg class="pic p-${t}" viewBox="0 0 140 96" aria-hidden="true">${PIC[t] || ''}</svg>
     <div class="ttx"><span class="tg">${gname}</span><code class="tn">${esc(sig)}</code><p class="td">${esc(d)}</p></div></div>`;
}).join('');
{
  const f = $('#tools'), box = $('#tShow'), cards = [...f.querySelectorAll('.tcard')];
  let cur = -1, held = false, inView = false, timer = 0;
  const show = i => {
    cur = (i + cards.length) % cards.length;
    const t = cards[cur].dataset.tool, [, , call, back, src] = TC[t];
    cards.forEach((c, k) => c.classList.toggle('sel', k === cur));
    box.classList.remove('in'); void box.offsetWidth;
    box.querySelector('.c').textContent = call; box.querySelector('.r').textContent = back;
    box.querySelector('.src').textContent = src; box.dataset.g = [...cards[cur].classList].find(c => c === 'look' || c === 'act' || c === 'end') || 'act'; box.classList.add('in');
  };
  const cycle = () => { clearTimeout(timer); if (inView && !held && !reduce) timer = setTimeout(() => { show(cur + 1); cycle(); }, 4200); };
  cards.forEach((c, k) => {
    c.addEventListener('mouseenter', () => { held = true; show(k); clearTimeout(timer); });
    c.addEventListener('focus', () => { held = true; show(k); clearTimeout(timer); });
    c.addEventListener('mouseleave', () => { held = false; cycle(); });
  });
  show(0);
  if ('IntersectionObserver' in window) new IntersectionObserver(es => es.forEach(e => {
    inView = e.isIntersecting; f.classList.toggle('live', inView && !reduce); cycle();
  }), { threshold: 0.2 }).observe(f);
}

/* ---------- training charts (dots, pills, linked hover) ---------- */
const sigA = $('#sigA'), sigB = $('#sigB');
let modeB = 'tok', sigLive = false;
const CFG = {
  succ: { vals: SUCC, lo: 40, hi: 80, ticks: [40, 50, 60, 70, 80], f: v => v + '%', title: 'Success, %', ends: ['49.8%', '72.0%'] },
  tok: { vals: TOK, lo: 15, hi: 50, ticks: [20, 30, 40, 50], f: v => v + 'K', title: 'Tokens generated per episode', ends: ['46.8K', '22.7K'] },
  oob: { vals: OOB, lo: 0, hi: 50, ticks: [0, 10, 20, 30, 40, 50], f: v => v + '%', title: 'Timeouts, % of episodes', ends: ['44.5%', '0%'] },
};
const ptColor = i => i === STEPS.length - 1 ? 'var(--best)' : `color-mix(in oklab, var(--g1), var(--g2) ${Math.round(i / (STEPS.length - 2) * 100)}%)`;
const pill = (x, y, txt, fill, anchor = 'middle') => {
  const w = txt.length * 7.3 + 14, h = 20, x0 = anchor === 'start' ? x : anchor === 'end' ? x - w : x - w / 2;
  return `<g class="pill"><rect x="${x0}" y="${y - h / 2}" width="${w}" height="${h}" rx="10" fill="${fill}"/><text x="${x0 + w / 2}" y="${y + 4}" text-anchor="middle">${esc(txt)}</text></g>`;
};
const geo = new Map();
function drawChart(svg, c) {
  const W = svg.clientWidth || 500, H = Math.max(260, Math.min(340, W * 0.66));
  const L = 46, R = 18, T = 22, B = 46, iw = W - L - R, ih = H - T - B;
  const X = s => L + iw * s / 120, Y = v => T + ih * (1 - (v - c.lo) / (c.hi - c.lo));
  geo.set(svg, { X, Y, c, T, B, H });
  let g = `<text class="at" x="${L}" y="${T - 8}">${c.title}</text>`;
  for (const v of c.ticks) g += `<line class="gl" x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}"/><text class="ax" x="${L - 8}" y="${Y(v) + 4}" text-anchor="end">${v}</text>`;
  for (const s of [0, 20, 40, 60, 80, 100, 120]) g += `<text class="ax" x="${X(s)}" y="${H - B + 20}" text-anchor="middle">${s}</text>`;
  g += `<text class="at" x="${L + iw / 2}" y="${H - 6}" text-anchor="middle">RL step</text>`;
  const pts = STEPS.map((s, i) => c.vals[i] == null ? null : [X(s), Y(c.vals[i])]).filter(Boolean);
  g += `<path class="ln" pathLength="1" d="M${pts.map(p => p[0].toFixed(1) + ',' + p[1].toFixed(1)).join('L')}"/>`;
  STEPS.forEach((s, i) => {
    if (c.vals[i] == null) return;
    g += `<circle class="pt" style="--d:${250 + i * 110}ms" cx="${X(s)}" cy="${Y(c.vals[i])}" r="${i === STEPS.length - 1 ? 7 : 6}" fill="${ptColor(i)}"/>`;
  });
  const last = STEPS.length - 1, up = c.vals[last] > c.vals[0];
  g += `<g class="lb" style="--d:${250 + last * 110 + 150}ms">${pill(X(0) + 10, Y(c.vals[0]) + (up ? 22 : -20), 'Qwen4-35B-A3B ' + c.ends[0], 'var(--g1)', 'start')}${pill(X(120) - 6, Y(c.vals[last]) + (up ? -22 : 22), 'Simple-RUA ' + c.ends[1], 'var(--best)', 'end')}</g>`;
  g += `<g class="hv"><line class="hl" y1="${T}" y2="${H - B}"/><g class="hp"></g></g>`;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.setAttribute('height', H);
  svg.innerHTML = g;
}
const drawSig = () => { drawChart(sigA, CFG.succ); drawChart(sigB, CFG[modeB]); };
const sigRO = new ResizeObserver(drawSig);
sigRO.observe(sigA);
const sigGo = (...svgs) => requestAnimationFrame(() => requestAnimationFrame(() => svgs.forEach(s => s.classList.add('go'))));
whenShown($('#sigFig'), () => { sigLive = true; sigGo(sigA, sigB); });
$('#sigToggle').addEventListener('click', e => {
  const b = e.target.closest('button');
  if (!b || b.dataset.m === modeB) return;
  modeB = b.dataset.m;
  $$('#sigToggle button').forEach(x => x.classList.toggle('on', x === b));
  sigB.classList.add('fade');
  setTimeout(() => {
    sigB.classList.remove('go');
    drawChart(sigB, CFG[modeB]);
    sigB.classList.remove('fade');
    if (sigLive) sigGo(sigB);
  }, 180);
});
function hover(i) {
  for (const svg of [sigA, sigB]) {
    const hv = svg.querySelector('.hv'), G = geo.get(svg);
    if (!hv || !G) continue;
    if (i < 0 || G.c.vals[i] == null) { hv.classList.remove('on'); continue; }
    const x = G.X(STEPS[i]), y = G.Y(G.c.vals[i]);
    hv.querySelector('.hl').setAttribute('x1', x); hv.querySelector('.hl').setAttribute('x2', x);
    const lab = (i === 0 ? 'Qwen4-35B-A3B' : i === STEPS.length - 1 ? 'Simple-RUA' : 'step ' + STEPS[i]) + ' · ' + G.c.f(G.c.vals[i]);
    hv.querySelector('.hp').innerHTML = pill(x + (x > svg.clientWidth * 0.6 ? -10 : 10), y - 22 < G.T + 10 ? y + 22 : y - 22, lab, '#fbfaf7', x > svg.clientWidth * 0.6 ? 'end' : 'start');
    hv.classList.add('on');
  }
}
for (const svg of [sigA, sigB]) {
  svg.addEventListener('pointermove', e => {
    const G = geo.get(svg); if (!G) return;
    const r = svg.getBoundingClientRect(), x = (e.clientX - r.left) * (svg.viewBox.baseVal.width / r.width);
    let best = 0;
    STEPS.forEach((s, i) => { if (Math.abs(G.X(s) - x) < Math.abs(G.X(STEPS[best]) - x)) best = i; });
    hover(best);
  });
  svg.addEventListener('pointerleave', () => hover(-1));
}

/* ---------- dumbbell ---------- */
const pct = v => Math.max(0, Math.min(100, v));
$('#dumb').innerHTML = DUMB.map(r => {
  if (r.length === 1) return `<div class="dg">${esc(r[0])}</div>`;
  const [n, sub, a, b, img, note] = r;
  if (img) return `<div class="dr img"><div class="nm">${esc(n)}<small>${esc(sub)}</small></div><div class="trk"><img src="${img}" alt="">${esc(note)}</div><div class="dv"></div></div>`;
  const d = b - a, flat = Math.abs(d) < 1;
  return `<div class="dr${flat ? ' flat' : ''}" data-a="${a}" data-b="${b}"><div class="nm">${esc(n)}<small>${esc(sub)}</small></div>
    <div class="trk"><div class="bar" style="left:${pct(Math.min(a, b))}%"></div><div class="dot" style="left:${pct(a)}%"></div><div class="dot us" style="left:${pct(a)}%"></div></div>
    <div class="dv"><b>${b}</b><span>${d > 0 ? '+' : ''}${d.toFixed(1)}</span></div></div>`;
}).join('') + `<div class="dr"><div></div><div class="trk">${[0, 25, 50, 75, 100].map(v => `<span style="position:absolute;left:${v}%;top:4px;transform:translateX(-50%);font:12px var(--mono);color:var(--faint)">${v}</span>`).join('')}</div><div></div></div>`;
whenShown($('#dumb').closest('.fig'), () => {
  $$('.dr[data-a]').forEach((r, k) => {
    const a = +r.dataset.a, b = +r.dataset.b;
    r.style.setProperty('--d', 200 + k * 80 + 'ms');
    requestAnimationFrame(() => requestAnimationFrame(() => {
      r.querySelector('.dot.us').style.left = pct(b) + '%';
      r.querySelector('.bar').style.width = Math.abs(pct(b) - pct(a)) + '%';
    }));
  });
});

/* ---------- waffle ---------- */
{
  const MAXV = Math.max(...COMPUTE.map(r => r[5] || r[1])), lg = v => Math.max(0.35, v / MAXV * 100), base = COMPUTE[0][1];
  const fmt = v => v === base ? String(v) : '~' + v.toLocaleString('en-US');
  $('#waffle').innerHTML = `<div class="cx">${COMPUTE.map(([n, v, data, how, c, full], k) => `<div class="cr ${c || ''}" style="--w:${lg(v).toFixed(2)}%;--wf:${lg(full || v).toFixed(2)}%;--d:${k * 140}ms">
      <span class="cn">${n}<small><b>${data}</b> · ${how}</small></span>
      <span class="ct">${full ? '<u></u>' : ''}<i></i></span>
      <span class="cm"><b>${v === base ? '1×' : Math.round(v / base) + '×'}</b><small>${fmt(v)} h${full ? ` of ~${full.toLocaleString('en-US')}` : ''}</small></span></div>`).join('')}
    <div class="cr ax"><span></span><span class="ct">${[0, 10000, 20000, 30000, 40000, 50000].map(v => `<em style="left:${v / MAXV * 100}%">${v ? v / 1000 + 'k' : '0'}</em>`).join('')}</span><span></span></div></div>`;
  whenShown($('#waffle'), () => requestAnimationFrame(() => requestAnimationFrame(() => $('#waffle').classList.add('go'))));
}

/* ---------- table, copy ---------- */

document.addEventListener('click', async e => {
  const b = e.target.closest('.copy');
  if (!b) return;
  try { await navigator.clipboard.writeText($('#' + b.dataset.for).textContent); b.textContent = 'Copied'; }
  catch { b.textContent = 'Select and copy'; }
  setTimeout(() => (b.textContent = 'Copy'), 1600);
});

/* ---------- main results table ---------- */
const MODELS = [  // [key, name, how trained, trained on]
  ['ours', 'Simple-RUA', 'RL only', '40 LIBERO tasks'],
  ['base', 'Base', 'before RL, same tools', 'nothing'],
  ['frq4', 'Fast-RUA', 'SFT', 'LIBERO-PRO, RoboTwin, RoboDojo, RoboCasa'],
  ['b27', 'Base', 'before training, Fast-RUA tools', 'nothing'],
  ['fr27', 'Fast-RUA', 'SFT, then RL', 'same SFT data + LIBERO'],
  ['pear', 'PEAR', 'RL', 'LIBERO + 2 RoboDojo tasks'],
  ['neso', 'Neso', 'RL', 'LIBERO-Spatial'],
];
const GROUPS = [['Qwen4-35B-A3B', '3B active per token', 3], ['Qwen3.8-27B', '27B dense', 4]];
const NA = 'na';
// [benchmark, detail, {model: [official, 10x, settled]}]; null = not run yet, NA = does not apply
// settled = strict_settled10_no_release on the 10x runs (numbers.json *__10x__settled10, *__10x_capped__settled10 for Neso, *__settled10_10x for Plus ours/base)
const MAIN = [  // values from site_data/numbers.json; [1×, 10×, Settled]; opts.settle: third column is the settle check only
  ['LIBERO, the training simulator', ''],
  ['LIBERO', '4 suites, 2,000 episodes', { ours: [38.4, 70.4, 68.1], base: [25.9, 47.45, 45.55], frq4: [73.6, 81.55, 76.15], b27: [18.4, 60.25, 55.4], fr27: [88.8, 89.65, 83.4], pear: [71.95, 74.75, 53.8], neso: [0.55, 22.55, 19.8] }, { star: 'neso' }],
  ['LIBERO-PRO', 'perturbed objects, layouts, tasks · 1,590', { ours: [36.29, 67.23, 64.21], base: [23.46, 44.09, 42.2], frq4: [66.98, 76.6, 71.38], b27: [19.56, 56.54, 52.58], fr27: [82.14, 85.09, 77.74], pear: [62.83, 66.73, 47.36], neso: [0.13, 18.55, 16.54] }, { star: 'neso', seen: ['frq4', 'fr27'] }],
  ['LIBERO-Plus', 'cameras, lighting, noise · 280', { ours: [29.64, 65.71, 63.93], base: [17.14, 34.64, 33.93], frq4: [71.43, 80.71, 75.36], b27: [18.57, 59.29, 55.0], fr27: [84.64, 85.71, 81.43], pear: [60.71, 63.93, 47.86], neso: [0.36, 17.86, 14.29] }, { star: 'neso' }],
  ['New simulators', 'official step limit · small: Settled'],
  ['RoboTwin 2.0', '50 tasks × 10 · 500', { ours: [35.8, NA, 28.8], base: [31.2, NA, 28.0], frq4: [40.8, NA, 40.8], b27: [35.2, NA, 35.2], fr27: [47.2, NA, 47.2], pear: [4.0, NA, 4.0], neso: [11.0, NA, 11.0] }, { one: true, settle: true, seen: ['frq4', 'fr27'] }],
  ['RoboLab', 'validation tasks · 120', { ours: [39.17, NA, 35.0], base: [23.33, NA, 12.5], frq4: [44.17, NA, 29.17], b27: [30.83, NA, 20.0], fr27: [50.83, NA, 34.17], pear: [19.17, NA, 10.0], neso: [17.5, NA, 6.67] }, { one: true, settle: true }],
  ['RoboDojo', 'all native tasks · 42', { ours: [11.9, NA, 11.9], base: [4.76, NA, 4.76], frq4: [9.52, NA, 9.52], b27: [4.76, NA, 4.76], fr27: [23.81, NA, 23.81], pear: [4.76, NA, 4.76], neso: [2.38, NA, 2.38] }, { one: true, settle: true, seen: ['frq4', 'fr27', 'pear'] }],
  ['New robot', 'zero-shot for every model · small: Settled'],
  ['G1-D digital twin', 'humanoid arm, tall bin · 40', { ours: [50, NA, 32.5], base: [0, NA, 0], frq4: [0, NA, 0], b27: [2.5, NA, 2.5], fr27: [0, NA, 0], pear: [0, NA, 0], neso: [0, NA, 0] }, { one: true, settle: true, note: { fr27: 'tipped the bin in all 40' } }],
  ['General', 'score, thinking on'],
  ['GSM8K', 'grade-school math', { ours: [97.57, NA, NA], base: [97.65, NA, NA], frq4: [97.04, NA, NA], b27: [97.42, NA, NA], fr27: [97.5, NA, NA], pear: [98.03, NA, NA], neso: [97.57, NA, NA] }, { one: true }],
  ['IFEval', 'instruction following', { ours: [83.73, NA, NA], base: [81.15, NA, NA], frq4: [75.79, NA, NA], b27: [90.94, NA, NA], fr27: [88.54, NA, NA], pear: [92.98, NA, NA], neso: [91.68, NA, NA] }, { one: true }],
  ['Average', '2 benchmarks', { ours: [90.65, NA, NA], base: [89.4, NA, NA], frq4: [86.42, NA, NA], b27: [94.18, NA, NA], fr27: [93.02, NA, NA], pear: [95.5, NA, NA], neso: [94.62, NA, NA] }, { one: true, avg: true }],
  ['Spatial understanding', 'score, thinking on'],
  ['BLINK', 'visual perception', { ours: [80.64, NA, NA], base: [80.69, NA, NA], frq4: [70.49, NA, NA], b27: [75.33, NA, NA], fr27: [72.54, NA, NA], pear: [75.28, NA, NA], neso: [74.75, NA, NA] }, { one: true }],
  ['CV-Bench 2D', '2D spatial relations', { ours: [86.23, NA, NA], base: [85.95, NA, NA], frq4: [85.12, NA, NA], b27: [84.98, NA, NA], fr27: [85.95, NA, NA], pear: [85.05, NA, NA], neso: [85.4, NA, NA] }, { one: true }],
  ['CV-Bench 3D', 'depth and distance', { ours: [97.33, NA, NA], base: [97.25, NA, NA], frq4: [95.25, NA, NA], b27: [95.58, NA, NA], fr27: [95.75, NA, NA], pear: [95.83, NA, NA], neso: [95.42, NA, NA] }, { one: true }],
  ['ERQA', 'embodied reasoning', { ours: [66.0, NA, NA], base: [67.75, NA, NA], frq4: [57.75, NA, NA], b27: [65.75, NA, NA], fr27: [62.0, NA, NA], pear: [65.25, NA, NA], neso: [63.5, NA, NA] }, { one: true }],
  ['EmbSpatial', 'embodied spatial', { ours: [83.52, NA, NA], base: [83.21, NA, NA], frq4: [82.72, NA, NA], b27: [83.82, NA, NA], fr27: [82.97, NA, NA], pear: [84.7, NA, NA], neso: [83.74, NA, NA] }, { one: true }],
  ['MMSI', 'multi-image spatial', { ours: [51.4, NA, NA], base: [51.6, NA, NA], frq4: [40.2, NA, NA], b27: [46.7, NA, NA], fr27: [43.2, NA, NA], pear: [47.6, NA, NA], neso: [48.4, NA, NA] }, { one: true }],
  ['MindCube', 'mental rotation and views', { ours: [81.9, NA, NA], base: [82.67, NA, NA], frq4: [60.67, NA, NA], b27: [75.81, NA, NA], fr27: [63.33, NA, NA], pear: [74.38, NA, NA], neso: [76.38, NA, NA] }, { one: true }],
  ['Average', '7 benchmarks', { ours: [78.15, NA, NA], base: [78.45, NA, NA], frq4: [70.31, NA, NA], b27: [75.42, NA, NA], fr27: [72.25, NA, NA], pear: [75.44, NA, NA], neso: [75.37, NA, NA] }, { one: true, avg: true }],
  ['Agent', 'score, thinking on'],
  ['ALFWorld Unseen', 'household text agent', { ours: [91.79, NA, NA], base: [92.54, NA, NA], frq4: [85.82, NA, NA], b27: [91.79, NA, NA], fr27: [72.39, NA, NA], pear: [91.04, NA, NA], neso: [92.54, NA, NA] }, { one: true }],
  ['BFCL-v4 Single-Turn', 'function calling', { ours: [78.4, NA, NA], base: [78.95, NA, NA], frq4: [80.52, NA, NA], b27: [82.1, NA, NA], fr27: [82.61, NA, NA], pear: [82.47, NA, NA], neso: [82.7, NA, NA] }, { one: true }],
  ['BFCL-v4 Multi-Turn', 'multi-turn function calling', { ours: [56.12, NA, NA], base: [53.25, NA, NA], frq4: [54.5, NA, NA], b27: [62.12, NA, NA], fr27: [64.5, NA, NA], pear: [62.5, NA, NA], neso: [60.75, NA, NA] }, { one: true }],
  ['WebShop-200', 'web shopping agent', { ours: [53.5, NA, NA], base: [47.5, NA, NA], frq4: [48.0, NA, NA], b27: [37.5, NA, NA], fr27: [39.0, NA, NA], pear: [33.0, NA, NA], neso: [33.0, NA, NA] }, { one: true }],
  ['τ²-bench', 'tool-using agent, 278 tasks', { ours: [85.97, NA, NA], base: [85.61, NA, NA], frq4: [75.54, NA, NA], b27: [85.25, NA, NA], fr27: [74.46, NA, NA], pear: [84.53, NA, NA], neso: [83.81, NA, NA] }, { one: true }],
  ['Average', '5 benchmarks', { ours: [73.16, NA, NA], base: [71.57, NA, NA], frq4: [68.88, NA, NA], b27: [71.75, NA, NA], fr27: [66.59, NA, NA], pear: [70.71, NA, NA], neso: [70.56, NA, NA] }, { one: true, avg: true }],
];
{
  const t = $('#mainTbl');
  let hd = `<colgroup><col style="width:156px">${MODELS.map(() => '<col style="width:40px"><col style="width:42px"><col style="width:56px">').join('')}</colgroup><thead>`;
  hd += `<tr class="tgrp"><th class="bm" rowspan="4">Benchmark</th>${GROUPS.map(([n, s, c], i) => `<th colspan="${c * 3}" class="g0 gp${i}">${n}<small>${s}</small></th>`).join('')}</tr>`;
  hd += `<tr class="mod">${MODELS.map(([k, n, s]) => `<th colspan="3" class="g0${k === 'ours' ? ' us' : ''}">${n}<small>${s}</small></th>`).join('')}</tr>`;
  hd += `<tr class="trn">${MODELS.map(([k, , , t]) => `<th colspan="3" class="g0${k === 'ours' ? ' us' : ''}"><span>trained on</span>${t}</th>`).join('')}</tr>`;
  hd += '<tr class="cols">' + MODELS.map(([k]) => ['1×', '10×', 'Settled'].map((h, j) => `<th class="${j ? '' : 'g0'}${k === 'ours' ? ' us' : ''}">${h}</th>`).join('')).join('') + '</tr></thead>';
  // general, spatial and agent rows fold into their averages until asked for
  const DET = new Set(['General', 'Spatial understanding', 'Agent']);
  let bd = '<tbody>', sec = '';
  for (const r of MAIN) {
    if (r.length <= 2 && typeof r[1] !== 'object') {
      sec = r[0];
      bd += `<tr class="sect"><td colspan="${1 + MODELS.length * 3}"><span class="sl">${esc(r[0])}${r[1] ? `<small>${esc(r[1])}</small>` : ''}${sec === 'General' ? '<button type="button" class="tbl-more" aria-expanded="false">Show all 14 benchmarks</button>' : ''}</span></td></tr>`;
      continue;
    }
    const [name, sub, v, opts = {}] = r;
    const seen = new Set(opts.seen || []);
    bd += `<tr class="${opts.one ? 'one' : ''}${opts.avg ? ' avg' : ''}${DET.has(sec) && !opts.avg ? ' det' : ''}"><td>${esc(name)}<small>${esc(sub)}</small></td>`;
    if (opts.one) {
      for (const [k] of MODELS) {
        const x = v[k]?.[0], y = v[k]?.[2], note = opts.note?.[k], cls = ['g0', 'm1', k === 'ours' ? 'us' : '', seen.has(k) ? 'seen' : ''];
        if (typeof x === 'number') bd += `<td colspan="3" class="${cls.join(' ')}"><span>${x.toFixed(1)}</span>${opts.settle && typeof y === 'number' ? `<small>${y.toFixed(1)}</small>` : ''}${note ? `<em>${esc(note)}</em>` : ''}${seen.has(k) ? '<i class="tsn">trained on it</i>' : ''}</td>`;
        else bd += `<td colspan="3" class="${cls.join(' ')} na">not run</td>`;
      }
      bd += '</tr>'; continue;
    }
    for (const [k] of MODELS) for (let j = 0; j < 3; j++) {
      const x = v[k]?.[j], cls = [j ? '' : 'g0', k === 'ours' ? 'us' : '', seen.has(k) ? 'seen' : ''];
      if (typeof x === 'number') bd += `<td class="${cls.join(' ')}">${x.toFixed(1)}${j === 0 && opts.star === k ? '<sup>*</sup>' : ''}${j === 2 && typeof v[k][1] === 'number' ? `<small class="dl">−${(v[k][1] - x).toFixed(1)}</small>` : ''}</td>`;
      else bd += `<td class="${cls.join(' ')} na">${x === NA ? '·' : '—'}</td>`;
    }
    bd += '</tr>';
  }
  t.innerHTML = hd + bd + '</tbody>';
  t.classList.add('fold');
  const more = t.querySelector('.tbl-more');
  if (more) more.addEventListener('click', () => {
    const open = t.classList.toggle('fold') === false;
    more.textContent = open ? 'Show averages only' : 'Show all 14 benchmarks';
    more.setAttribute('aria-expanded', String(open));
  });
}

/* ---------- opening: miss, rethink, fix, done ---------- */
document.getElementById('reflect') && fetch('data/reflect_stack.json').then(r => r.json()).then(R => {
  const B = R.beats, trace = $('#rTrace'), bar = $('#rBar'), layers = [$('#rA'), $('#rB')], sec = $('#reflect');
  const DUR = [4600, 9000, 6200, 5200];
  const MARK = { miss: ['the fingers closed fully', 'bad'], fix: ['the fingers stopped before closing fully', 'good'] };
  const fmtArgs = a => Object.entries(a).map(([k, v]) => `${k}=${Array.isArray(v) ? '[' + v.join(', ') + ']' : typeof v === 'string' && v.length > 40 ? '"' + v.slice(0, 40) + '…"' : v}`).join(', ');
  const rc = (b, it) => {
    let x = esc(it.receipt.slice(0, 180));
    const m = MARK[b.key];
    if (m && x.includes(m[0])) x = x.replace(m[0], `<mark class="hl ${m[1]}">${m[0]}</mark>`);
    return x;
  };
  const PLAIN = {
    miss: 'Grabs air: the fingers close all the way.',
    rethink: 'Works out why: its fingers were above the top of the block.',
    fix: 'Aims 1.8 cm lower and closes again: the fingers stop on the block.',
    done: 'Stacks the red block on the green one and ends the run.',
  };
  trace.innerHTML = B.map((b, i) => `<li class="b-${b.key}" data-i="${i}"><div class="rl"><span class="n">${i + 1}</span><b>${PLAIN[b.key] || b.label}</b><span class="tn">turn ${b.turns}</span></div>${b.items.map(it => it.kind === 'think'
    ? `<div class="rit"><span class="chip t">thinks</span><p data-full="${esc(it.text)}">${it.mark ? `<mark class="hl">${esc(it.text)}</mark>` : esc(it.text)}</p></div>`
    : `<div class="rit"><span class="chip c">calls</span><code>${esc(it.tool)}(${esc(fmtArgs(it.args))})</code></div><div class="rit"><span class="chip r">receipt</span><code><span class="st">${esc(it.status)}</span>${rc(b, it)}</code></div>`).join('')}</li>`).join('');
  bar.innerHTML = B.map((b, i) => `<button data-i="${i}" aria-label="Step ${i + 1}: ${b.label}"><span class="tr"><i></i></span>${i + 1} · ${b.label}</button>`).join('');
  $('#rNote').innerHTML = `${esc(R.title)} · ${esc(R.robot)} · ${R.turns_total} turns, ${Math.round(R.seconds / 60)} min, ended by the model. Quotes verbatim; side view drawn from the receipts. <details><summary>Instruction given to the model</summary>${esc(R.instruction)}</details>`;
  const lis = [...trace.children], fills = [...bar.querySelectorAll('i')], btns = [...bar.children];
  B.forEach(b => { const im = new Image(); im.src = b.main; });
  let cur = -1, t0 = 0, paused = false, held = 0, front = 0, typing = 0;
  function type(li) {
    cancelAnimationFrame(typing);
    const ps = [...li.querySelectorAll('p[data-full]')];
    li.querySelectorAll('mark.hl').forEach(m => m.classList.remove('on'));
    if (reduce) { li.querySelectorAll('mark.hl').forEach(m => m.classList.add('on')); return; }
    const targets = ps.map(p => p.querySelector('mark') || p), texts = ps.map(p => p.dataset.full);
    targets.forEach(t => (t.textContent = ''));
    const cps = 70, start = performance.now(), offs = []; let acc = 250;
    texts.forEach(tx => { offs.push(acc); acc += tx.length / cps * 1000 + 350; });
    const recMarks = [...li.querySelectorAll('code mark.hl')];
    setTimeout(() => recMarks.forEach(m => m.classList.add('on')), 700);
    const step = now => {
      let more = false;
      targets.forEach((t, k) => {
        const n = Math.max(0, Math.min(texts[k].length, Math.floor((now - start - offs[k]) / 1000 * cps)));
        if (n < texts[k].length) more = true;
        const done = n === texts[k].length, was = t.dataset.n | 0;
        if (n !== was || !t.dataset.n) {
          t.dataset.n = n;
          t.innerHTML = esc(texts[k].slice(0, n)) + (n > 0 && !done ? '<span class="cursor"></span>' : '');
          if (done && t.tagName === 'MARK') setTimeout(() => t.classList.add('on'), 120);
        }
      });
      if (more) typing = requestAnimationFrame(step);
    };
    targets.forEach(t => delete t.dataset.n);
    typing = requestAnimationFrame(step);
  }
  const dia = $('#rDia'), hand = $('#rHand'), finL = $('#rFL'), finR = $('#rFR');
  let diaT = [];
  const Y = z => 180 - z * 20, GAP = { open: 80, shut: 8, block: 36 };
  const pose = (z, g) => {
    hand.style.transform = `translate(0px, ${Y(z)}px)`;
    finL.style.transform = `translate(${240 - GAP[g]}px, 0px)`; finR.style.transform = `translate(${240 + GAP[g]}px, 0px)`;
    dia.dataset.grip = g;
  };
  const later = (ms, f) => diaT.push(setTimeout(f, reduce ? 0 : ms));
  function diagram(key) {
    diaT.forEach(clearTimeout); diaT = [];
    dia.dataset.beat = key;
    if (key === 'miss') { pose(4.6, 'open'); later(700, () => pose(4.6, 'shut')); }
    else if (key === 'rethink') pose(4.6, 'open');
    else if (key === 'fix') { pose(4.6, 'open'); later(500, () => pose(2.8, 'open')); later(1600, () => pose(2.8, 'block')); }
    else pose(2.8, 'block');
  }
  function go(i) {
    cur = (i + B.length) % B.length; t0 = performance.now(); held = 0;
    const b = B[cur];
    diagram(b.key);
    lis.forEach((li, k) => { li.classList.toggle('is-now', k === cur); li.classList.toggle('is-past', k < cur); });
    btns.forEach((x, k) => x.classList.toggle('on', k === cur));
    fills.forEach((f, k) => (f.style.width = k < cur ? '100%' : '0%'));
    const back = layers[1 - front];
    back.onload = () => { back.classList.add('show'); layers[front].classList.remove('show'); front = 1 - front; };
    back.src = b.main; back.alt = b.tag;
    const ins = $('#rInset');
    if (b.inset) { ins.src = b.inset; ins.classList.remove('off'); } else ins.classList.add('off');
    const tag = $('#rTag'); tag.textContent = b.tag; tag.classList.add('pop'); setTimeout(() => tag.classList.remove('pop'), 300);
    $('#rCam').textContent = b.cam || 'wrist camera, as the model sees it';
    type(lis[cur]);
  }
  let rRaf = 0;
  const tick = now => {
    rRaf = 0;
    if (paused || reduce) return;
    const p = (now - t0) / DUR[cur];
    fills[cur].style.width = Math.min(100, p * 100) + '%';
    if (p >= 1) go(cur + 1);
    rRaf = requestAnimationFrame(tick);
  };
  const pause = on => {
    if (on && !paused) held = performance.now() - t0;
    if (!on && paused) t0 = performance.now() - held;
    paused = on;
    if (!on && !rRaf && !reduce) rRaf = requestAnimationFrame(tick);
  };
  sec.addEventListener('pointerenter', () => pause(true));
  sec.addEventListener('pointerleave', () => pause(false));
  bar.addEventListener('click', e => { const b = e.target.closest('button'); if (b) go(+b.dataset.i); });
  trace.addEventListener('click', e => { const li = e.target.closest('li'); if (li && +li.dataset.i !== cur) go(+li.dataset.i); });
  if ('IntersectionObserver' in window) new IntersectionObserver(es => es.forEach(e => { if (!sec.matches(':hover')) pause(!e.isIntersecting); }), { threshold: 0.25 }).observe(sec);
  paused = true; go(0);
}).catch(() => { $('#rNote').textContent = 'The run data could not be loaded.'; });

/* ---------- hands-off: same task, two endings, and the LIBERO funnel ---------- */
{
  const FUN = [  // LIBERO-2000: native, settled-10, hands-off (site_data/numbers.json); hands-off = release-settle rule, only Fast-RUA replayed so far, others omitted (2 bars)
    ['Simple-RUA', '10× steps', [70.4, 68.1], 'us'], ['Qwen4-35B-A3B', '10× steps', [47.45, 45.55]],
    ['Fast-RUA · Qwen4 SFT', '10× steps', [81.55, 76.15, 77.75]], ['Fast-RUA · 27B RL', '10× steps', [89.65, 83.4, 87.0]],
    ['PEAR', '10× steps', [74.75, 53.8]], ['Neso', '10× steps', [22.55, 19.8]],
  ];
  if ($('#hCards')) $('#hCards').innerHTML = FUN.map(([n, sub, v, c]) => `<div class="hc ${c || ''}"><b>${n}</b><small>${sub}</small><div class="hb">${v.map((x, j) => `<div class="col b${j}"><span>${x.toFixed(1)}</span><i style="--h:${x}%;--d:${j * 380}ms"></i></div>`).join('')}</div></div>`).join('');
  if ($('#hCards')) whenShown($('#hoff'), () => requestAnimationFrame(() => requestAnimationFrame(() => $('#hCards').classList.add('go'))));

  // flagged successes that fail the Settled check, from the main table's LIBERO row (10x vs Settled)
  if ($('#hLost')) {
    const lib = MAIN.find(r => r[0] === 'LIBERO')[2];
    const who = [['ours', 'Simple-RUA'], ['frq4', 'Fast-RUA'], ['fr27', 'Fast-RUA 27B'], ['neso', 'Neso'], ['pear', 'PEAR']];
    const L = who.map(([k, n]) => [k, n, 100 * (lib[k][1] - lib[k][2]) / lib[k][1]]), top = Math.max(...L.map(x => x[2]));
    $('#hLost').innerHTML = `<div class="hlk">Flagged successes that fail the check <small>LIBERO, 2,000 episodes, 10× steps</small></div><div class="hlr">${
      L.map(([k, n, v]) => `<div class="hli${k === 'ours' ? ' us' : ''}"><span class="hln">${n}</span><b>${v.toFixed(0)}%</b><i style="--w:${(v / top).toFixed(3)}"></i></div>`).join('')}</div>`;
  }

  fetch('data/hoff_release.json').then(r => r.json()).then(H => {
    const M = H.marks, mx = $('#hMx');
    const tile = (a, v) => `<div class="ht ${a}"><video muted playsinline preload="none" poster="${reduce ? v.end : v.poster}"${reduce ? '' : ` data-src="${v.video}"`}></video><span class="hag">${esc(v.agent)}</span><span class="hst"></span></div>`;
    const note = c => c.ours.same_scene ? 'Same starting scene for both.' : 'Simple-RUA: same task, another starting scene.';
    mx.innerHTML = H.cases.map(c => `<div class="hcase"><div class="hct"><small>${esc(c.suite)}</small>${esc(c.task)}</div><div class="hpair">${tile('fr', c.fr)}${tile('ours', c.ours)}</div><p class="hsame">${note(c)}</p></div>`).join('');
    const PH = ['last moves', 'success flag', 'let go', '10 still steps', 'result'];
    // wall clock -> clip time: slow down around the flag, freeze on it, hold the result
    const PCS = [[0, M.flag, 1.9, 0], [M.flag, M.flag, 2.2, 1], [M.flag, M.open, 1.8, 1], [M.open, M.still, 2.2, 2], [M.still, M.after, 1.6, 3], [M.after, M.dur, 3.0, 4], [M.dur, M.dur, 1.8, 4]];
    const W = PCS.reduce((a, p) => a + p[2], 0);
    const piece = w => { let a = 0; for (const p of PCS) { if (w < a + p[2]) return [p, w - a]; a += p[2]; } return [PCS.at(-1), PCS.at(-1)[2]]; };
    const clipAt = w => { const [p, d] = piece(w); return p[0] + (p[1] - p[0]) * d / p[2]; };
    const rateAt = w => { const [p] = piece(w); return (p[1] - p[0]) / p[2]; };
    const phW = PH.map((_, k) => PCS.filter(p => p[3] === k).reduce((a, p) => a + p[2], 0));
    $('#hSeg').innerHTML = PH.map((l, k) => `<span style="flex:${phW[k]}">${l}</span>`).join('');
    const status = (a, v, ph) => a === 'fr'
      ? [['', ''], ['flag', 'simulator: success · episode ends'], ['over', v.held ? 'we open the gripper' : 'hand already open'], ['still', '10 still steps'], ['bad', `✗ ${v.what}`]][ph]
      : [['', ''], ['flag', 'simulator: success'], ['go', 'keeps going: lets go'], ['still', '10 still steps'], ['ok', '✓ let go · goal holds']][ph];
    const cells = H.cases.flatMap((c, i) => ['fr', 'ours'].map(a => {
      const el = mx.children[i].querySelector(`.ht.${a}`);
      return { a, v: c[a], el, vid: el.querySelector('video'), chip: el.querySelector('.hst') };
    }));
    const segs = [...$$('#hSeg span')];
    let w = reduce ? W : 0, t = reduce ? M.dur : 0, last = 0, playing = !reduce, inView = false, cur = -1;
    const phase = x => piece(x)[0][3];
    const paint = () => {
      t = clipAt(w); const ph = phase(w);
      $('#hPh').style.left = `${Math.min(100, w / W * 100)}%`;
      mx.classList.toggle('flagnow', piece(w)[0] === PCS[1]);
      if (ph === cur) return; cur = ph;
      cells.forEach(({ a, v, el, chip }) => {
        const [k, txt] = status(a, v, ph);
        chip.className = `hst ${k}${txt ? ' on' : ''}`; if (txt) chip.textContent = txt;
        el.classList.toggle('fail', a === 'fr' && ph === 4);
        el.classList.toggle('pass', a === 'ours' && ph === 4);
      });
      segs.forEach((s, k) => s.classList.toggle('on', k === ph));
    };
    const sync = hard => cells.forEach(({ vid: v }) => {
      if (reduce || v.readyState < 1 || v.seeking) return;
      const rate = rateAt(w), run = playing && inView && rate > 0;
      if (run && Math.abs(v.playbackRate - rate) > .01) v.playbackRate = rate;
      if (run && v.paused && t < M.dur - .05) v.play().catch(() => {});
      if (!run && !v.paused) v.pause();
      const want = Math.min(t, M.dur - .02);
      if (Math.abs(v.currentTime - want) > (hard || !run ? .04 : .25)) v.currentTime = want;
    });
    let hRaf = 0;
    const tick = now => {
      hRaf = 0;
      const dt = last ? Math.min(.1, (now - last) / 1000) : 0; last = now;
      if (playing && inView) { w += dt; if (w >= W) w = 0; }
      paint(); sync(false);
      if (playing && inView) hRaf = requestAnimationFrame(tick);
    };
    const kick = () => { if (!hRaf) { last = 0; hRaf = requestAnimationFrame(tick); } };
    const btn = $('#hPlay');
    const setPlay = p => { playing = p; btn.textContent = p ? 'Pause' : 'Play'; sync(true); if (p) kick(); };
    btn.hidden = reduce;
    btn.addEventListener('click', () => setPlay(!playing));
    const seek = e => { const r = $('#hTl').getBoundingClientRect(); w = Math.max(0, Math.min(W - .01, (e.clientX - r.left) / r.width * W)); setPlay(false); paint(); };
    $('#hTl').addEventListener('pointerdown', e => { seek(e); $('#hTl').setPointerCapture(e.pointerId); });
    $('#hTl').addEventListener('pointermove', e => { if (e.buttons) seek(e); });
    $('#hTl').addEventListener('keydown', e => {
      const d = e.key === 'ArrowRight' ? .25 : e.key === 'ArrowLeft' ? -.25 : 0; if (!d) return;
      e.preventDefault(); w = Math.max(0, Math.min(W - .01, w + d * 1.6)); setPlay(false); paint();
    });
    const fetchVids = () => cells.forEach(({ vid: v }) => { if (v.dataset.src && !v.getAttribute('src')) { v.preload = 'auto'; v.src = v.dataset.src; } });
    if ('IntersectionObserver' in window) {
      new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) fetchVids(); }), { rootMargin: '600px 0px' }).observe(mx);
      new IntersectionObserver(es => es.forEach(e => { inView = e.isIntersecting; if (inView) kick(); else sync(true); }), { threshold: 0.2 }).observe(mx);
    } else { inView = true; fetchVids(); }
    cells.forEach(({ vid: v }) => v.addEventListener('loadedmetadata', () => sync(true)));
    paint(); kick();
  });
}

/* ---------- why simple: many bodies, one hand, one line ---------- */
{
  const J = (pts) => pts.map(p => `<circle class="jt" cx="${p[0]}" cy="${p[1]}" r="6"/>`).join('');
  const L = (pts) => `<polyline class="lk" points="${pts.map(p => p.join(',')).join(' ')}"/>`;
  const E = (x, y) => `<g class="ee"><circle class="eering" cx="${x}" cy="${y}" r="13"/><circle class="eedot" cx="${x}" cy="${y}" r="5.5"/></g><path class="eeline" d="M${x},${y} C${x + 40},${y} 330,145 358,145"/>`;
  const arm1 = [[95, 232], [95, 168], [178, 118], [248, 158], [258, 196]];
  const armL = [[166, 218], [130, 160], [82, 150], [70, 188]], armR = [[196, 218], [232, 160], [280, 150], [292, 188]];
  const BODY = [
    ['Franka arm · LIBERO', 'trained here', `<line class="gd" x1="30" y1="262" x2="330" y2="262"/><rect class="bs" x="70" y="232" width="50" height="30" rx="4"/>${L(arm1)}${J(arm1.slice(0, -1))}${E(258, 206)}`],
    ['two arms · RoboTwin, RoboDojo', 'zero-shot · arm="left", "right" or "both"', `<line class="gd" x1="30" y1="262" x2="330" y2="262"/><rect class="bs" x="150" y="218" width="62" height="44" rx="6"/>${L(armL)}${L(armR)}${J(armL.slice(0, -1))}${J(armR.slice(0, -1))}${E(70, 198)}${E(292, 198)}`],
    ['Unitree G1-D humanoid', 'zero-shot · digital twin and real robot', `<circle class="bs" cx="170" cy="52" r="20"/><rect class="bs" x="140" y="78" width="60" height="96" rx="12"/><line class="lk" x1="156" y1="174" x2="150" y2="268"/><line class="lk" x1="184" y1="174" x2="190" y2="268"/>${L([[142, 92], [118, 148], [124, 200]])}${L([[198, 92], [244, 128], [292, 134]])}${J([[198, 92], [244, 128]])}${E(298, 134)}`],
  ];
  const bsvg = $('#bodies');
  bsvg.innerHTML = BODY.map((b, k) => `<g class="body${k ? '' : ' on'}">${b[2]}</g>`).join('');
  const eef = $('#eefSvg');
  eef.innerHTML = `<circle class="halo2" cx="110" cy="104" r="62"/>
    <path class="ax x" d="M110,104 L176,104"/><path class="ax y" d="M110,104 L66,140"/><path class="ax z" d="M110,104 L110,34"/>
    <text class="axl" x="182" y="108">x</text><text class="axl" x="56" y="152">y</text><text class="axl" x="104" y="26">z</text>
    <g class="grip"><rect x="86" y="96" width="48" height="16" rx="4"/><rect class="fl" x="88" y="112" width="9" height="34" rx="3"/><rect class="fr" x="123" y="112" width="9" height="34" rx="3"/></g>
    `;
  const EX = [
    ['move_to(path=line, rpy_deg=[0, 40, 0], xyz_cm=[45, 16.8, 2.8])', 'DONE: moved 2.3 of 2.9 cm in a straight line.', 'G1-D, stacking, turn 61'],
    ['gripper(action=close)', 'DONE: closed from 8.0 to 2.8 cm; the fingers stopped before closing fully (opening=0.35).', 'G1-D, stacking, turn 62'],
    ['move_by(compliant=true, delta_xyz_cm=[15, 0, 0])', 'DONE: dragged 14.6 of 15.0 cm along an arc of radius 18.8 cm …', 'G1-D, drawer, turn 69'],
  ];
  const bodies = [...bsvg.querySelectorAll('.body')];
  let k = 0, e = 0, live = false, tm = 0, typing = 0;
  const typeLine = () => {
    cancelAnimationFrame(typing);
    const [a, b, src] = EX[e], t0 = performance.now(), cps = 48, ia = $('#olIn'), ob = $('#olOut');
    $('#olSrc').textContent = src;
    const step = now => {
      const n = reduce ? 1e9 : Math.floor((now - t0) / 1000 * cps);
      ia.textContent = a.slice(0, n); ob.textContent = n > a.length + 12 ? b.slice(0, n - a.length - 12) : '';
      ob.classList.toggle('on', n > a.length + 12);
      if (n < a.length + 12 + b.length) typing = requestAnimationFrame(step);
    };
    typing = requestAnimationFrame(step);
  };
  const showBody = () => {
    bodies.forEach((g, j) => g.classList.toggle('on', j === k));
    $('#bName').innerHTML = `<b>${esc(BODY[k][0])}</b><span>${esc(BODY[k][1])}</span>`;
  };
  const tick = () => { if (!live) return; k = (k + 1) % BODY.length; showBody(); if (k === 0) { e = (e + 1) % EX.length; typeLine(); } tm = setTimeout(tick, 2600); };
  showBody(); typeLine();
  whenShown($('#handFig'), () => $('#nots').classList.add('go'));
  if ('IntersectionObserver' in window && !reduce) new IntersectionObserver(es => es.forEach(en => {
    clearTimeout(tm); live = en.isIntersecting; if (live) tm = setTimeout(tick, 2600);
  }), { threshold: 0.3 }).observe($('#handFig'));
}

/* ---------- video wall: one success per benchmark ---------- */
{
  const CLIPS = [
    ['wall/real_write', 'Real G1-D', "Hold a marker and write the word 'CVMI' on the whiteboard", 'r', '20–80× time-lapse'],
    ['wall/real_drawer', 'Real G1-D', 'Open the bottom drawer, put the green block inside, push it closed', 'r', '48× time-lapse'],
    ['wall/real_stack', 'Real G1-D', 'Put the blue block on the plate, then stack the red block on it', 'r', '20× time-lapse'],
    ['wall/real_bins', 'Real G1-D', 'Drop the light-blue and green blocks into the matching bins', 'r', '25× time-lapse'],
    ['wall/twin_write', 'G1-D real-to-sim', "Write the word 'CVMI' on the whiteboard", 'w'],
    ['wall/twin_bins', 'G1-D real-to-sim', 'Sort the blocks into the tall bins without tipping any', 'w'],
    ['clips/robotwin_win_2', 'RoboTwin 2.0 · two arms', 'Using both arms, put the burger and the fries on the tray', 'z'],
    ['clips/robotwin_win_1', 'RoboTwin 2.0', 'Place the empty cup on the coaster', 'z'],
    ['wall/rd_equation', 'RoboDojo · two arms', 'Complete the equation by selecting the correct missing number or operator and placing it on the pad, then reset the robot arm.', 'z'],
    ['wall/rd_stack', 'RoboDojo · two arms', 'Stack the blocks from bottom to top in the order of blue, yellow, and orange, then reset the robot arm.', 'z'],
    ['clips/libero_10_win_2', 'LIBERO-Long', 'Put the black bowl in the bottom drawer of the cabinet and close it', 't'],
    ['clips/libero_10_win_1', 'LIBERO-Long', 'Put both the alphabet soup and the cream cheese box in the basket', 't'],
  ];
  const g = $('#vGrid');
  g.innerHTML = CLIPS.map(([f, b, ins, k, tl], i) => `<div class="vt ${k}" style="--d:${i * 60}ms" title="${esc(ins)}">
      <video muted playsinline loop preload="none" poster="media/${f}.jpg" data-src="media/${f}.mp4"></video>${tl ? `<span class="vtl">${tl.replace(' time-lapse', '<i> time-lapse</i>')}</span>` : ''}
      <div class="vl"><b>${esc(b)}</b></div></div>`).join('');
  const vids = [...g.querySelectorAll('video')];
  vids.forEach(v => {
    const cut = +v.dataset.cut;
    if (cut) v.addEventListener('timeupdate', () => { if (v.currentTime > cut) v.currentTime = 0; });
  });
  const play = (v, on) => {
    if (on) { if (!v.getAttribute('src')) v.src = v.dataset.src; v.play().catch(() => {}); } else v.pause();
  };
  if (!reduce && 'IntersectionObserver' in window) {
    const io = new IntersectionObserver(es => es.forEach(e => play(e.target.querySelector('video'), e.isIntersecting)), { threshold: 0.15 });
    g.querySelectorAll('.vt').forEach(t => io.observe(t));
  }
  g.addEventListener('mouseover', e => { const t = e.target.closest('.vt'); if (t) g.querySelectorAll('.vt').forEach(x => x.classList.toggle('dim', x !== t)); });
  g.addEventListener('mouseleave', () => g.querySelectorAll('.vt').forEach(x => x.classList.remove('dim')));
}

/* ---------- head to head: same real-robot tasks, synced videos ---------- */
{
  const wrap = $('#cmpWrap');
  const TASKS = [['drawer', 'Drawer', 'data/cmp_drawer.json'], ['stack', 'Stacking', 'data/cmp_stack.json'], ['bins', 'Two bins', 'data/cmp_2bins.json']];
  Promise.all(TASKS.map(([, , f]) => fetch(f).then(r => r.ok ? r.json() : null).catch(() => null))).then(L => {
    const TS = TASKS.map(([k, n], i) => ({ k, n, D: L[i] })).filter(x => x.D);
    if (!TS.length) return;
    wrap.hidden = false;
    // scoreboard: real-robot tasks finished (these uncut runs) + G1-D digital twin trials (main table)
    const TWIN = { ours: '20/40', fr27: '0/40', pear: '0/40' };
    const agents = TS[0].D.runs.map(r => ({ key: r.key, name: r.name, sub: r.sub }));
    $('#cmpScore').innerHTML = agents.map(g => {
      const won = TS.filter(x => (x.D.runs.find(r => r.key === g.key) || {}).ok).length;
      return `<div class="csb ${g.key === 'ours' ? 'us' : ''}"><b class="csn">${esc(g.name)}</b>
        <div class="csv"><span><em>${won}/${TS.length}</em><small>real-robot tasks done</small></span><span><em>${TWIN[g.key] || '—'}</em><small>digital-twin trials</small></span></div></div>`;
    }).join('');
    const G = { look: 'var(--look)', move: 'var(--act)', grip: 'var(--act)', stop: 'var(--end)' };
    $('#cmpTabs').innerHTML = TS.map((x, i) => `<button role="tab" class="${i ? '' : 'on'}" data-k="${x.k}"><b>${esc(x.n)}</b><small>${x.D.runs.map(r => `<i class="${r.ok ? 'ok' : 'no'}" title="${esc(r.name)}">${r.ok ? '✓' : '✗'}</i>`).join('')}</small></button>`).join('');
    let D, T, vi = 0, cols = [], els = [], t = 0, rate = 16, playing = false, last = 0, raf = 0, seen = false, near = false;
    const warm = () => {
      D.runs.forEach(r => Object.values(r.views).forEach(m => (m.frames || []).forEach(([, src]) => { const im = new Image(); im.src = src; })));
      els.forEach(el => { if (el && el.tagName === 'VIDEO') el.preload = 'auto'; });
    };
    const view = () => D.views[Math.min(vi, D.views.length - 1)];
    const media = (r, v) => {
      const m = r.views[v];
      return m.frames ? `<img class="ccimg" alt="" src="${m.frames[0][1]}">` : `<video muted playsinline preload="${near ? 'auto' : 'none'}" poster="${m.poster}" src="${m.video}"></video>`;
    };
    const paint = () => {
      const [v, , ar] = view();
      $('#cmpGrid').style.setProperty('--ar', ar || '4/3');
      $('#cmpGrid').innerHTML = D.runs.map((r, i) => `<div class="cc ${r.key === 'ours' ? 'us' : ''}" data-i="${i}">
        <div class="cch"><b>${esc(r.name)}</b><small>${esc(r.sub)}</small></div>
        <div class="ccv">${media(r, v)}<span class="ccl">${esc(r.views[v].label)}</span>
          <div class="ccres ${r.ok ? 'ok' : 'no'}"><b>${r.ok ? '✓' : '✗'} ${esc(r.result)}</b><small>${esc(r.stat)}</small></div></div>
        <div class="cct" style="--w:${(r.dur / T * 100).toFixed(2)}%">${r.turns.map(tn => `<i class="${tn.bad ? 'bad' : ''}" style="left:${(tn.t0 / T * 100).toFixed(2)}%;background:${G[tn.group] || 'var(--faint)'}" title="Turn ${tn.n} · ${esc(tn.tool)}"></i>`).join('')}<u></u><span class="end ${r.dur / T > 0.85 ? 'in' : ''}" style="left:${(r.dur / T * 100).toFixed(2)}%">${mmss(r.dur)}</span></div>
        <ol class="ccq">${(r.quotes || []).map(q => `<li data-t="${q.t}" class="${q.kind || ''}"><span>${q.kind === 'sum' ? `Turns ${q.n} · summary of the log` : `Turn ${q.n}${q.kind === 'log' ? ' · from the log, no thinking' : ''}`}</span>${esc(q.text)}</li>`).join('')}</ol>
      </div>`).join('');
      cols = [...$$('#cmpGrid .cc')];
      els = cols.map(c => c.querySelector('video, img.ccimg'));
      $$('#cmpGrid .cct').forEach(tr => tr.addEventListener('click', e => {
        const q = tr.getBoundingClientRect(); t = Math.max(0, Math.min(T, (e.clientX - q.left) / q.width * T)); draw();
      }));
    };
    const draw = () => {
      $('#cmpClock').textContent = mmss(t);
      const v = view()[0];
      D.runs.forEach((r, i) => {
        const c = cols[i], done = t >= r.dur, m = r.views[v], el = els[i], rt = Math.min(t, r.dur);
        c.querySelector('.cct u').style.left = (rt / T * 100).toFixed(2) + '%';
        c.classList.toggle('done', done);
        const qs = [...c.querySelectorAll('.ccq li')]; let lastOn = -1;
        qs.forEach((li, k) => { const on = t >= +li.dataset.t; li.classList.toggle('on', on); if (on) lastOn = k; });
        qs.forEach((li, k) => li.classList.toggle('last', k === Math.max(0, lastOn)));
        if (m.frames) {
          let k = 0; m.frames.forEach(([t0], j) => { if (t0 <= rt) k = j; });
          const src = m.frames[k][1]; if (el.getAttribute('src') !== src) el.setAttribute('src', src);
          return;
        }
        const sp = m.speed || 1, end = isFinite(el.duration) && el.duration > 0 ? el.duration - 0.05 : Infinity;
        const want = Math.min(end, Math.max(0, (rt + (m.offset || 0)) / sp));   // speed: the clip is already sp× faster than the robot; hold the last frame if the log runs past the clip
        if (el.seeking) return;
        if (!playing || done || want >= end) { if (!el.paused) el.pause(); if (Math.abs(el.currentTime - want) > 0.3 / sp) el.currentTime = want; return; }
        if (el.playbackRate !== rate / sp) el.playbackRate = rate / sp;
        if (Math.abs(el.currentTime - want) > Math.max(0.8, rate * 0.5) / sp) el.currentTime = want;
        if (el.paused) el.play().catch(() => {});
      });
    };
    const loop = now => {
      if (!playing) return;
      t += Math.min(0.1, (now - last) / 1000) * rate; last = now;
      if (t >= T) { t = T; playing = false; $('#cmpSpeed .play').textContent = '↺ Replay'; }
      draw(); if (playing) raf = requestAnimationFrame(loop);
    };
    const start = () => { if (t >= T) t = 0; playing = true; last = performance.now(); $('#cmpSpeed .play').textContent = '❚❚ Pause'; raf = requestAnimationFrame(loop); };
    const stop = () => { playing = false; cancelAnimationFrame(raf); $('#cmpSpeed .play').textContent = '▶ Play all'; draw(); };
    const load = x => {
      D = x.D; T = Math.max(...D.runs.map(r => r.dur)); t = 0;
      $('#cmpTask').innerHTML = `<b>Task</b> ${esc(D.task)}`;
      $('#cmpCap').textContent = D.caption || '';
      $('#cmpViews').innerHTML = D.views.map(([k, n], i) => `<button class="${i === Math.min(vi, D.views.length - 1) ? 'on' : ''}" data-vi="${i}">${esc(n)}</button>`).join('');
      paint(); draw(); if (near) warm();
    };
    $('#cmpSpeed').insertAdjacentHTML('afterbegin', '<span class="cmpview" id="cmpViews"></span>');
    $('#cmpTabs').addEventListener('click', e => {
      const b = e.target.closest('button'); if (!b || b.classList.contains('on')) return;
      $$('#cmpTabs button').forEach(x => x.classList.toggle('on', x === b));
      const was = playing; stop(); load(TS.find(x => x.k === b.dataset.k)); if (was || seen) start();
    });
    $('#cmpSpeed').addEventListener('click', e => {
      const b = e.target.closest('button'); if (!b) return;
      if (b.dataset.vi) { if (+b.dataset.vi === vi) return; vi = +b.dataset.vi; $$('#cmpViews button').forEach(x => x.classList.toggle('on', x === b)); paint(); draw(); return; }
      if (b.classList.contains('play')) { playing ? stop() : start(); return; }
      rate = +b.dataset.r; $$('#cmpSpeed button[data-r]').forEach(x => x.classList.toggle('on', x === b));
    });
    load(TS[0]);
    if ('IntersectionObserver' in window) new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting && !near) { near = true; warm(); } }), { rootMargin: '800px 0px' }).observe($('#cmpFig'));
    else { near = true; warm(); }
    if (!reduce && 'IntersectionObserver' in window) new IntersectionObserver(es => es.forEach(e => {
      if (e.isIntersecting && !playing && t === 0) { seen = true; start(); } else if (!e.isIntersecting && playing) stop();
    }), { threshold: 0.4 }).observe($('#cmpFig'));
  });
}

/* ---------- side rail: sections + scroll spy ---------- */
{
  const rail = $('#rail');
  const SECS = [['real', 'Real robot'], ['thinkless', 'Thinks less'], ['cost', 'Cost'], ['how', 'RU-Harness &amp; RUPO'], ['case', 'Self-correction'], ['results', 'Results'], ['ablation', 'Ablations'], ['cite', 'Cite']]
    .filter(([id]) => document.getElementById(id));
  rail.insertAdjacentHTML('beforeend', SECS.map(([id, n], k) => `<a href="#${id}" data-id="${id}"><i>${String(k + 1).padStart(2, '0')}</i>${n}<span class="pg"></span></a>`).join(''));
  const links = [...rail.querySelectorAll('a')], ind = rail.querySelector('.ind');
  let cur = -1, tick = false;
  const spy = () => {
    tick = false;
    const tops = SECS.map(([id]) => document.getElementById(id).getBoundingClientRect().top + scrollY);
    const y = scrollY + innerHeight * 0.35;
    let i = -1; tops.forEach((t, k) => { if (t <= y) i = k; });
    if (i !== cur) {
      links.forEach((a, k) => a.classList.toggle('on', k === i));
      if (i >= 0) { const a = links[i]; ind.style.height = a.offsetHeight - 12 + 'px'; ind.style.transform = `translateY(${a.offsetTop + 6}px)`; }
      else ind.style.height = '0px';
      cur = i;
    }
    if (i >= 0) {
      const end = i + 1 < tops.length ? tops[i + 1] : document.documentElement.scrollHeight - innerHeight * 0.65;
      links[i].style.setProperty('--p', Math.max(0, Math.min(1, (y - tops[i]) / Math.max(1, end - tops[i]))).toFixed(3));
    }
  };
  addEventListener('scroll', () => { if (!tick) { tick = true; requestAnimationFrame(spy); } }, { passive: true });
  addEventListener('resize', spy); spy();
}

/* ---------- sidenotes: in the margin when wide, under the paragraph when narrow ---------- */
{
  const mq = matchMedia('(min-width:1360px)');
  const pairs = [...document.querySelectorAll('.snr')].map(m => [m, m.nextElementSibling]).filter(([, n]) => n && n.classList.contains('sn'));
  // notes sit right after their paragraph, as children of the section: under it when narrow, in the margin when wide
  pairs.forEach(([m, n]) => {
    let at = m.closest('p') || m;
    while (at.nextElementSibling && at.nextElementSibling.classList.contains('sn') && at.nextElementSibling !== n) at = at.nextElementSibling;
    at.after(n);
  });
  const link = (m, n) => {
    const on = v => () => { m.classList.toggle('hot', v); n.classList.toggle('hot', v); };
    [m, n].forEach(el => { el.addEventListener('mouseenter', on(true)); el.addEventListener('mouseleave', on(false)); });
  };
  pairs.forEach(([m, n]) => link(m, n));
  const r1 = $('#r1'), h1 = $('#sn1h');
  if (r1 && h1) link(r1, h1);
  // wide screens: place each note exactly. The first note of a section lines up its first line with the
  // section heading (top of the capitals); later notes line up with their marker's line, and never overlap.
  const CAP = 0.7;
  const probe = (el, upto, before) => {
    const p = document.createElement('span');
    p.style.cssText = 'display:inline-block;width:0;height:0;vertical-align:baseline';
    before ? el.before(p) : el.prepend(p);
    let y = 0, e = p;                                               // baseline, relative to \`upto\`
    while (e && e !== upto) { y += e.offsetTop; e = e.offsetParent; }
    p.remove(); return y;
  };
  const fs = el => parseFloat(getComputedStyle(el).fontSize);
  const all = pairs.concat(r1 && h1 ? [[r1, h1]] : []);
  const layout = () => {
    const secs = new Map();
    all.forEach(([m, n]) => { const sec = n.closest('.col'); if (sec) (secs.get(sec) || secs.set(sec, []).get(sec)).push([m, n]); });
    secs.forEach((list, sec) => {
      sec.style.minHeight = '';
      list.forEach(([, n]) => (n.style.top = ''));
      if (!mq.matches) return;
      list.sort((a, b) => (a[1].compareDocumentPosition(b[1]) & Node.DOCUMENT_POSITION_FOLLOWING ? -1 : 1));
      let prev = -1e9, need = 0;
      list.forEach(([m, n], k) => {
        const h = k === 0 && sec.querySelector(':scope > h1, :scope > h2');
        let anchor;
        if (h) anchor = probe(h, sec) - CAP * fs(h);
        else { const p = m.closest('p') || m.parentElement; anchor = (k === 0 ? probe(p, sec) : probe(m, sec, true)) - CAP * fs(p); }
        const own = probe(n, n) - CAP * fs(n);                          // note's cap top, relative to its own top
        const top = Math.max(anchor - own, prev + 14);
        n.style.top = top.toFixed(1) + 'px';
        prev = top + n.offsetHeight; need = Math.max(need, prev);
      });
      if (need > sec.clientHeight) sec.style.minHeight = Math.ceil(need) + 'px';
    });
  };
  let q = 0; const soon = () => { cancelAnimationFrame(q); q = requestAnimationFrame(layout); };
  layout(); addEventListener('resize', soon); addEventListener('load', soon); mq.addEventListener('change', soon);
  if (document.fonts) document.fonts.ready.then(soon);
}
}

/* ---------- looping CSS animations pause while their section is off screen ---------- */
if ('IntersectionObserver' in window) {
  const offIO = new IntersectionObserver(es => es.forEach(e => e.target.classList.toggle('offscr', !e.isIntersecting)), { rootMargin: '200px 0px' });
  document.querySelectorAll('body > section').forEach(s => offIO.observe(s));
}
