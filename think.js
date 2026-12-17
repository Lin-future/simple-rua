/* Thinks less on questions it never trained on: tokens per answer before and after RL, and every agent against its own base. */
(() => {
  const $ = (s, r = document) => r.querySelector(s);
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const fig = $('#tkFig');
  if (!fig) return;
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const fmt = v => Math.round(v).toLocaleString('en-US');

  // [name, what it tests, tokens before RL, tokens after, score before, score after]; site_data/numbers.json (spatial_on__*, agent__*, tau2__*), thinking on
  const ROWS = [
    ['Math and spatial reasoning'],
    ['GSM8K', 'grade-school math', 270.0, 240.7, 97.65, 97.57],
    ['BLINK', 'visual perception', 3572.7, 2637.1, 80.69, 80.64],
    ['CV-Bench 2D', '2D relations', 847.8, 658.8, 85.95, 86.23],
    ['CV-Bench 3D', 'depth, distance', 866.5, 748.3, 97.25, 97.33],
    ['ERQA', 'embodied reasoning', 4252.2, 2719.1, 67.75, 66.0],
    ['EmbSpatial', 'embodied spatial', 1109.6, 828.7, 83.21, 83.52],
    ['MMSI', 'multi-image spatial', 8961.3, 6486.2, 51.6, 51.4],
    ['MindCube', 'mental rotation', 7106.4, 5394.5, 82.67, 81.9],
    ['Instructions and agents'],
    ['IFEval', 'instruction following', 2124.9, 1784.5, 81.15, 83.73],
    ['BFCL-v4 single', 'function calling', 290.2, 265.8, 78.95, 78.4],
    ['BFCL-v4 multi', 'multi-turn calls', 6338.6, 4968.5, 53.25, 56.12],
    ['ALFWorld', 'household text agent', 910.6, 754.1, 92.54, 91.79],
    ['WebShop', 'web shopping', 2174.0, 1641.5, 47.5, 53.5],
    ['τ²-bench', 'tool-using agent', 3385.6, 3254.6, 85.61, 85.97],
  ];
  const MAX = 45;  // % axis, a little past the largest cut so its label fits
  const rows = ROWS.map(r => {
    if (r.length === 1) return `<div class="tk-g">${esc(r[0])}</div>`;
    const [n, sub, t0, t1, s0, s1] = r, cut = (1 - t1 / t0) * 100, d = s1 - s0;
    const ds = (d >= 0 ? '+' : '−') + Math.abs(d).toFixed(1);
    return `<div class="tk-r" data-cut="${cut.toFixed(1)}" data-tip="${esc(n)}: ${fmt(t0)} → ${fmt(t1)} tokens per answer; score ${s0.toFixed(1)} → ${s1.toFixed(1)}">
      <div class="tk-n">${esc(n)}<small>${esc(sub)}</small></div>
      <div class="tk-trk"><i class="tk-bar"></i><b class="tk-pc">${Math.round(cut)}%</b></div>
      <div class="tk-tok">${fmt(t0)}<span>→</span>${fmt(t1)}</div>
      <div class="tk-d${Math.abs(d) < 1 ? '' : d > 0 ? ' up' : ' dn'}">${ds}</div></div>`;
  }).join('');
  $('#tkRows').innerHTML = `<div class="tk-r tk-h"><div></div><div>fewer tokens after RL</div><div class="tk-tok">tokens per answer</div><div>score</div></div>` + rows +
    `<div class="tk-r tk-ax"><div></div><div class="tk-trk">${[0, 10, 20, 30, 40].map(v => `<span style="left:${v / MAX * 100}%">${v}%</span>`).join('')}</div><div></div><div></div></div>`;

  // every agent against its own base: 8 math and spatial benchmarks, mean tokens and macro score
  const PTS = [  // [name, base, tokens, base tokens, score, base score, ours]
    ['Simple-RUA', 'Qwen4-35B-A3B', 2464.2, 3373.3, 80.574, 80.846, 1],
    ['Fast-RUA SFT', 'Qwen4-35B-A3B', 5216.8, 3373.3, 73.655, 80.846],
    ['Fast-RUA 27B', 'Qwen3.8-27B', 3700.1, 3812.1, 75.405, 78.174],
    ['PEAR', 'Qwen3.8-27B', 5293.2, 3812.1, 78.265, 78.174],
    ['Neso', 'Qwen3.8-27B', 3201.6, 3812.1, 78.145, 78.174],
  ].map(([n, b, t, t0, s, s0, us]) => ({ n, b, x: (t / t0 - 1) * 100, y: s - s0, us: !!us, t, t0, s, s0 }));
  const W = 440, H = 330, L = 44, R = 14, T = 16, B = 40;
  const X0 = -40, X1 = 60, Y0 = -8, Y1 = 2;
  const sx = v => L + (v - X0) / (X1 - X0) * (W - L - R), sy = v => T + (Y1 - v) / (Y1 - Y0) * (H - T - B);
  const LAB = { 'Simple-RUA': [-12, 24, 'start'], 'Neso': [0, -13, 'middle'], 'Fast-RUA 27B': [10, 4, 'start'], 'PEAR': [0, -13, 'middle'], 'Fast-RUA SFT': [-12, 4, 'end'] };
  let svg = `<rect class="tk-good" x="${sx(X0)}" y="${sy(Y1)}" width="${sx(0) - sx(X0)}" height="${sy(-1) - sy(Y1)}" rx="4"/>
    <text class="tk-gl" x="${sx(X0) + 8}" y="${sy(Y1) + 16}">shorter, nothing lost</text>`;
  for (let v = X0; v <= X1; v += 20) svg += `<line class="gl" x1="${sx(v)}" x2="${sx(v)}" y1="${T}" y2="${H - B}"/><text class="ax" x="${sx(v)}" y="${H - B + 16}" text-anchor="middle">${v > 0 ? '+' : v < 0 ? '−' : ''}${Math.abs(v)}%</text>`;
  for (let v = Y0; v <= Y1; v += 2) svg += `<line class="gl" x1="${L}" x2="${W - R}" y1="${sy(v)}" y2="${sy(v)}"/><text class="ax" x="${L - 8}" y="${sy(v) + 4}" text-anchor="end">${v > 0 ? '+' : v < 0 ? '−' : ''}${Math.abs(v)}</text>`;
  svg += `<line class="tk-zero" x1="${sx(0)}" x2="${sx(0)}" y1="${T}" y2="${H - B}"/><line class="tk-zero" x1="${L}" x2="${W - R}" y1="${sy(0)}" y2="${sy(0)}"/>`;
  svg += `<text class="at" x="${(L + W - R) / 2}" y="${H - 6}" text-anchor="middle">tokens per answer, vs its own base</text>`;
  svg += `<text class="at" transform="translate(12 ${(T + H - B) / 2}) rotate(-90)" text-anchor="middle">score, points</text>`;
  svg += `<circle class="tk-base" cx="${sx(0)}" cy="${sy(0)}" r="4"/><text class="tk-bl" x="${sx(0) + 7}" y="${sy(0) + 15}">own base</text>`;
  svg += PTS.map((p, k) => {
    const [dx, dy, a] = LAB[p.n];
    return `<g class="tk-p${p.us ? ' us' : ''}" style="--x:${(sx(p.x) - sx(0)).toFixed(1)}px;--y:${(sy(p.y) - sy(0)).toFixed(1)}px;--d:${300 + k * 120}ms" data-tip="${esc(p.n)} vs ${esc(p.b)}: ${fmt(p.t0)} → ${fmt(p.t)} tokens (${p.x > 0 ? '+' : '−'}${Math.abs(p.x).toFixed(0)}%), score ${p.s0.toFixed(1)} → ${p.s.toFixed(1)}">
      <circle cx="${sx(0)}" cy="${sy(0)}" r="${p.us ? 8 : 6}"/>
      <text x="${sx(0) + dx}" y="${sy(0) + dy}" text-anchor="${a}">${esc(p.n)}${p.us ? `<tspan class="tk-v" x="${sx(0) + dx}" dy="15">−27% tokens, −0.3 points</tspan>` : ''}</text></g>`;
  }).join('');
  $('#tkSc').setAttribute('viewBox', `0 0 ${W} ${H}`);
  $('#tkSc').innerHTML = svg;

  // hover: one tooltip for both panels
  const tip = $('#tkTip');
  fig.addEventListener('pointermove', e => {
    const t = e.target.closest('[data-tip]');
    if (!t) { tip.classList.remove('on'); return; }
    const r = fig.getBoundingClientRect();
    tip.textContent = t.dataset.tip;
    tip.style.left = Math.min(r.width - 12, Math.max(12, e.clientX - r.left)) + 'px';
    tip.style.top = (e.clientY - r.top - 14) + 'px';
    tip.classList.add('on');
  });
  fig.addEventListener('pointerleave', () => tip.classList.remove('on'));

  // reveal: bars grow, each agent moves away from its base
  const go = () => {
    fig.querySelectorAll('.tk-r[data-cut]').forEach((r, k) => {
      r.style.setProperty('--d', (reduce ? 0 : 120 + k * 60) + 'ms');
      r.querySelector('.tk-bar').style.width = (Math.min(MAX, +r.dataset.cut) / MAX * 100) + '%';
      r.querySelector('.tk-pc').style.left = (Math.min(MAX, +r.dataset.cut) / MAX * 100) + '%';
    });
    fig.classList.add('go');
  };
  if (reduce || !('IntersectionObserver' in window)) go();
  else {
    const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { io.disconnect(); requestAnimationFrame(() => requestAnimationFrame(go)); } }), { threshold: 0.3 });
    io.observe(fig);
  }
})();
