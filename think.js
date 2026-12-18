/* Thinks less: each robot agent against the model it started from (tokens per answer, score), then Simple-RUA on every benchmark. */
(() => {
  const $ = (s, r = document) => r.querySelector(s);
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const fig = $('#tkFig');
  if (!fig) return;
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const fmt = v => Math.round(v).toLocaleString('en-US');
  const sgn = (v, d = 0) => { const a = Math.abs(v).toFixed(d); return (+a === 0 ? '±' : v > 0 ? '+' : '−') + a; };

  // 8 math and spatial benchmarks, thinking on: mean tokens per answer and macro score, agent vs its own base (site_data/numbers.json)
  const AG = [  // [name, base and training, tokens, base tokens, score, base score, verdict, class]
    ['Simple-RUA', 'Qwen4-35B-A3B · RL only', 2464.2, 3373.3, 80.574, 80.846, 'shorter, same score', 'tv-us'],
    ['Fast-RUA', 'Qwen3.8-27B · SFT, then RL', 3700.1, 3812.1, 75.405, 78.174, 'as long as its base, 2.8 points lower', 'tv-main', 'thinking off on robots'],
    ['PEAR', 'Qwen3.8-27B · RL', 5293.2, 3812.1, 78.265, 78.174, '39% longer', 'tv-main'],
    ['Fast-RUA SFT', 'Qwen4-35B-A3B · SFT', 5216.8, 3373.3, 73.655, 80.846, '55% longer, 7.2 points lower', 'tv-x'],
    ['Neso', 'Qwen3.8-27B · RL', 3201.6, 3812.1, 78.145, 78.174, 'shorter, but 22.6% on LIBERO', 'tv-x'],
  ];
  const TMAX = 5600;
  const pc = v => (v / TMAX * 100).toFixed(2) + '%';
  $('#tkVs').innerHTML = `<div class="tv-r tv-h"><div></div><div>tokens per answer <span class="tv-key"><i class="g"></i>its own base <i class="s"></i>after robot training</span></div><div>thinking</div><div>score</div><div></div></div>` +
    AG.map(([n, sub, t, t0, s, s0, verdict, cls, tag], k) => {
      const dt = (t / t0 - 1) * 100, ds = s - s0;
      const tc = dt < -10 ? 'good' : dt > 10 ? 'bad' : '', sc = ds <= -1 ? 'bad' : '';
      return `${cls === 'tv-x' && AG[k - 1][7] !== 'tv-x' ? '<div class="tv-also">Two more robot agents</div>' : ''}
      <div class="tv-r ${cls}" style="--b:${pc(t0)};--a:${pc(t)};--d:${k * 140}ms" data-tip="${esc(n)}: ${fmt(t0)} → ${fmt(t)} tokens per answer, score ${s0.toFixed(1)} → ${s.toFixed(1)} (vs ${esc(sub.split(' · ')[0])})">
        <div class="tv-n"><b>${esc(n)}${tag ? `<em class="tv-tag">${esc(tag)}</em>` : ''}</b><small>${esc(sub)}</small></div>
        <div class="tv-trk"><i class="tv-g"></i><i class="tv-s"></i><span class="tv-t">${fmt(t)}</span></div>
        <div class="tv-dt ${tc}">${sgn(dt)}%</div>
        <div class="tv-ds ${sc}">${sgn(ds, 1)}</div>
        <div class="tv-v ${tc || sc}">${esc(verdict)}</div></div>`;
    }).join('');

  // Simple-RUA vs its base on every benchmark (thinking on), grouped as in the results table
  const GRP = [  // [group, [name, what it tests, tokens before, after, score before, after]]
    ['General', [
      ['GSM8K', 'grade-school math', 270.0, 240.7, 97.65, 97.57],
      ['IFEval', 'instruction following', 2124.9, 1784.5, 81.15, 83.73]]],
    ['Spatial understanding', [
      ['BLINK', 'visual perception', 3572.7, 2637.1, 80.69, 80.64],
      ['CV-Bench 2D', '2D relations', 847.8, 658.8, 85.95, 86.23],
      ['CV-Bench 3D', 'depth, distance', 866.5, 748.3, 97.25, 97.33],
      ['ERQA', 'embodied reasoning', 4252.2, 2719.1, 67.75, 66.0],
      ['EmbSpatial', 'embodied spatial', 1109.6, 828.7, 83.21, 83.52],
      ['MMSI', 'multi-image spatial', 8961.3, 6486.2, 51.6, 51.4],
      ['MindCube', 'mental rotation', 7106.4, 5394.5, 82.67, 81.9]]],
    ['Agent', [
      ['ALFWorld', 'household text agent', 910.6, 754.1, 92.54, 91.79],
      ['BFCL-v4 single', 'function calling', 290.2, 265.8, 78.95, 78.4],
      ['BFCL-v4 multi', 'multi-turn calls', 6338.6, 4968.5, 53.25, 56.12],
      ['WebShop', 'web shopping', 2174.0, 1641.5, 47.5, 53.5],
      ['τ²-bench', 'tool-using agent', 3385.6, 3254.6, 85.61, 85.97]]],
  ];
  const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
  const dcls = d => d >= 1 ? ' up' : d <= -1 ? ' dn' : '';
  let k = 0;
  $('#tkCols').innerHTML = GRP.map(([g, rows]) => {
    const gt = (mean(rows.map(r => r[3])) / mean(rows.map(r => r[2])) - 1) * 100, gs = mean(rows.map(r => r[5])) - mean(rows.map(r => r[4]));
    return `<div class="tg"><div class="tg-h"><b>${esc(g)}</b><span><em>${sgn(gt)}%</em> tokens · <em class="${dcls(gs)}">${sgn(gs, 1)}</em> score</span></div>
      <div class="tg-c"><span></span><span>tokens vs before RL</span><span>score</span></div>` +
      rows.map(([n, sub, t0, t1, s0, s1]) => {
        const r = t1 / t0, d = s1 - s0;
        return `<div class="tg-r" style="--r:${(r * 100).toFixed(1)}%;--d:${300 + (k++) * 45}ms" data-tip="${esc(n)}, ${esc(sub)}: ${fmt(t0)} → ${fmt(t1)} tokens per answer; score ${s0.toFixed(1)} → ${s1.toFixed(1)}">
          <div class="tg-n">${esc(n)}</div><div class="tg-trk"><i></i><b>${sgn((r - 1) * 100)}%</b></div><div class="tg-d${dcls(d)}">${sgn(d, 1)}</div></div>`;
      }).join('') + '</div>';
  }).join('');

  // hover: one tooltip for the figure
  const tip = $('#tkTip');
  fig.addEventListener('pointermove', e => {
    const t = e.target.closest('[data-tip]');
    if (!t) { tip.classList.remove('on'); return; }
    const r = fig.getBoundingClientRect();
    tip.textContent = t.dataset.tip;
    tip.style.left = Math.min(r.width - 140, Math.max(140, e.clientX - r.left)) + 'px';
    tip.style.top = (e.clientY - r.top - 14) + 'px';
    tip.classList.add('on');
  });
  fig.addEventListener('pointerleave', () => tip.classList.remove('on'));

  // reveal: every bar starts at its base model's length, then moves to where training left it
  const go = () => fig.classList.add('go');
  $('#tkReplay')?.addEventListener('click', () => { fig.classList.remove('go'); void fig.offsetWidth; requestAnimationFrame(() => requestAnimationFrame(go)); });
  if (reduce || !('IntersectionObserver' in window)) go();
  else {
    const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { io.disconnect(); setTimeout(go, 350); } }), { threshold: 0.35 });
    io.observe($('#tkVs') || fig);
  }
})();

/* Robot tasks: tokens per episode and Settled success on three LIBERO suites at 10× steps. */
(() => {
  const fig = document.getElementById('rtFig');
  if (!fig) return;
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const k1 = v => (v / 1000).toFixed(1) + 'K';
  // LIBERO-2000 and LIBERO-PRO-1590 tokens from site_data/numbers.json (10× steps, mean completion tokens per episode);
  // LIBERO-Plus-280 tokens: mean completion tokens over each run's 280 episode records. Success: Settled-10 and native flag, as in the main table.
  const B = [['LIBERO', '2,000 episodes'], ['LIBERO-PRO', '1,590 episodes'], ['LIBERO-Plus', '280 episodes']];
  const R = [  // [name, sub, class, [[tokens, settled, flag, note] per suite], index of its base row]
    ['Qwen4-35B-A3B', 'Simple-RUA before RL', 'tb', [[46574.0, 45.55, 47.45], [48270.5, 42.2, 44.09], [49497.0, 33.93, 34.64]]],
    ['Simple-RUA', 'RL only', 'tu', [[23117.4, 68.1, 70.4, 'RL on it'], [23400.1, 64.21, 67.23], [23292.0, 63.93, 65.71]], 0],
    ['PEAR', 'Qwen3.8-27B · RL', 'rt-sep', [[39280.1, 53.8, 74.75, 'RL on it'], [48027.0, 47.36, 66.73], [50078.3, 47.86, 63.93]]],
    ['Fast-RUA', 'Qwen3.8-27B · SFT, then RL · thinking off', 'tx', [[1405.2, 83.4, 89.65, 'RL on it'], [1708.1, 77.74, 85.09, 'SFT on it'], [1681.1, 81.43, 85.71]]],
  ];
  const MAX = 50078.3 / 0.72;  // the longest bar fills 72% of its track, leaving room for its label
  document.getElementById('rtG').innerHTML =
    `<div class="rt-h"><i></i>${B.map(([b, n]) => `<div><b>${b}</b><small>${n}</small><span>tokens per episode</span><span>Settled</span></div>`).join('')}</div>` +
    R.map(([n, sub, cls, cells, bi], k) => `<div class="rt-r ${cls}"><div class="rt-n"><b>${esc(n)}</b><small>${esc(sub)}</small></div>` +
      cells.map(([tok, st, fl, note], j) => {
        const cut = bi !== undefined ? `<em>−${Math.round(100 * (1 - tok / R[bi][3][j][0]))}%</em>` : '';
        return `<div class="rt-c" style="--w:${(tok / MAX * 100).toFixed(2)}%;--d:${k * 140 + j * 70}ms" title="${esc(n)} on ${B[j][0]}: ${Math.round(tok).toLocaleString('en-US')} tokens per episode; ${st.toFixed(1)}% Settled, ${fl.toFixed(1)}% by the success flag"><u>${B[j][0]}</u>` +
          `<div class="rt-trk"><i></i><span>${k1(tok)}${cut}</span></div><div class="rt-s">${st.toFixed(1)}%<small>flag ${fl.toFixed(1)}</small>${note ? `<small>${esc(note)}</small>` : ''}</div></div>`;
      }).join('') + '</div>').join('');
  const go = () => fig.classList.add('go');
  if (matchMedia('(prefers-reduced-motion: reduce)').matches || !('IntersectionObserver' in window)) go();
  else { const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { io.disconnect(); setTimeout(go, 250); } }), { threshold: 0.3 }); io.observe(fig); }
  // the figure's Replay button replays the robot bars too
  document.getElementById('tkReplay')?.addEventListener('click', () => { fig.classList.remove('go'); void fig.offsetWidth; requestAnimationFrame(() => requestAnimationFrame(go)); });
})();
