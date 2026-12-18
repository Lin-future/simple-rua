/* ---------- RUPO: one RL step on one scene, drawn as eight token streams (schematic) ----------
   Time drives everything: t in [0, T) sets what is visible, so the scrubber can seek anywhere. */
(() => {
  const fig = document.getElementById('rupoFig');
  if (!fig) return;
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const sgn = (v, d = 2) => { const a = Math.abs(v).toFixed(d); return (+a === 0 ? '±' : v > 0 ? '+' : '−') + a; };
  const cl = v => Math.max(0, Math.min(1, v));
  const ease = v => { v = cl(v); return v * v * (3 - 2 * v); };

  // phases: key, label, start, end, the point, its chips (yellow: makes thinking shorter; green: makes it check its work)
  const PH = [
    ['sample', 'Sample', 0, 2.6, 'Pick a scene, roll out a group of tries.', []],
    ['act', 'Act', 2.6, 7.4, 'Room to act, a price on thinking.', ['reply cap 12K, then 8K', '48K tokens a try', 'out of tokens = failure']],
    ['check', 'Check', 7.4, 12.6, 'A win counts only if it holds: let go, then 10 still steps.', [['chk', 'no early stop at the success flag'], ['chk', 'said “done” too early −0.30']]],
    ['score', 'Score', 12.6, 18.6, 'Among wins, the shorter scores higher.', ['short-win bonus ≤ +0.15', 'rambling turns −0.15', 'repeats −0.10']],
    ['adv', 'Advantage', 18.6, 24.6, 'The shortest win is taught hardest:', []],
    ['update', 'Update', 24.6, 28.6, 'Every token counts; a long try is not averaged away.', ['token sum ÷ constant L']],
  ];
  const P = Object.fromEntries(PH.map(p => [p[0], p]));
  const HOLD = 1.6, T = P.update[3] + HOLD, RATE = 14;

  // eight tries: think units per turn; marks = [turn, sign] per-turn credit; blame = grasp blame passed back
  const TRIES = [
    { th: [4, 3, 3, 2, 3], win: 1, marks: [[3, 1], [5, 1]] },
    { th: [5, 4, 5, 3, 4, 3], win: 1, marks: [[3, 1], [6, 1]] },
    { th: [3, 3, 3, 3, 2, 2], win: 0, ff: 1, marks: [[2, -0.5], [3, -1], [6, -1]], blame: [3, 2], note: 'said “done” too early −0.30', why: 'a slipped grasp at turn 3 (half the blame goes to turn 2); at turn 6 it said “done”, but the block was not in place, so that turn is charged −0.30' },
    { th: [3, 3, 2, 3], win: 1, marks: [[2, 1], [4, 1]], why: 'the shortest win of the group' },
    { th: [9, 11, 12, 14, 13], win: 0, oot: 1, marks: [[2, -1], [3, -1]], note: 'out of tokens', why: 'it thought too long and ran out of tokens in turn 4; the try stays in the loss as a failure' },
    { th: [5, 4, 4, 4, 3], win: 1, ko: 1, marks: [[3, 1], [4, -1]], why: 'it knocked another object over at turn 4' },
    { th: [4, 4, 4, 4, 4, 4], win: 0, end: 1, marks: [[4, -1], [5, -1], [6, -1]], why: 'turns 4–6 repeat the turn before, and it ran out of turns' },
    { th: [4, 4, 3, 4, 4], win: 1, marks: [[3, 1], [5, 1]] },
  ];
  const BUCKETS = [['always wins', 3, 0.85], ['sometimes', 8, 0.5], ['rarely', 12, 0.22], ['not yet', 8, 0]];
  const PICK = [1, 3];

  const geo = narrow => narrow ? {
    W: 360, H: 444, u: 3.6, st: 4.5, tg: 2.5, uh: 9, x0: 22, wall: 252, rowY: i => 108 + i * 27, rh: 18,
    end: 263, R: 293, A: 336, hdrY: 98,
    pool: b => ({ x: 4 + b * 89, ly: 36, ty: 44, ts: 9, tstep: 11, n: 6, gx: 4 + b * 89, gy: 68 }),
    conn: 'M130.5,55 C130.5,80 60,72 60,86',
    loss: { x: 4, y: 344, w: 160, h: 46 }, model: { x: 180, y: 338, w: 176, h: 58 },
    lossToModel: 'M164,367 L178,367',
    loop: 'M268,396 L268,420 L2,420 L2,40', loopLab: [134, 436], wallLab: 330,
  } : {
    W: 1000, H: 344, u: 6.4, st: 8, tg: 4, uh: 10, x0: 232, wall: 700, rowY: i => 44 + i * 32, rh: 20,
    end: 716, R: 760, A: 814, hdrY: 30,
    pool: b => ({ x: 0, ly: 52 + b * 54, ty: 59 + b * 54, ts: 12, tstep: 16, n: 7, gx: 120, gy: 70 + b * 54 }),
    conn: 'M146,113 C190,113 180,166 210,166',
    loss: { x: 858, y: 64, w: 140, h: 52 }, model: { x: 858, y: 150, w: 140, h: 74 },
    lossToModel: 'M928,116 L928,148',
    loop: 'M928,224 L928,326 L64,326 L64,248', loopLab: [496, 318], wallLab: 312,
  };

  // units of each try: 2 image units (look), th think units, 1 tool unit (act); a try that hits the wall is cut there
  const layout = g => TRIES.map((tr, i) => {
    const units = [], turnX = []; let x = g.x0, cut = false;
    tr.th.forEach((k, ti) => {
      if (cut) return;
      if (ti) x += g.tg;
      const start = x;
      for (const kind of ['look', 'look', ...Array(k).fill('think'), 'act']) {
        if (x + g.u > g.wall - 2) { cut = true; break; }
        units.push({ kind, turn: ti + 1, x }); x += g.st;
      }
      turnX.push([start, x - (g.st - g.u)]);
    });
    return { ...tr, i, units, turnX, endX: x - (g.st - g.u), len: units.length, delay: i * 0.06 };
  });

  // rewards (schematic): success 1, short-win bonus up to +0.15 among winners, knock-over −0.30; leave-one-out baseline
  const score = rows => {
    const wins = rows.filter(r => r.win), lmin = Math.min(...wins.map(r => r.len)), lmax = Math.max(...wins.map(r => r.len));
    rows.forEach(r => { r.bonus = r.win ? 0.15 * (lmax - r.len) / Math.max(1, lmax - lmin) : 0; r.R = r.win ? 1 + r.bonus - (r.ko ? 0.3 : 0) : 0; });
    const sum = rows.reduce((a, r) => a + r.R, 0), n = rows.length;
    rows.forEach(r => { r.A = r.R - (sum - r.R) / (n - 1); });
    const capPx = 1.25 * wins.reduce((a, r) => a + (r.endX - r.units[0].x), 0) / wins.length;
    rows.forEach(r => { r.alpha = r.win ? 1 : Math.min(1, capPx / (r.endX - r.units[0].x)); });
    return capPx;
  };

  let CMP = '', CMPI = [];
  const wrap = fig.querySelector('.rp-svg'), sub = fig.querySelector('.rp-sub'), add = fig.querySelector('.rp-add'), tip = fig.querySelector('.rp-tip');
  const track = fig.querySelector('.rp-track'), btn = document.getElementById('rpPlay');
  track.innerHTML = PH.map(([, lab, a, b]) => `<span class="rp-seg" style="flex:${(b - a).toFixed(2)}"><b><i>${PH.findIndex(p => p[1] === lab) + 1}</i><em>${lab}</em></b></span>`).join('') + `<span class="rp-seg rest" style="flex:${HOLD}"></span><i class="rp-hd"></i>`;
  const head = track.querySelector('.rp-hd'), segs = [...track.querySelectorAll('.rp-seg')];
  track.setAttribute('aria-valuemax', T.toFixed(1));
  let G, ROWS, CAP, U = [], EL = {}, narrow = null;
  let t = 0, last = -1, playing = !reduce, inView = false, held = false, raf = 0, t0 = 0;

  const build = () => {
    G = geo(narrow); ROWS = layout(G); CAP = score(ROWS);
    const wins = ROWS.filter(r => r.win).sort((a, b) => a.len - b.len);
    CMP = ` <b class="p">${sgn(wins[0].A)}</b> vs <b class="p">${sgn(wins.at(-1).A)}</b> for the longest.`;
    CMPI = [wins[0].i, wins.at(-1).i];
    // wins show their short-win bonus; the shortest and the longest say so
    wins.forEach((r, j) => { r.note = `+${r.bonus.toFixed(2)}${j === 0 ? ' · shortest' : j === wins.length - 1 ? ' · longest' : ''}`; });
    const tipOf = r => `Try ${r.i + 1}: ${r.win ? `success in ${r.th.length} turns, still in place after it let go and 10 still steps` : 'failure'}${r.why ? `; ${r.why}` : ''}. R = ${r.R.toFixed(2)}${r.bonus > 0.004 ? ` (short-win bonus +${r.bonus.toFixed(2)})` : ''}, Â = ${sgn(r.A)}${r.alpha < 0.995 ? `, weighed ×${r.alpha.toFixed(2)} by the failure length cap` : ''}.`;
    let s = `<svg viewBox="0 ${narrow ? 6 : 12} ${G.W} ${G.H - (narrow ? 6 : 12)}" class="rp-sv${narrow ? ' nr' : ''}" role="img" aria-label="One RL step: eight tries on one scene are sampled, acted, scored, compared with each other and used for one update">
      <defs><marker id="rpAr" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L8,4 L0,8 z" class="rp-arh"/></marker></defs>`;
    // column heads
    s += `<g class="rp-hdr"><text x="${narrow ? 6 : 0}" y="${narrow ? 20 : G.hdrY}">scenes, by win rate</text><text x="${G.x0}" y="${G.hdrY}">8 tries on one scene</text>
      ${narrow ? '' : `<text x="${G.end + 8}" y="${G.hdrY}" text-anchor="middle" class="ck">holds?</text>`}<text x="${G.R}" y="${G.hdrY}" text-anchor="middle" class="c3">R</text><text x="${G.A}" y="${G.hdrY}" text-anchor="middle" class="c4">Â</text>
      ${narrow ? '' : `<text x="${G.loss.x}" y="${G.hdrY}">policy</text>`}</g>`;
    // scene pool
    s += BUCKETS.map(([lab, gN, w], b) => {
      const p = G.pool(b);
      const tipText = b === 3 ? `Scenes it has not solved yet: ${gN} tries each, together at most 12% of the batch.` : `Scenes it ${b ? `wins ${lab}` : 'always wins'}: ${gN} tries each.`;
      return `<g class="rp-bk${b === PICK[0] ? ' pk' : ''}" data-tip="${esc(tipText)}">
        <rect class="rp-hit" x="${p.x - 4}" y="${p.ly - 12}" width="${narrow ? 86 : 152}" height="46" rx="6"/>
        <text class="rp-bl" x="${p.x}" y="${p.ly}">${lab}</text>
        ${[...Array(p.n)].map((_, k) => `<rect class="rp-sc${w ? '' : ' nil'}${b === PICK[0] && k === PICK[1] ? ' me' : ''}" x="${p.x + k * p.tstep}" y="${p.ty}" width="${p.ts}" height="${p.ts}" rx="2.5" style="--w:${w}" data-d="${(0.1 + b * 0.12 + k * 0.03).toFixed(2)}"/>`).join('')}
        <text class="rp-g" x="${p.gx}" y="${p.gy}">×${gN}${b === 3 ? `<tspan class="rp-gs"> ≤12%</tspan>` : ''}</text></g>`;
    }).join('');
    s += `<path class="rp-conn" d="${G.conn}" marker-end="url(#rpAr)"/>`;
    if (!narrow) s += `<path class="rp-brk" d="M222,${G.rowY(0) + 2} L214,${G.rowY(0) + 2} L214,${G.rowY(7) + G.rh - 2} L222,${G.rowY(7) + G.rh - 2}"/>`;
    // budget wall, failure length cap
    s += `<line class="rp-wall" x1="${G.wall}" x2="${G.wall}" y1="${G.rowY(0) - 8}" y2="${G.rowY(7) + G.rh + 6}"/><text class="rp-wl" x="${G.wall}" y="${G.wallLab}" text-anchor="middle">48K-token budget</text>`;
    s += `<g class="rp-cap"><line x1="${G.x0 + CAP}" x2="${G.x0 + CAP}" y1="${G.rowY(2) - 6}" y2="${G.rowY(6) + G.rh + 4}"/>${narrow ? '' : `<text x="${G.x0 + CAP - 4}" y="${G.rowY(7) + G.rh + 15}" text-anchor="end">cap: 1.25× winners’ length</text>`}</g>`;
    // the eight tries
    s += ROWS.map(r => {
      const y = G.rowY(r.i), cy = y + G.rh / 2, uy = cy - G.uh / 2;
      const marks = r.marks.map(([tn, sg], k) => {
        const [a, b] = r.turnX[tn - 1] || r.turnX.at(-1), mx = (a + b) / 2;
        return `<path class="rp-mk ${sg > 0 ? 'p' : 'n'}${Math.abs(sg) < 1 ? ' h' : ''}" d="${sg > 0 ? `M${mx - 4},${y - 1} L${mx + 4},${y - 1} L${mx},${y - 6} z` : `M${mx - 4},${y - 6} L${mx + 4},${y - 6} L${mx},${y - 1} z`}"/>`;
      }).join('');
      const blame = r.blame ? (() => {
        const [a1, b1] = r.turnX[r.blame[0] - 1], [a2, b2] = r.turnX[r.blame[1] - 1], x1 = (a1 + b1) / 2, x2 = (a2 + b2) / 2;
        return `<path class="rp-bl2" d="M${x1 - 5},${y - 4} C${x1 - 8},${y - 13} ${x2 + 8},${y - 13} ${x2 + 5},${y - 5}" marker-end="url(#rpAr)"/><text class="rp-half" x="${(x1 + x2) / 2}" y="${y - 12}" text-anchor="middle">½</text>`;
      })() : '';
      const units = r.units.map(u => `<rect class="rp-u ${u.kind}" x="${u.x.toFixed(1)}" y="${uy}" width="${G.u}" height="${G.uh}" rx="1.4"/>`).join('');
      const noteX = r.oot ? G.wall - 4 : r.endX + 8, noteY = r.oot ? y - 3 : cy + 3.5;
      const dots = r.oot || r.end ? '' : `<g class="rp-dots">${[...Array(10)].map((_, k) => `<rect x="${(G.end + (narrow ? -6 : -8) + k * (narrow ? 3.3 : 6.2)).toFixed(1)}" y="${cy - (narrow ? 3 : 4)}" width="${narrow ? 2.3 : 4}" height="${narrow ? 6 : 8}" rx="1"/>`).join('')}</g>`;
      return `<g class="rp-row${r.win ? ' win' : ' fail'}${r.oot ? ' oot' : ''}${r.ff ? ' ff' : ''}${CMPI.includes(r.i) ? ' cmpr' : ''}" data-tip="${esc(tipOf(r))}">
        <rect class="rp-band ${r.A >= 0 ? 'p' : 'n'}" x="${G.x0 - 4}" y="${y}" width="${G.wall - G.x0 + 4}" height="${G.rh}" rx="4" style="--a:${Math.min(0.34, 0.1 + 0.3 * Math.abs(r.A)).toFixed(3)}"/>
        <text class="rp-rn" x="${G.x0 - (narrow ? 8 : 26)}" y="${cy + 3.5}" text-anchor="end">${r.i + 1}</text>
        <g class="rp-us" style="--al:${r.alpha.toFixed(3)}">${units}</g>
        <rect class="rp-nx" x="0" y="${uy - 1}" width="${G.u + 2}" height="${G.uh + 2}" rx="2" style="display:none"/>
        ${marks}${blame}
        ${r.note && !narrow ? `<text class="rp-note${r.win && !r.ko ? ' g' : ''}${r.ff ? ' ffn' : ''}" x="${noteX}" y="${noteY}" text-anchor="${r.oot ? 'end' : 'start'}">${esc(r.note)}</text>` : ''}
        ${dots}<text class="rp-end ${r.win ? 'ok' : 'x'}" x="${G.end}" y="${cy + 4.5}" text-anchor="middle">${r.win ? '✓' : '✗'}</text>
        <text class="rp-R" x="${G.R}" y="${cy + 4}" text-anchor="middle">${r.R.toFixed(2)}</text>
        <text class="rp-A ${r.A >= 0 ? 'p' : 'n'}${CMPI.includes(r.i) ? ' cmp' : ''}" x="${G.A}" y="${cy + 4}" text-anchor="middle">${sgn(r.A)}</text>
        <rect class="rp-hit" x="${G.x0 - 16}" y="${y - 4}" width="${G.A + 24 - G.x0}" height="${G.rh + 8}"/></g>`;
    }).join('');
    // the policy side
    const L = G.loss, M = G.model;
    s += `<g class="rp-loss" data-tip="Every token of every try adds its weighted term; the sum is divided by a constant L = 16,384 tokens, so a long try is not averaged away.">
        <rect class="rp-box" x="${L.x}" y="${L.y}" width="${L.w}" height="${L.h}" rx="6"/><rect class="rp-fill" x="${L.x}" y="${L.y}" width="${L.w}" height="${L.h}" rx="6"/>
        <text class="rp-bt" x="${L.x + L.w / 2}" y="${L.y + 21}" text-anchor="middle">token-sum loss</text>
        <text class="rp-bs" x="${L.x + L.w / 2}" y="${L.y + 38}" text-anchor="middle">Σ over tokens ÷ L</text></g>
      <path class="rp-l2m" d="${G.lossToModel}" marker-end="url(#rpAr)"/>
      <g class="rp-model" data-tip="One optimizer step on the policy. Nothing pulls it back toward the base model (KL weight 0), and the MoE router stays frozen.">
        <rect class="rp-box m" x="${M.x}" y="${M.y}" width="${M.w}" height="${M.h}" rx="6"/>
        <text class="rp-mn" x="${M.x + M.w / 2}" y="${M.y + 22}" text-anchor="middle">Qwen4-35B-A3B</text>
        <text class="rp-th" x="${M.x + M.w / 2}" y="${M.y + 41}" text-anchor="middle"><tspan class="o">θ</tspan><tspan class="nw">θ′</tspan></text>
        <text class="rp-bs" x="${M.x + M.w / 2}" y="${M.y + (narrow ? 56 : 62)}" text-anchor="middle">KL 0 · router frozen</text></g>
      <path class="rp-loop" d="${G.loop}" marker-end="url(#rpAr)"/>
      <text class="rp-ll" x="${G.loopLab[0]}" y="${G.loopLab[1]}" text-anchor="middle">${narrow ? 'next batch, already being collected' : 'the next batch is already being collected, at most 4 policy versions behind'}</text>
      <g class="rp-pts">${ROWS.map(r => [0, 1, 2].map(j => `<circle r="${narrow ? 2.6 : 3.4}" class="rp-pt ${r.A >= 0 ? 'p' : 'n'}" data-r="${r.i}" data-j="${j}" style="opacity:0"/>`).join('')).join('')}</g></svg>`;
    wrap.innerHTML = s;
    const svg = wrap.firstElementChild;
    EL = { svg, tiles: [...svg.querySelectorAll('.rp-sc')], conn: svg.querySelector('.rp-conn'), loop: svg.querySelector('.rp-loop'), rows: [...svg.querySelectorAll('.rp-row')], pts: [...svg.querySelectorAll('.rp-pt')] };
    EL.connLen = EL.conn.getTotalLength(); EL.loopLen = EL.loop.getTotalLength();
    EL.conn.style.strokeDasharray = EL.connLen; EL.loop.style.strokeDasharray = EL.loopLen;
    U = ROWS.map((r, i) => { const g = EL.rows[i]; return { r, g, us: [...g.querySelectorAll('.rp-u')], nx: g.querySelector('.rp-nx'), mk: [...g.querySelectorAll('.rp-mk')], dots: [...g.querySelectorAll('.rp-dots rect')], shown: -1, nd: -1 }; });
    // ratio filter: a few thinking tokens get dropped in the update (fixed, so every replay matches)
    U.forEach((o, i) => o.us.forEach((el, k) => { if ((i * 37 + k * 11) % 47 === 5 && o.r.units[k].kind === 'think') el.classList.add('dr'); }));
    last = -1; draw(t, true);
  };

  // ---------- one frame ----------
  const phaseAt = x => { for (let k = PH.length - 1; k >= 0; k--) if (x >= PH[k][2]) return k; return 0; };
  const draw = (x, force) => {
    const k = phaseAt(x), svg = EL.svg;
    if (k !== last || force) {
      last = k;
      sub.innerHTML = `<span class="rp-pn">${k + 1}</span><span>${PH[k][4]}${PH[k][0] === 'adv' ? CMP : ''}</span>`;
      add.innerHTML = PH[k][5].map(c => Array.isArray(c) ? `<i class="${c[0]}">${c[1]}</i>` : `<i class="cut">${c}</i>`).join('');
      segs.forEach((el, j) => { el.classList.toggle('on', j === k); el.classList.toggle('done', j < k); });
    }
    // sample: tiles appear, the picked scene lights, the connector draws
    EL.tiles.forEach(el => { el.style.opacity = String(0.12 + 0.88 * ease((x - +el.dataset.d) / 0.3)); });
    svg.classList.toggle('pick', x >= 1.1);
    EL.conn.style.strokeDashoffset = String(EL.connLen * (1 - ease((x - 1.4) / 0.7)));
    svg.classList.toggle('cn', x >= 1.4);
    // act: stream the units, a dashed box marks the next token
    const a0 = P.act[2], c0 = P.check[2];
    U.forEach(o => {
      const r = o.r, n = Math.max(0, Math.min(r.len, Math.floor((x - a0 - r.delay) * RATE)));
      if (n !== o.shown) { o.us.forEach((el, j) => el.classList.toggle('on', j < n)); o.shown = n; }
      const streaming = x >= a0 && n < r.len && x < P.check[2];
      o.nx.style.display = streaming ? '' : 'none';
      if (streaming) o.nx.setAttribute('x', (r.units[n].x - 1).toFixed(1));
      const done = n >= r.len && x >= a0, tEnd = a0 + r.delay + r.len / RATE;
      o.g.classList.toggle('done', done);
      o.g.classList.toggle('hit', !!r.oot && done && x < tEnd + 1.2);
      // check: a try that said "done" lets go and waits 10 still steps, then it is judged
      const cs = c0 + 0.3 + 0.12 * r.i, nd = o.dots.length ? Math.max(0, Math.min(10, Math.floor((x - cs) / 0.13) + 1)) : 0;
      if (nd !== o.nd) { o.dots.forEach((d, j) => d.classList.toggle('on', j < nd)); o.nd = nd; }
      o.g.classList.toggle('ck', x >= cs && x < cs + (o.dots.length ? 1.45 : 0));
      o.g.classList.toggle('res', x >= cs + (o.dots.length ? 1.45 : 0));
      o.mk.forEach((m, j) => m.classList.toggle('on', r.ff && j === r.marks.length - 1 ? x >= c0 + 2.7 : x >= P.score[2] + 0.3 + 0.12 * j + 0.06 * r.i));
      o.g.classList.toggle('sR', x >= P.score[2] + 0.5 + 0.1 * r.i);
      o.g.classList.toggle('sN', x >= P.score[2] + 1.2 + 0.06 * r.i);
      o.g.classList.toggle('sA', x >= P.adv[2] + 0.3 + 0.12 * r.i);
    });
    svg.classList.toggle('hit', U.some(o => o.g.classList.contains('hit')));
    svg.classList.toggle('chk', x >= c0);
    svg.classList.toggle('ffs', x >= c0 + 2.7 && x < c0 + 4.9);
    svg.classList.toggle('ffn', x >= c0 + 2.7);
    svg.classList.toggle('cmp', x >= P.adv[2] + 1.4 && x < P.adv[2] + 4.2);
    svg.classList.toggle('cap', x >= P.adv[2] + 4.2);
    svg.classList.toggle('w3', x >= P.adv[2] + 4.8);
    svg.classList.toggle('drop', x >= P.update[2] + 0.2);
    // update: weighted tokens flow into the loss, the loss fills, the policy steps, the loop closes
    const u0 = P.update[2] + 0.6;
    EL.pts.forEach(el => {
      const r = ROWS[+el.dataset.r], j = +el.dataset.j, p = ease((x - u0 - r.i * 0.05 - j * 0.18) / 0.85);
      if (p <= 0 || p >= 1) { if (el.style.opacity !== '0') el.style.opacity = '0'; return; }
      const sx = (r.oot ? G.wall : r.endX) + 3, sy = G.rowY(r.i) + G.rh / 2;
      const ex = narrow ? G.loss.x + G.loss.w * (0.2 + 0.08 * r.i) : G.loss.x, ey = narrow ? G.loss.y : G.loss.y + G.loss.h / 2;
      const cx = narrow ? sx : (sx + ex) / 2 + 40, cy = narrow ? (sy + ey) / 2 + 20 : sy;
      const q = 1 - p;
      el.setAttribute('cx', (q * q * sx + 2 * q * p * cx + p * p * ex).toFixed(1));
      el.setAttribute('cy', (q * q * sy + 2 * q * p * cy + p * p * ey).toFixed(1));
      el.style.opacity = String(Math.min(1, 4 * p, 4 * (1 - p)));
    });
    svg.classList.toggle('fill', x >= u0 + 1.0);
    svg.classList.toggle('step', x >= u0 + 1.6);
    EL.loop.style.strokeDashoffset = String(EL.loopLen * (1 - ease((x - u0 - 1.9) / 1.0)));
    svg.classList.toggle('lg', x >= u0 + 1.9);
    svg.classList.toggle('flow', x >= u0 && x < u0 + 1.6);
    svg.classList.toggle('lp', x >= u0 + 2.6);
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
  const run = () => { if (!raf && playing && inView && !held) { t0 = 0; raf = requestAnimationFrame(tick); } };
  const stop = () => { cancelAnimationFrame(raf); raf = 0; };
  const seek = x => { t = Math.max(0, Math.min(T - 0.01, x)); t0 = 0; draw(t); };
  const setPlay = p => { playing = p; btn.textContent = p ? 'Pause' : 'Play'; if (p) run(); else stop(); };

  // scrubber: click or drag to seek, arrows step, space plays
  const at = e => { const b = track.getBoundingClientRect(); return (e.clientX - b.left) / b.width * T; };
  let drag = false;
  track.addEventListener('pointerdown', e => { drag = true; track.setPointerCapture(e.pointerId); stop(); seek(at(e)); });
  track.addEventListener('pointermove', e => { if (drag) seek(at(e)); });
  const up = () => { if (!drag) return; drag = false; run(); };
  track.addEventListener('pointerup', up); track.addEventListener('pointercancel', up);
  track.addEventListener('keydown', e => {
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { e.preventDefault(); stop(); seek(t + (e.key === 'ArrowRight' ? 0.5 : -0.5)); run(); }
    else if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); setPlay(!playing); }
  });
  btn.addEventListener('click', () => setPlay(!playing));

  // hover: one tooltip; a term of the objective pauses on the part of the figure it names
  const showTip = (el, text, e) => {
    const r = fig.getBoundingClientRect(), b = el.getBoundingClientRect();
    tip.textContent = text; tip.classList.add('on');
    const w = tip.offsetWidth, cx = e && e.clientX ? e.clientX : b.left + b.width / 2;
    tip.style.left = Math.max(8, Math.min(r.width - w - 8, cx - r.left - w / 2)) + 'px';
    tip.style.top = (b.bottom - r.top + 8) + 'px';
  };
  const HL = { cap: P.adv[3] - 0.2, w: P.adv[3] - 0.2, A: P.adv[3] - 0.2, rho: P.update[3] - 0.4, L: P.update[3] - 0.4 };
  let resume = null;
  const enter = (c, e) => {
    const row = c.closest('.rp-row');
    showTip(row ? row.querySelector('.rp-band') : c, c.dataset.tip, e);
    if (row) { EL.svg.classList.add('foc'); row.classList.add('foc'); }
    if (c.dataset.hl) { held = true; stop(); if (resume == null) resume = t; seek(HL[c.dataset.hl]); fig.dataset.hl = c.dataset.hl; }
  };
  const leave = c => {
    tip.classList.remove('on');
    const row = c.closest('.rp-row');
    if (row) { EL.svg.classList.remove('foc'); row.classList.remove('foc'); }
    if (c.dataset.hl) { delete fig.dataset.hl; held = false; if (resume != null) { seek(resume); resume = null; } run(); }
  };
  fig.addEventListener('pointerover', e => { const c = e.target.closest('[data-tip]'); if (c && fig.contains(c)) enter(c, e); });
  fig.addEventListener('pointerout', e => { const c = e.target.closest('[data-tip]'); if (c && !c.contains(e.relatedTarget)) leave(c); });
  fig.addEventListener('focusin', e => { const c = e.target.closest('[data-tip]'); if (c) enter(c); });
  fig.addEventListener('focusout', e => { const c = e.target.closest('[data-tip]'); if (c) leave(c); });

  const fit = () => { const n = wrap.clientWidth < 640; if (n !== narrow) { narrow = n; build(); } };
  fit(); new ResizeObserver(fit).observe(wrap);
  if (reduce) { seek(P.update[3] - 0.01); btn.hidden = true; return; }
  new IntersectionObserver(es => es.forEach(e => { inView = e.isIntersecting; if (inView) run(); else stop(); }), { threshold: 0.25 }).observe(wrap);
})();
