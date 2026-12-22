/* ---------- RUPO: one RL step on one scene (schematic) ----------
   Time drives everything: t in [0, T) sets what is visible, so the scrubber can seek anywhere.
   After the rollouts, credit is focused at three levels, and the view zooms with it:
   ① trajectory: the eight rollouts as rows; ② turn: one win and one failure, turn by turn;
   ③ token: one turn, token by token. One short caption at a time. */
(() => {
  const fig = document.getElementById('rupoFig');
  if (!fig) return;
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const sgn = (v, d = 2) => { const a = Math.abs(v).toFixed(d); return (+a === 0 ? '±' : v > 0 ? '+' : '−') + a; };
  const cl = v => Math.max(0, Math.min(1, v));
  const ease = v => { v = cl(v); return v * v * (3 - 2 * v); };
  const lerp = (a, b, p) => a + (b - a) * p;

  // stages: key, label, start, end, details (hover the badge)
  const LV = { tj: 'Trajectory', tu: 'Turn', tk: 'Token' };
  const PH = [
    ['sample', 'Sample', 0, 3.0, 'Group size follows each problem’s recent success rate: 8 rollouts, 12 when it is rarely solved. Solved problems get a 3-rollout probe that is not trained on; never-solved problems take at most 12% of the batch. After GRESO.'],
    ['act', 'Act', 3.0, 8.0, 'Each reply is capped at 12K tokens (8K later), each rollout at 48K. Running out of tokens is a failure.'],
    ['tj', 'Trajectory', 8.0, 26.2, 'Which rollouts to learn from. A win counts only if, after the end, the hand is open, 10 still steps pass, the objects are at rest and the goal still holds. Moving or knocking over another object costs −0.15 each, up to −0.30. A group with a win scores 1 or 0; a group with no win scores 0.45 × progress and is kept only if its rollouts got different distances (spread ≥ 0.11, at most 3 per batch). Every group weighs the same. Progress scoring from step 101, after Neso-RL.'],
    ['tu', 'Turn', 26.2, 47.2, 'Which decisions earn credit. Each turn earns 0.45 × the progress it made, clipped to ±0.30. An empty grasp (−0.08) or a wrong-object grasp (−0.12) charges half to the move before; a slip charges the move that lost the grip (−0.12) and the close that made the grasp (−0.06). Finishing too early costs −0.30 and keeps the advantage ≤ −0.20. In failed rollouts, rambling turns cost up to −0.15 and repeats −0.10; a clean first grasp earns +0.10. Progress, blame and grasp terms from step 101.'],
    ['tk', 'Token', 47.2, 60.7, 'Which tokens carry the update. Tool-call tokens weigh 3× reasoning tokens, re-scaled so each chain keeps a mean weight of 1. Images and tool results are inputs and carry no loss. A failed rollout counts at most 1.25× the winners’ length (24,576 tokens if none wins). The baseline is the other rollouts’ reward, weighted by token mass. Wins shorter than the median gain up to +0.15.'],
    ['update', 'Update', 60.7, 65.2, 'The token sum is divided by a constant L = 16,384, not by each rollout’s length (after Dr. GRPO). KL weight 0, MoE router frozen; the next batch is already being collected.'],
  ];
  const P = Object.fromEntries(PH.map(p => [p[0], p]));
  const HOLD = 2.0, T = P.update[3] + HOLD, RATE = 14;
  const TJ = P.tj[2], TU = P.tu[2], TK = P.tk[2], UP = P.update[2];

  // eight rollouts: think units per turn; ev = turn credit [turn, kind, value, half back to the turn before]; p = progress of a failure
  const TRIES = [
    { th: [4, 3, 3, 2, 3], win: 1, ev: [[3, 'pg', 0.14], [5, 'pg', 0.2], [3, 'cg', 0.1]] },
    { th: [5, 4, 5, 3, 4, 3], win: 1, ev: [[2, 'bl', -0.12, 1], [4, 'pg', 0.14], [6, 'pg', 0.2]], why: 'turn 2 grasped the wrong object (half of that charge goes to turn 1); it let go, grasped the right one and won',
      zl: ['reach', 'wrong object', 'let go', 'grasp', 'lift', 'place'], zs: ['reach', 'wrong', 'let go', 'grasp', 'lift', 'place'],
      sn: [{ g: [0.5, 0.55, 0.9], b: [0.25, 0], d: [0.5, 0] }, { g: [0.5, 0.18, 0.42], b: [0.25, 0], d: [0.5, 0.18] }, { g: [0.5, 0.42, 0.9], b: [0.25, 0], d: [0.5, 0] },
        { g: [0.25, 0, 0.55], b: [0.25, 0], d: [0.5, 0] }, { g: [0.45, 0.45, 0.55], b: [0.45, 0.45], d: [0.5, 0] }, { g: [0.83, 0.42, 0.9], b: [0.83, 0], d: [0.5, 0] }] },
    { th: [3, 3, 3, 3, 2, 2], win: 0, ff: 1, p: 0.6, ev: [[1, 'pg', 0.08], [3, 'bl', -0.08, 1], [4, 'pg', 0.14], [5, 'pg', 0.06], [6, 'ff', -0.3]], why: 'turn 1 reached the block; turn 3 closed on nothing (half the charge goes to turn 2); turn 4 grasped it; at turn 6 it said “done”, but the block was not in place',
      zl: ['reach', 'line up', 'empty grasp', 'grasp', 'carry', '“done”'], zs: ['reach', 'line up', 'empty', 'grasp', 'carry', '“done”'],
      sn: [{ g: [0.25, 0.55, 0.9], b: [0.25, 0] }, { g: [0.37, 0.04, 0.9], b: [0.25, 0] }, { g: [0.37, 0.04, 0.1], b: [0.25, 0] },
        { g: [0.25, 0, 0.55], b: [0.25, 0] }, { g: [0.5, 0.45, 0.55], b: [0.5, 0.45] }, { g: [0.6, 0.42, 0.9], b: [0.6, 0] }] },
    { th: [3, 3, 2, 3], win: 1, ev: [[2, 'pg', 0.14], [4, 'pg', 0.2], [2, 'cg', 0.1]], why: 'the shortest win of the group' },
    { th: [9, 11, 12, 14, 13], win: 0, oot: 1, p: 0.2, ev: [[1, 'pg', 0.06], [2, 'rp', -0.15], [3, 'rp', -0.15]], why: 'turns 2 and 3 thought far longer than the group, and it ran out of tokens in turn 4; the rollout stays in the loss as a failure' },
    { th: [5, 4, 4, 4, 3], win: 1, ko: 1, ev: [[3, 'pg', 0.14], [5, 'pg', 0.2]], why: 'it won, but knocked another object over on the way: the whole rollout is charged −0.15' },
    { th: [4, 4, 4, 4, 4, 4], win: 0, end: 1, p: 0.4, ev: [[1, 'pg', 0.08], [2, 'pg', 0.06], [4, 'rp', -0.1], [5, 'rp', -0.1], [6, 'rp', -0.1]], why: 'turns 4–6 repeat the turn before, and it ran out of turns' },
    { th: [4, 4, 3, 4, 4], win: 1, ev: [[3, 'pg', 0.14], [5, 'pg', 0.2], [3, 'cg', 0.1]] },
  ];
  const evAt = (e, row) => e.kind === 'pg' ? TU + 1.4 + 0.5 * (e.t - 1) + 0.12 * row : e.kind === 'bl' ? TU + 5.5 + 0.6 * (row - 1) : e.kind === 'ff' ? TU + 16.0 : TU + 16.4;
  const S0 = TU + 9.0;        // the close-up of the failure's last turn
  const ZT = [1, 2];          // the win and the failure the turn view zooms into
  const ZK = [2, 4];          // the turn the token view zooms into: rollout 3, turn 4
  const BUCKETS = [['always wins', 3, 0.85], ['sometimes', 8, 0.5], ['rarely', 12, 0.22], ['not yet', 8, 0]];
  const PICK = [1, 3];

  const geo = narrow => narrow ? {
    W: 360, H: 444, u: 3.6, st: 4.5, tg: 2.5, uh: 9, x0: 22, wall: 252, rowY: i => 108 + i * 27, rh: 18,
    end: 263, R: 296, A: 343, hdrY: 98, rb: { x: 276, w: 40 }, ax: { x0: 84, x1: 236, y: 323, pw: 20 },
    pool: b => ({ x: 4 + b * 89, ly: 36, ty: 44, ts: 9, tstep: 11, n: 6, gx: 4 + b * 89, gy: 68 }),
    conn: 'M130.5,55 C130.5,80 60,72 60,86',
    loss: { x: 4, y: 344, w: 160, h: 46 }, model: { x: 180, y: 338, w: 176, h: 58 },
    lossToModel: 'M164,367 L178,367',
    loop: 'M268,396 L268,420 L2,420 L2,40', loopLab: [134, 436], wallLab: 330,
    Z: { x0: 2, x1: 358, y0: 92, y1: 332, ph: 114, gap: 10, tw: 0, ty: 13, ly: 26, by: 30, bh: 36, base: 94, sc: 60, gp: 4, fs: 9.5 },
  } : {
    W: 1000, H: 344, u: 6.4, st: 8, tg: 4, uh: 10, x0: 232, wall: 700, rowY: i => 44 + i * 32, rh: 20,
    end: 716, R: 758, A: 824, hdrY: 30, rb: { x: 728, w: 60 }, ax: { x0: 296, x1: 666, y: 300, pw: 30 },
    pool: b => ({ x: 0, ly: 52 + b * 54, ty: 59 + b * 54, ts: 12, tstep: 16, n: 7, gx: 120, gy: 70 + b * 54 }),
    conn: 'M146,113 C190,113 180,166 210,166',
    loss: { x: 858, y: 64, w: 140, h: 52 }, model: { x: 858, y: 150, w: 140, h: 74 },
    lossToModel: 'M928,116 L928,148',
    loop: 'M928,224 L928,326 L64,326 L64,248', loopLab: [496, 318], wallLab: 312,
    Z: { x0: 222, x1: 846, y0: 34, y1: 316, ph: 135, gap: 12, tw: 104, ty: 24, ly: 16, by: 21, bh: 50, base: 106, sc: 92, gp: 8, fs: 10.5 },
  };

  // units of each rollout: 2 image units (look), th think units, 1 tool unit (act); a rollout that hits the wall is cut there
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
    const ev = tr.ev.map(([t, kind, v, back]) => ({ t, kind, v, back: !!back })).filter(e => e.t <= turnX.length);
    return { ...tr, i, units, turnX, ev, endX: x - (g.st - g.u), len: units.length, delay: i * 0.06 };
  });

  // scores (schematic). Trajectory: win 1, fail 0, knock-over −0.15; advantage = own score vs the mean of the other 7.
  // If no rollout had won: 0.45 × progress, compared among the failures. Token: failures weigh at most 1.25× the winners'
  // length; the baseline is weighted by token mass; wins shorter than the median gain up to +0.15.
  const score = rows => {
    const wins = rows.filter(r => r.win), fails = rows.filter(r => !r.win), n = rows.length;
    rows.forEach(r => { r.R = r.win ? 1 - (r.ko ? 0.15 : 0) : 0; });
    const sum = rows.reduce((a, r) => a + r.R, 0);
    rows.forEach(r => { r.A1 = r.R - (sum - r.R) / (n - 1); });
    rows.mean = sum / n;
    fails.forEach(r => { r.Rp = 0.45 * r.p; });
    rows.meanP = fails.reduce((a, r) => a + r.p, 0) / fails.length;
    fails.forEach(r => { r.Ap = r.Rp - fails.filter(q => q !== r).reduce((a, q) => a + q.Rp, 0) / (fails.length - 1); });
    const capPx = 1.25 * wins.reduce((a, r) => a + (r.endX - r.units[0].x), 0) / wins.length;
    rows.forEach(r => { r.alpha = r.win ? 1 : Math.min(1, capPx / (r.endX - r.units[0].x)); r.m = r.len * r.alpha; });
    const ls = wins.map(r => r.len).sort((a, b) => a - b), med = ls[ls.length >> 1], lmin = ls[0], lmax = ls.at(-1);
    rows.forEach(r => {
      const o = rows.filter(q => q !== r), base = o.reduce((a, q) => a + q.m * q.R, 0) / o.reduce((a, q) => a + q.m, 0);
      r.bonus = r.win ? 0.15 * cl((med - r.len) / Math.max(1, med - lmin)) : 0;
      r.A2 = r.R - base + r.bonus;
      r.shortest = r.win && r.len === lmin; r.longest = r.win && r.len === lmax;
    });
    return capPx;
  };
  const credits = r => r.turnX.map((_, j) => { let v = 0; r.ev.forEach(e => { if (e.t === j + 1) v += e.v; if (e.back && e.t - 1 === j + 1) v += e.v / 2; }); return v; });

  const wrap = fig.querySelector('.rp-svg'), sub = fig.querySelector('.rp-sub'), tip = fig.querySelector('.rp-tip');
  const track = fig.querySelector('.rp-track'), btn = document.getElementById('rpPlay');
  const segEnd = k => k === PH.length - 1 ? T : PH[k][3];
  track.innerHTML = PH.map(([key, lab, a], k) => `<span class="rp-seg${LV[key] ? ` lv ${key}` : ''}" style="flex:${(segEnd(k) - a).toFixed(2)} 1 0px"><b><i>${LV[key] ? { tj: 'traj', tu: 'turn', tk: 'token' }[key] : k + 1}</i><em>${lab}</em></b></span>`).join('') + `<i class="rp-hd"></i>`;
  const head = track.querySelector('.rp-hd'), segs = [...track.querySelectorAll('.rp-seg')];
  // the granularity ladder: the same rollout as one piece, cut into turns, cut into tokens; the current level lights
  const lad = fig.querySelector('.rp-lad');
  if (lad) {
    const cut = n => { const g = n > 1 ? (n > 8 ? 1.2 : 2.2) : 0, w = (62 - g * (n - 1)) / n; return [...Array(n)].map((_, k) => `<rect x="${(1 + k * (w + g)).toFixed(2)}" y="1" width="${w.toFixed(2)}" height="12" rx="${n > 8 ? 0.8 : 2.5}"/>`).join(''); };
    lad.innerHTML = [['tj', 'trajectory', 1], ['tu', 'turn', 5], ['tk', 'token', 16]].map(([k, lab, n], j) =>
      `${j ? '<i class="ar">›</i>' : ''}<span class="lv ${k}"><svg viewBox="0 0 64 14" width="64" height="14">${cut(n)}</svg><b>${lab}</b></span>`).join('');
  }
  track.setAttribute('aria-valuemax', T.toFixed(1));
  let G, Z, ROWS, CAP, U = [], ZP = [], ZKB = [], EL = {}, FR = [], FOCUS = [], narrow = null, focK = null;
  let t = 0, last = -1, playing = !reduce, inView = false, held = false, raf = 0, t0 = 0;

  // ---------- a schematic simulator frame: table, plate (the goal), the block, maybe another object, the gripper ----------
  const PL = [0.72, 0.94];
  const scene = (X, Y, W, H, st, big) => {
    const ty = Y + H, bs = Math.min(W * (big ? 0.085 : 0.12), H * 0.34), onP = v => v >= PL[0] && v <= PL[1], f = v => v.toFixed(1);
    const P0 = X + W * PL[0], P1 = X + W * PL[1], pt = big ? 4 : 2;
    let o = `<line class="sn-tb" x1="${f(X)}" x2="${f(X + W)}" y1="${f(ty)}" y2="${f(ty)}"/><rect class="sn-pl" x="${f(P0)}" y="${f(ty - pt)}" width="${f(P1 - P0)}" height="${pt}" rx="1"/>`;
    if (st.trail) o += `<path class="sn-tr" d="${st.trail}"/>`;
    if (st.gh) o += `<rect class="sn-gh" x="${f(X + W * 0.83 - bs / 2)}" y="${f(ty - pt - bs)}" width="${f(bs)}" height="${f(bs)}" rx="${f(bs * 0.12)}"/>`;
    let dw = 0;
    if (st.d) { dw = bs * 0.8; const dh = bs * 1.25, dx = X + W * st.d[0], dz = ty - st.d[1] * H; o += `<rect class="sn-d" x="${f(dx - dw / 2)}" y="${f(dz - dh)}" width="${f(dw)}" height="${f(dh)}" rx="${f(dw * 0.35)}"/>`; }
    const bx = X + W * st.b[0], bz = ty - (onP(st.b[0]) && st.b[1] < 0.01 ? pt : 0) - st.b[1] * H;
    o += `<rect class="sn-b" x="${f(bx - bs / 2)}" y="${f(bz - bs)}" width="${f(bs)}" height="${f(bs)}" rx="${f(bs * 0.12)}"/>`;
    const gx = X + W * st.g[0], tip = ty - st.g[1] * H, fl = bs * 0.95, fw = Math.max(1.4, bs * 0.15), hw = st.g[2] * bs, ph = fw;
    o += `<g class="sn-g"><line x1="${f(gx)}" x2="${f(gx)}" y1="${f(Y - (big ? 18 : 3))}" y2="${f(tip - fl - ph)}"/>
      <rect x="${f(gx - hw - fw)}" y="${f(tip - fl - ph)}" width="${f(2 * hw + 2 * fw)}" height="${f(ph)}" rx="${f(ph / 2)}"/>
      <rect x="${f(gx - hw - fw)}" y="${f(tip - fl)}" width="${f(fw)}" height="${f(fl)}" rx="${f(fw / 2)}"/><rect x="${f(gx + hw)}" y="${f(tip - fl)}" width="${f(fw)}" height="${f(fl)}" rx="${f(fw / 2)}"/></g>`;
    return { s: o, bx, bz, bs, ty, P0, gx, tip: tip - fl - ph };
  };

  // ---------- the turn view: one rollout, its turns as blocks, the credit of each turn as a bar ----------
  const turnPanel = (r, j) => {
    const py = Z.y0 + j * (Z.ph + Z.gap), bx0 = Z.x0 + Z.tw + 10, bx1 = Z.x1 - 10, n = r.turnX.length;
    const bw = (bx1 - bx0 - Z.gp * (n - 1)) / n, bxOf = t => bx0 + (t - 1) * (bw + Z.gp), base = py + Z.base;
    const net = credits(r), labs = narrow ? r.zs : r.zl;
    const title = narrow
      ? `<text class="rp-zti" x="${Z.x0 + 8}" y="${py + Z.ty}">Rollout ${r.i + 1} <tspan class="rp-zwl ${r.win ? 'ok' : 'x'}">${r.win ? '✓' : '✗'}</tspan> <tspan class="rp-zA ${r.A1 >= 0 ? 'p' : 'n'}">Â ${sgn(r.A1)}</tspan></text>`
      : `<text class="rp-zti" x="${Z.x0 + 12}" y="${py + Z.ty}">Rollout ${r.i + 1} <tspan class="rp-zwl ${r.win ? 'ok' : 'x'}">${r.win ? '✓' : '✗'}</tspan></text>
         <text class="rp-zA ${r.A1 >= 0 ? 'p' : 'n'}" x="${Z.x0 + 12}" y="${base + 5}">Â ${sgn(r.A1)}</text>`;
    let s = `<g class="rp-zpn ${r.win ? 'win' : 'fail'}"><rect class="rp-zbg" x="${Z.x0}" y="${py}" width="${Z.x1 - Z.x0}" height="${Z.ph}" rx="8"/>${title}
      <line class="rp-zbase" x1="${bx0 - 4}" x2="${bx1 + 4}" y1="${base}" y2="${base}"/>`;
    const turns = [];
    for (let t = 1; t <= n; t++) {
      const bx = bxOf(t), cx = bx + bw / 2, us = r.units.filter(u => u.turn === t);
      const hb = r.ev.some(e => e.kind === 'bl' && (e.t === t || e.t - 1 === t)), hf = r.ev.some(e => e.kind === 'ff' && e.t === t);
      let g = `<g class="rp-zturn${hb ? ' h-bl' : ''}${hf ? ' h-ff' : ''}${net[t - 1] < 0 ? ' h-neg' : net[t - 1] > 0 ? ' h-pos' : ''}">`;
      g += `<text class="rp-zl" x="${cx}" y="${py + Z.ly}" text-anchor="middle"><tspan class="rp-zmk">✓</tspan> ${esc(labs[t - 1])}</text>`;
      g += `<rect class="rp-zt" x="${bx.toFixed(1)}" y="${py + Z.by}" width="${bw.toFixed(1)}" height="${Z.bh}" rx="4"/>`;
      if (r.sn) g += `<g class="sn">${scene(bx + 5, py + Z.by + (narrow ? 5 : 7), bw - 10, Z.bh - (narrow ? 15 : 19), r.sn[t - 1]).s}</g>`;
      { const uh = narrow ? 4 : 5, uw = Math.min(5, (bw - 10) / us.length - 1.2), ust = uw + 1.2, ux0 = cx - (us.length * ust - 1.2) / 2;
        g += us.map((u, k) => `<rect class="rp-u on ${u.kind}" x="${(ux0 + k * ust).toFixed(1)}" y="${py + Z.by + Z.bh - uh - 3}" width="${uw.toFixed(1)}" height="${uh}" rx="1"/>`).join(''); }
      // credit segments: one per event, stacked from the baseline
      let pos = 0, neg = 0; const segsT = [];
      r.ev.forEach((e, k) => {
        const parts = [];
        if (e.t === t) parts.push(e.v);
        if (e.back && e.t - 1 === t) parts.push(e.v / 2);
        parts.forEach(v => {
          const h = Math.abs(v) * Z.sc, w = Math.max(8, bw * 0.36), y = v > 0 ? base - pos - h : base + neg;
          if (v > 0) pos += h; else neg += h;
          g += `<rect class="rp-zb ${v > 0 ? 'p' : 'n'} k-${e.kind}" data-z="${k}" x="${(cx - w / 2).toFixed(1)}" y="${y.toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}"/>`;
          segsT.push({ k, v, h });
        });
        // half the blame travels back to the move that set the grasp up
        if (e.back && e.t === t && t > 1) {
          const x1 = bxOf(t - 1) + bw / 2, yb = base + Math.abs(e.v) * Z.sc + 6, yb1 = base + Math.abs(e.v / 2) * Z.sc + 6;
          g += `<path class="rp-zbl" data-z="${k}" d="M${cx - 6},${yb} C${cx - 14},${yb + 14} ${x1 + 14},${yb1 + 14} ${x1 + 6},${yb1 + 2}" marker-end="url(#rpAr)"/><text class="rp-zh" data-z="${k}" x="${(cx + x1) / 2}" y="${Math.max(yb, yb1) + 16}" text-anchor="middle">½</text>`;
        }
      });
      g += `<text class="rp-zv" x="${cx}" y="${base}" text-anchor="middle"></text></g>`;
      s += g;
      turns.push({ cx, bw, segs: segsT, rect: [bx, py + Z.by, bw, Z.bh] });
    }
    s += `</g>`;
    return { s, turns, row: r.i, rect: [Z.x0, py, Z.x1 - Z.x0, Z.ph] };
  };

  // ---------- the token view: one turn, its tokens as boxes, the weight of each token as a bar ----------
  const tokenPanel = () => {
    const r = ROWS[ZK[0]], toks = [
      ...(narrow ? [['look', 'image']] : [['look', 'image'], ['look', 'image']]),
      ...(narrow ? ['The', 'block', '…', 'close'] : ['The', 'block', 'is', 'between', 'the', 'jaws', '…', 'close']).map(w => ['think', w]),
      ...['gripper(', '"close"', ')'].map(w => ['act', w]),
    ];
    const cw = narrow ? 5.6 : 6.6, gap = narrow ? 3 : 5, x0 = Z.x0 + (narrow ? 8 : 20), x1 = Z.x1 - (narrow ? 8 : 20);
    let ws = toks.map(([k, w]) => Math.max(narrow ? 20 : 26, w.length * cw + (narrow ? 8 : 14)));
    const tot = ws.reduce((a, b) => a + b, 0) + gap * (toks.length - 1), f = Math.min(1, (x1 - x0) / tot);
    ws = ws.map(w => w * f);
    const ty = Z.y0 + (narrow ? 158 : 186), th = narrow ? 24 : 30, base = ty - 6, unit = narrow ? 30 : 42;
    // weights: think ×1 and tool ×3, re-scaled to a mean of 1 over a chain that is mostly thinking (about 6% tool tokens)
    const mean = 0.94 + 3 * 0.06, wTh = 1 / mean, wAc = 3 / mean;
    let s = `<g class="rp-zp kp"><rect class="rp-zbg" x="${Z.x0}" y="${Z.y0}" width="${Z.x1 - Z.x0}" height="${Z.y1 - Z.y0}" rx="8"/>
      <text class="rp-zti" x="${x0}" y="${Z.y0 + (narrow ? 16 : 26)}">Rollout ${r.i + 1} · turn ${ZK[1]}</text>
      <line class="rp-zbase" x1="${x0}" x2="${x1}" y1="${base}" y2="${base}"/>`;
    let x = x0; const grp = {};
    toks.forEach(([k, w], j) => {
      const bw = ws[j], cx = x + bw / 2;
      (grp[k] = grp[k] || [x, x]); grp[k][1] = x + bw;
      s += `<rect class="rp-tkb ${k}${w === '…' ? ' more' : ''}" x="${x.toFixed(1)}" y="${ty}" width="${bw.toFixed(1)}" height="${th}" rx="4"/><text class="rp-tkt ${k}" x="${cx.toFixed(1)}" y="${ty + th / 2 + 4}" text-anchor="middle">${esc(w)}</text>`;
      if (k !== 'look') {
        const wf = k === 'act' ? wAc : wTh, h = wf * unit, bwid = Math.min(bw - 6, narrow ? 12 : 16);
        s += `<rect class="rp-tb ${k}" x="${(cx - bwid / 2).toFixed(1)}" y="${(base - h).toFixed(1)}" width="${bwid.toFixed(1)}" height="${h.toFixed(1)}" rx="2" style="--s0:${(1 / wf).toFixed(3)}"/>`;
      }
      x += bw + gap;
    });
    const gl = (k, text, cls = '') => `<text class="rp-tg ${k} ${cls}" x="${((grp[k][0] + grp[k][1]) / 2).toFixed(1)}" y="${ty + th + (narrow ? 15 : 20)}" text-anchor="middle">${text}</text>`;
    s += gl('look', 'image') + gl('think', 'thinking') + gl('act', 'tool call');
    const top = k => base - (k === 'act' ? wAc : wTh) * unit - 8;
    s += `<text class="rp-tw w0" x="${((grp.think[0] + grp.act[1]) / 2).toFixed(1)}" y="${base - unit - 8}" text-anchor="middle">×1</text>
      <text class="rp-tw w1 think" x="${((grp.think[0] + grp.think[1]) / 2).toFixed(1)}" y="${top('think')}" text-anchor="middle">×1</text>
      <text class="rp-tw w1 act" x="${((grp.act[0] + grp.act[1]) / 2).toFixed(1)}" y="${top('act')}" text-anchor="middle">×3</text></g>`;
    return s;
  };

  const build = () => {
    G = geo(narrow); Z = G.Z; ROWS = layout(G); CAP = score(ROWS);
    const wins = ROWS.filter(r => r.win).sort((a, b) => a.len - b.len), fails = ROWS.filter(r => !r.win).map(r => r.i);
    const ko = ROWS.find(r => r.ko).i, ff = ROWS.find(r => r.ff).i;
    ROWS.filter(r => !r.win).forEach((r, k) => { r.fk = k; });
    ROWS.forEach(r => { r.hx = narrow ? G.end : (r.oot ? G.wall : r.endX) + 9; });
    FOCUS = [[TJ + 1.9, TJ + 3.4, [ff]], [TJ + 4.9, TJ + 6.9, [ko]], [TK + 6.2, TK + 9.5, fails], [TK + 9.8, TK + 13.5, [wins[0].i, wins.at(-1).i]]];
    // per-row notes: [from, to, text, class]; the last that covers the time wins
    ROWS.forEach(r => {
      const N = r.notes = [];
      if (r.oot) N.push([P.act[2] + r.delay + r.len / RATE, 1e9, 'out of tokens', '']);
      if (!r.win && r.alpha < 0.995) N.push([TK + 6.4, 1e9, `×${r.alpha.toFixed(2)}`, '']);
    });
    const tipOf = r => {
      const c = credits(r).map((v, j) => v ? `turn ${j + 1} ${sgn(v)}` : '').filter(Boolean).join(', ');
      return `Rollout ${r.i + 1}: ${r.win ? `success in ${r.th.length} turns, still in place after it let go and 10 still steps` : 'failure'}${r.why ? `; ${r.why}` : ''}. Trajectory: R = ${r.R.toFixed(2)}, Â = ${sgn(r.A1)}.${c ? ` Turn credit: ${c}.` : ''} Token: Â = ${sgn(r.A2)}${r.bonus > 0.004 ? ` with the short-win bonus +${r.bonus.toFixed(2)}` : ''}${r.alpha < 0.995 ? `, weighed ×${r.alpha.toFixed(2)} by the failure length cap` : ''}.`;
    };
    let s = `<svg viewBox="0 ${narrow ? 6 : 12} ${G.W} ${G.H - (narrow ? 6 : 12)}" class="rp-sv${narrow ? ' nr' : ''}" role="img" aria-label="One RL step: eight rollouts of one problem act; the reward is credited to whole rollouts, then the view zooms into one win and one failure to credit each turn, then into one turn to weigh each token, and the policy is updated">
      <defs><marker id="rpAr" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L8,4 L0,8 z" class="rp-arh"/></marker>
      ${['p', 'n'].map(k => `<marker id="rpA${k}" viewBox="0 0 8 8" refX="5" refY="4" markerWidth="4.2" markerHeight="4.2" orient="auto"><path d="M0,0 L8,4 L0,8 z" class="rp-amk ${k}"/></marker>`).join('')}</defs>`;
    s += `<g class="rp-hdr"><text x="${narrow ? 6 : 0}" y="${narrow ? 20 : G.hdrY}">problems, by success rate</text>${narrow ? '' : `<text x="${G.loss.x}" y="${G.hdrY}">policy</text>`}</g>`;
    // scene pool
    s += BUCKETS.map(([lab, gN, w], b) => {
      const p = G.pool(b);
      const tipText = b === 3 ? `Problems it has not solved yet: ${gN} rollouts each, together at most 12% of the batch.` : `Problems it ${b ? `solves ${lab}` : 'always solves'}: ${gN} rollouts each.`;
      return `<g class="rp-bk b${b}${b === PICK[0] ? ' pk' : ''}" data-tip="${esc(tipText)}">
        <rect class="rp-hit" x="${p.x - 4}" y="${p.ly - 12}" width="${narrow ? 86 : 152}" height="46" rx="6"/>
        <text class="rp-bl" x="${p.x}" y="${p.ly}">${lab}</text>
        ${[...Array(p.n)].map((_, k) => `<rect class="rp-sc${w ? '' : ' nil'}${b === PICK[0] && k === PICK[1] ? ' me' : ''}" x="${p.x + k * p.tstep}" y="${p.ty}" width="${p.ts}" height="${p.ts}" rx="2.5" style="--w:${w}" data-d="${(0.1 + b * 0.12 + k * 0.03).toFixed(2)}"/>`).join('')}
        <text class="rp-g" x="${p.gx}" y="${p.gy}">×${gN}${b === 3 ? `<tspan class="rp-gs"> ≤12%</tspan>` : ''}</text></g>`;
    }).join('');
    s += `<path class="rp-conn" d="${G.conn}" marker-end="url(#rpAr)"/>`;
    // ① the row view: the eight rollouts
    s += `<g class="rp-rv"><g class="rp-hdr"><text class="rp-h8" x="${G.x0}" y="${G.hdrY}">8 rollouts of one problem</text>
<text x="${G.R}" y="${G.hdrY}" text-anchor="middle" class="c3">R</text><text class="rp-wift" x="${G.x0}" y="${G.hdrY}">if none had won</text><text x="${G.A}" y="${G.hdrY}" text-anchor="middle" class="c4">Â</text></g>`;
    if (!narrow) s += `<path class="rp-brk" d="M222,${G.rowY(0) + 2} L214,${G.rowY(0) + 2} L214,${G.rowY(7) + G.rh - 2} L222,${G.rowY(7) + G.rh - 2}"/>`;
    s += `<line class="rp-wall" x1="${G.wall}" x2="${G.wall}" y1="${G.rowY(0) - 8}" y2="${G.rowY(7) + G.rh + 6}"/><text class="rp-wl" x="${G.wall}" y="${G.wallLab}" text-anchor="middle">48K-token budget</text>`;
    s += `<g class="rp-cap"><line x1="${G.x0 + CAP}" x2="${G.x0 + CAP}" y1="${G.rowY(2) - 6}" y2="${G.rowY(6) + G.rh + 4}"/>${narrow ? '' : `<text x="${G.x0 + CAP - 4}" y="${G.rowY(7) + G.rh + 15}" text-anchor="end">1.25× a win</text>`}</g>`;
    const A = G.ax, ax = v => A.x0 + v * (A.x1 - A.x0);
    s += `<g class="rp-ax"><line x1="${A.x0 - A.pw / 2 - 4}" x2="${A.x1 + A.pw / 2 + 4}" y1="${A.y}" y2="${A.y}"/>${[0, 1].map(v => `<line x1="${ax(v)}" x2="${ax(v)}" y1="${A.y - 4}" y2="${A.y + 4}"/>`).join('')}
      <text class="t0" x="${ax(0)}" y="${A.y + 14}" text-anchor="middle">0</text><text class="t0" x="${ax(1)}" y="${A.y + 14}" text-anchor="middle">1</text><text class="t0 al" x="${A.x1 + A.pw / 2 + 10}" y="${A.y + 5}">R</text>
      <text class="t1" x="${ax(0)}" y="${A.y + 14}" text-anchor="middle">0%</text><text class="t1" x="${ax(1)}" y="${A.y + 14}" text-anchor="middle">100%</text></g>`;
    s += `<g class="rp-mean"><line x1="0" x2="0" y1="${G.rowY(0) - 6}" y2="${A.y + 3}"/><text x="0" y="${A.y + 14}" text-anchor="middle">mean</text></g>`;
    s += ROWS.map(r => {
      const y = G.rowY(r.i), cy = y + G.rh / 2, uy = cy - G.uh / 2;
      const ts = r.turnX.map(([a, b]) => `<rect class="rp-ts" x="${(a - 1.6).toFixed(1)}" y="${y + 1.5}" width="${(b - a + 3.2).toFixed(1)}" height="${G.rh - 3}" rx="3"/>`).join('');
      const units = r.units.map(u => `<rect class="rp-u ${u.kind}" x="${u.x.toFixed(1)}" y="${uy}" width="${G.u}" height="${G.uh}" rx="1.4"/>`).join('');
      const x3 = r.i === 0 && !narrow ? r.units.filter(u => u.kind === 'act').map(u => `<text class="rp-x3" x="${(u.x + G.u / 2).toFixed(1)}" y="${y - 2}" text-anchor="middle">×3</text>`).join('') : '';
      const rb = G.rb, by = cy - (narrow ? 4 : 5), bh = narrow ? 8 : 10;
      const bars = `<g class="rp-rbar"><rect class="rp-rbg" x="${rb.x}" y="${by}" width="${rb.w}" height="${bh}" rx="2"/><rect class="rp-rb" x="${rb.x}" y="${by}" width="${rb.w}" height="${bh}" rx="2"/>
        ${r.win && r.bonus > 0.004 ? `<rect class="rp-rbn" x="${(rb.x + rb.w * r.R).toFixed(1)}" y="${by}" width="${(rb.w * r.bonus).toFixed(1)}" height="${bh}" rx="2"/>${narrow ? '' : `<text class="rp-bnl" x="${(rb.x + rb.w * (r.R + r.bonus) + 2).toFixed(1)}" y="${by - 2}">+${r.bonus.toFixed(2)}</text>`}` : ''}</g>`;
      const noteX = r.oot ? G.wall - 4 : r.endX + 22, noteY = r.oot ? y - 3 : cy + 3.5, hx = r.hx, chk = !r.oot && !r.end, fh = narrow ? 6 : 8;
      const flag = chk ? `<g class="rp-flag"><line x1="${hx - 3}" x2="${hx - 3}" y1="${cy + fh - 1}" y2="${cy - fh}"/><path d="M${hx - 3},${cy - fh} l${narrow ? 7 : 10},${fh * 0.45} l-${narrow ? 7 : 10},${fh * 0.45} z"/></g>` : '';
      const dots = chk ? `<g class="rp-dots">${[...Array(10)].map((_, k) => `<rect x="${(hx + (narrow ? 7 : 11) + k * (narrow ? 3.2 : 6.2)).toFixed(1)}" y="${cy - (narrow ? 3 : 4)}" width="${narrow ? 2.2 : 4}" height="${narrow ? 6 : 8}" rx="1"/>`).join('')}</g>` : '';
      // ② the whole rollout as one block on the score line: where it sits is its reward R, the arrow from the mean is Â
      const pr = G.rh / 2, PW = A.pw;
      const scv = `<g class="rp-scv" style="display:none">
        ${r.p != null ? `<rect class="rp-trl" x="${ax(0)}" y="${y + G.rh - 1}" width="0" height="4" rx="2"/><text class="rp-pct" x="${ax(r.p)}" y="${y - 3}" text-anchor="middle">${Math.round(r.p * 100)}%</text>` : ''}
        ${r.ko ? `<g class="rp-kseg"><rect class="gh" x="${ax(1) - PW / 2}" y="${y}" width="${PW}" height="${G.rh}" rx="${pr}"/><rect class="br" x="${ax(0.85)}" y="${cy - 2.5}" width="${(ax(1) - ax(0.85)).toFixed(1)}" height="5" rx="2"/><text x="${((ax(0.85) + ax(1)) / 2).toFixed(1)}" y="${y - 3}" text-anchor="middle">−0.15</text></g>` : ''}
        <line class="rp-arw" x1="0" x2="0" y1="${cy}" y2="${cy}"/>
        <rect class="rp-pl" x="0" y="${y}" width="0" height="${G.rh}" rx="4"/>
        <text class="rp-plt ${r.win ? 'ok' : 'x'}" x="0" y="${cy + 4}" text-anchor="middle">${r.win ? '✓' : '✗'}</text>
        <text class="rp-arv" x="0" y="${cy + 4}"></text></g>`;
      return `<g class="rp-row${r.win ? ' win' : ' fail'}${r.oot ? ' oot' : ''}${r.ff ? ' ff' : ''}" data-tip="${esc(tipOf(r))}">
        <rect class="rp-band" x="${G.x0 - 4}" y="${y}" width="${G.wall - G.x0 + 4}" height="${G.rh}" rx="4"/>
        <text class="rp-rn" x="${G.x0 - (narrow ? 8 : 26)}" y="${cy + 3.5}" text-anchor="end">${r.i + 1}</text>
        ${ts}<g class="rp-us" style="--al:${r.alpha.toFixed(3)}">${units}</g>
        <rect class="rp-nx" x="0" y="${uy - 1}" width="${G.u + 2}" height="${G.uh + 2}" rx="2" style="display:none"/>${x3}
        ${narrow ? '' : `<text class="rp-note" x="${noteX}" y="${noteY}" text-anchor="${r.oot ? 'end' : 'start'}"></text>`}
        ${flag}${dots}<text class="rp-end ${r.win ? 'ok' : 'x'}" x="${hx}" y="${cy + 4.5}" text-anchor="middle">${r.win ? '✓' : '✗'}</text>
        ${bars}
        <text class="rp-A" x="${G.A}" y="${cy + 4}" text-anchor="middle"></text>
        ${scv}<rect class="rp-hit" x="${G.x0 - 16}" y="${y - 4}" width="${G.A + 24 - G.x0}" height="${G.rh + 8}"/></g>`;
    }).join('') + `</g>`;
    // ② the turn view and ③ the token view
    ZP = ZT.map((i, j) => turnPanel(ROWS[i], j));
    s += `<g class="rp-zp tp">${ZP.map(p => p.s).join('')}</g>` + tokenPanel();
    s += `<g class="rp-zp sp"><rect class="rp-zbg" x="${Z.x0}" y="${Z.y0}" width="${Z.x1 - Z.x0}" height="${Z.y1 - Z.y0}" rx="8"/>
      <text class="rp-zti" x="${Z.x0 + (narrow ? 8 : 20)}" y="${Z.y0 + (narrow ? 16 : 26)}">Rollout ${ROWS[ZT[1]].i + 1} · turn 6 <tspan class="rp-zwl x">✗</tspan></text><g class="rp-snb"></g></g>`;
    // the policy side
    const L = G.loss, M = G.model;
    s += `<g class="rp-loss" data-tip="Every token of every rollout adds its weighted term; the sum is divided by a constant L = 16,384 tokens, so a long rollout is not averaged away.">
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
      <g class="rp-pts">${ROWS.map(r => [0, 1, 2].map(j => `<circle r="${narrow ? 2.6 : 3.4}" class="rp-pt ${r.A2 >= 0 ? 'p' : 'n'}" data-r="${r.i}" data-j="${j}" style="opacity:0"/>`).join('')).join('')}</g>
      <rect class="rp-zf" rx="8" style="opacity:0"/></svg>`;
    wrap.innerHTML = s;
    const svg = wrap.firstElementChild;
    EL = { snb: svg.querySelector('.rp-snb'), mean: svg.querySelector('.rp-mean'), svg, tiles: [...svg.querySelectorAll('.rp-sc')], conn: svg.querySelector('.rp-conn'), loop: svg.querySelector('.rp-loop'), rows: [...svg.querySelectorAll('.rp-row')], pts: [...svg.querySelectorAll('.rp-pt')], zf: svg.querySelector('.rp-zf') };
    EL.connLen = EL.conn.getTotalLength(); EL.loopLen = EL.loop.getTotalLength();
    EL.conn.style.strokeDasharray = EL.connLen; EL.loop.style.strokeDasharray = EL.loopLen;
    U = ROWS.map((r, i) => {
      const g = EL.rows[i];
      const ev = r.ev.map(e => ({ ...e, at: evAt(e, i), on: false }));
      return { r, g, ev, us: [...g.querySelectorAll('.rp-u')], ts: [...g.querySelectorAll('.rp-ts')].map(el => ({ el, v: 0 })), nx: g.querySelector('.rp-nx'), band: g.querySelector('.rp-band'),
        note: g.querySelector('.rp-note'), rb: g.querySelector('.rp-rb'), scv: g.querySelector('.rp-scv'), pl: g.querySelector('.rp-pl'), plt: g.querySelector('.rp-plt'), arw: g.querySelector('.rp-arw'), arv: g.querySelector('.rp-arv'), trl: g.querySelector('.rp-trl'), sk: '', A: g.querySelector('.rp-A'), dots: [...g.querySelectorAll('.rp-dots rect')], shown: -1, nd: -1, nk: null, ak: null };
    });
    // turn panels: each credit segment lights at its event's time; the value under each turn follows
    const pg = [...svg.querySelectorAll('.rp-zpn')];
    ZP.forEach((p, j) => {
      const r = ROWS[p.row], o = U[p.row];
      p.els = [...pg[j].querySelectorAll('[data-z]')].map(el => ({ el, e: o.ev[+el.dataset.z], on: null }));
      const labs = [...pg[j].querySelectorAll('.rp-zl')];
      p.vals = [...pg[j].querySelectorAll('.rp-zv')].map((el, k) => ({ el, lab: labs[k], mk: labs[k].querySelector('.rp-zmk'), t: p.turns[k], key: null }));
      p.base = p.rect[1] + Z.base; p.r = r;
    });
    // zoom frames: the box that grows from what is zoomed into the view that replaces it
    const area = [Z.x0, Z.y0, Z.x1 - Z.x0, Z.y1 - Z.y0];
    const rowsBox = [G.x0 - 10, G.rowY(ZT[0]) - 6, G.A + 30 - G.x0, G.rowY(ZT[1]) + G.rh + 12 - G.rowY(ZT[0])];
    const kb = ZP[ZT.indexOf(ZK[0])].turns[ZK[1] - 1].rect, rt = ROWS[ZK[0]].turnX[ZK[1] - 1];
    const lb = ZP[1].turns[5].rect;
    FR = [[TU, rowsBox, area, 'tu'], [S0, lb, area, 'tu'], [S0 + 6.0, area, lb, 'tu'], [TK, kb, area, 'tk'], [TK + 5.5, area, [rt[0] - 3, G.rowY(ZK[0]) - 3, rt[1] - rt[0] + 6, G.rh + 6], 'tk']];
    // ratio filter: a few reasoning tokens get dropped in the update (fixed, so every replay matches)
    U.forEach((o, i) => o.us.forEach((el, k) => { if ((i * 37 + k * 11) % 47 === 5 && o.r.units[k].kind === 'think') el.classList.add('dr'); }));
    measure(); last = -1; focK = null; draw(t, true);
  };

  // the caption line keeps the height of its tallest caption, so the figure never jumps
  const phaseAt = x => { for (let k = PH.length - 1; k >= 0; k--) if (x >= PH[k][2]) return k; return 0; };
  const subOf = ph => `<span class="rp-lvb ${LV[ph[0]] ? ph[0] : 'nb'}" tabindex="0" data-tip="${esc(ph[4])}">${ph[1]}</span>`;
  const measure = () => {
    sub.style.minHeight = ''; let h = 0;
    PH.forEach(ph => { sub.innerHTML = subOf(ph); h = Math.max(h, sub.offsetHeight); });
    sub.style.minHeight = h + 'px';
  };

  // ---------- one frame ----------
  const win = (x, a, b) => x >= a && x < b;
  const draw = (x, force) => {
    const k = phaseAt(x), ph = PH[k], svg = EL.svg;
    if (k !== last || force) {
      last = k;
      segs.forEach((el, j) => { el.classList.toggle('on', j === k); el.classList.toggle('done', j < k); });
      svg.dataset.ph = ph[0]; fig.dataset.ph = ph[0];
      sub.innerHTML = subOf(ph);
    }
    // focus: the rollouts a caption is about stay bright
    const f = FOCUS.find(([a, c]) => win(x, a, c)), fk = f ? f.join('|') : '';
    if (fk !== focK) { focK = fk; svg.classList.toggle('fo', !!f); U.forEach((o, i) => o.g.classList.toggle('fx', !!f && f[2].includes(i))); }
    // sample: tiles appear, the picked scene lights, the connector draws
    EL.tiles.forEach(el => { el.style.opacity = String(0.12 + 0.88 * ease((x - +el.dataset.d) / 0.3)); });
    svg.classList.toggle('pick', x >= 1.1);
    EL.conn.style.strokeDashoffset = String(EL.connLen * (1 - ease((x - 1.4) / 0.7)));
    svg.classList.toggle('cn', x >= 1.4);
    const a0 = P.act[2], WIF0 = TJ + 11.2, WIF1 = TJ + 15.8, wif = win(x, WIF0, WIF1);
    const A = G.ax, ax = v => A.x0 + v * (A.x1 - A.x0), PW = A.pw;
    const mx = ax(lerp(ROWS.mean, ROWS.meanP, ease((x - TJ - 12.9) / 0.6)));
    U.forEach(o => {
      const r = o.r, n = Math.max(0, Math.min(r.len, Math.floor((x - a0 - r.delay) * RATE)));
      if (n !== o.shown) { o.us.forEach((el, j) => el.classList.toggle('on', j < n)); o.shown = n; }
      const streaming = x >= a0 && n < r.len && x < TJ;
      o.nx.style.display = streaming ? '' : 'none';
      if (streaming) o.nx.setAttribute('x', (r.units[n].x - 1).toFixed(1));
      const done = n >= r.len && x >= a0, tEnd = a0 + r.delay + r.len / RATE;
      o.g.classList.toggle('done', done);
      o.g.classList.toggle('hit', !!r.oot && done && x < tEnd + 1.2);
      // ① a rollout that said "done" lets go and waits 10 still steps, then it is judged
      const cs = TJ + 0.5 + 0.12 * r.i, nd = o.dots.length ? Math.max(0, Math.min(10, Math.floor((x - cs) / 0.12) + 1)) : 0;
      if (nd !== o.nd) { o.dots.forEach((d, j) => d.classList.toggle('on', j < nd)); o.nd = nd; }
      o.g.classList.toggle('fl', x >= TJ + 0.15 + 0.06 * r.i);
      o.g.classList.toggle('ck', x >= cs && x < cs + (o.dots.length ? 1.3 : 0));
      o.g.classList.toggle('res', x >= (o.dots.length ? cs + 1.3 : TJ + 0.3));
      // ② each rollout shrinks into one block that slides to its reward on the score line; the mean drops in; arrows from it are Â.
      //    If no rollout had won, the wins step aside and the failures slide out by how far they got.
      const sh = ease((x - TJ - 3.6 - 0.05 * r.i) / 0.9) - ease((x - WIF1 - 0.04 * r.i) / 0.9);
      const pos = r.win ? 1 - (r.ko ? 0.15 * ease((x - TJ - 5.3) / 0.7) : 0) : r.p * ease((x - TJ - 11.8 - 0.1 * r.fk) / 1.0);
      o.g.classList.toggle('sc', sh > 0.1);
      o.g.classList.toggle('gone', wif && !!r.win);
      o.g.classList.toggle('wif', wif && !r.win && x >= TJ + 11.8);
      o.g.classList.toggle('pc', wif && !r.win && x >= TJ + 12.9);
      o.g.classList.toggle('k1', !!r.ko && x >= TJ + 5.2); o.g.classList.toggle('k2', !!r.ko && x >= TJ + 7.0);
      if (sh > 0.01) {
        const sx0 = G.x0 - 4, sx1 = (r.oot ? G.wall : r.endX + 4), pc = ax(pos);
        const cx = lerp((sx0 + sx1) / 2, pc, sh), w = lerp(sx1 - sx0, PW, sh);
        let g = 0, val = 0;
        if (x < WIF0) { g = ease((x - TJ - 7.6 - 0.12 * r.i) / 0.5); val = r.A1; }
        else if (wif && !r.win) { g = ease((x - TJ - 13.6 - 0.15 * r.fk) / 0.5); val = r.Ap; }
        const d = pc - mx, far = Math.abs(d) > PW / 2 + 3, tip = pc - Math.sign(d) * (PW / 2 + 3);
        const k = `${cx.toFixed(1)}|${w.toFixed(1)}|${g.toFixed(3)}|${mx.toFixed(1)}|${sh > 0.85}`;
        if (k !== o.sk) {
          o.sk = k; o.scv.style.display = '';
          o.pl.setAttribute('x', (cx - w / 2).toFixed(1)); o.pl.setAttribute('width', w.toFixed(1));
          o.pl.setAttribute('rx', lerp(4, G.rh / 2, sh).toFixed(1)); o.pl.style.fillOpacity = Math.min(1, sh * 1.4).toFixed(2);
          o.plt.setAttribute('x', cx.toFixed(1)); o.plt.classList.toggle('on', sh > 0.85);
          if (o.trl) o.trl.setAttribute('width', Math.max(0, pc - ax(0)).toFixed(1));
          const on = g > 0.02 && far && sh > 0.9, sg = d >= 0 ? 'p' : 'n';
          o.arw.setAttribute('x1', mx.toFixed(1)); o.arw.setAttribute('x2', (mx + (tip - mx) * g).toFixed(1));
          o.arw.setAttribute('class', `rp-arw ${sg}${on ? ' on' : ''}`); o.arw.setAttribute('marker-end', `url(#rpA${sg})`);
          const sv = g >= 0.9 && sh > 0.9;
          o.arv.textContent = sv ? sgn(val) : '';
          o.arv.setAttribute('x', (d >= -1 ? pc + PW / 2 + 6 : pc - PW / 2 - 6).toFixed(1)); o.arv.setAttribute('text-anchor', d >= -1 ? 'start' : 'end');
          o.arv.setAttribute('class', `rp-arv ${val >= 0 ? 'p' : 'n'}${sv ? ' on' : ''}`);
        }
      } else if (o.sk) { o.sk = ''; o.scv.style.display = 'none'; }
      // back in the row view: R as a bar, Â as a number and a tint; the token stage refines Â
      const sR = x >= TJ + 16.7 + 0.05 * r.i, sA = x >= TJ + 17.0 + 0.05 * r.i, a2 = x >= TK + 9.8 + 0.06 * r.i;
      const Av = a2 ? r.A2 : r.A1;
      o.g.classList.toggle('rs', sR); o.g.classList.toggle('bn', x >= TK + 9.8);
      const ak = `${sR}|${sA}|${a2}`;
      if (ak !== o.ak) {
        o.ak = ak;
        o.rb.style.transform = `scaleX(${sR ? Math.max(0.0001, r.R) : 0.0001})`;
        o.A.textContent = sA ? sgn(Av) : '';
        o.A.setAttribute('class', `rp-A ${Av >= 0 ? 'p' : 'n'}${a2 ? ' a2' : ''}`);
        o.g.classList.toggle('sA', sA);
        o.band.setAttribute('class', `rp-band ${Av >= 0 ? 'p' : 'n'}`);
        o.band.style.setProperty('--a', Math.min(0.34, 0.1 + 0.3 * Math.abs(Av)).toFixed(3));
      }
      // turn credit, once the turn view has shown it, tints the turns of every row
      o.ev.forEach(e => { e.on = x >= e.at; });
      o.ts.forEach((s, j) => {
        let v = 0; o.ev.forEach(e => { if (!e.on) return; if (e.t === j + 1) v += e.v; if (e.back && e.t - 1 === j + 1) v += e.v / 2; });
        if (v !== s.v) { s.v = v; s.el.style.fill = v ? `rgba(${v > 0 ? '77,122,28' : '180,72,58'},${Math.min(0.36, 0.1 + 0.9 * Math.abs(v)).toFixed(2)})` : ''; }
      });
      if (o.note) {
        let st = null; r.notes.forEach(q => { if (x >= q[0] && x < q[1]) st = q; });
        const key = st ? st[2] : '';
        if (key !== o.nk) { o.nk = key; o.note.textContent = key; o.note.setAttribute('class', `rp-note${st ? ' on' : ''}${st && st[3] ? ' ' + st[3] : ''}`); }
      }
    });
    // ② the turn view: segments grow as their events come; the value under each turn follows
    ZP.forEach(p => {
      p.els.forEach(q => { const on = x >= q.e.at; if (on !== q.on) { q.on = on; q.el.classList.toggle('on', on); } });
      p.vals.forEach(q => {
        let v = 0, pos = 0, neg = 0;
        q.t.segs.forEach(sg => { if (U[p.row].ev[sg.k].on) { v += sg.v; if (sg.v > 0) pos += sg.h; else neg += sg.h; } });
        const any = q.t.segs.some(sg => U[p.row].ev[sg.k].on), key = any ? v.toFixed(2) : '';
        if (key !== q.key) {
          q.key = key; q.el.textContent = any ? sgn(v) : '';
          q.el.setAttribute('class', `rp-zv${any ? ' on' : ''} ${v >= 0 ? 'p' : 'n'}`);
          const m = any && v > 0.001 ? 'ok' : any && v < -0.001 ? 'x' : '';
          q.lab.setAttribute('class', `rp-zl${m ? ' ' + m : ''}`); q.mk.textContent = m === 'x' ? '✗' : '✓';
          const w = Math.max(8, q.t.bw * 0.36);
          q.el.setAttribute('x', (v >= 0 ? q.t.cx : q.t.cx + w / 2 + 4).toFixed(1));
          q.el.setAttribute('text-anchor', v >= 0 ? 'middle' : 'start');
          q.el.setAttribute('y', (v >= 0 ? p.base - pos - 6 : p.base + Math.max(neg / 2 + 4, 10)).toFixed(1));
        }
      });
    });
    // the close-up: it carries the block almost to the plate, calls finish, lets go; the block lands just short
    const zs = win(x, S0 + 0.8, S0 + 6.3);
    svg.classList.toggle('zs', zs);
    if (zs) {
      const mv = ease((x - S0 - 1.3) / 1.4), op = ease((x - S0 - 3.4) / 0.25), fall = cl((x - S0 - 3.6) / 0.35);
      const gxv = lerp(0.48, 0.6, mv), bz = 0.45 * (1 - fall * fall), st = { g: [gxv, 0.45 + 0.1 * op, lerp(0.55, 0.95, op)], b: [gxv, bz], gh: x >= S0 + 4.1 };
      const key = `${gxv.toFixed(3)}|${bz.toFixed(3)}|${op.toFixed(2)}|${x >= S0 + 2.9}|${x >= S0 + 4.1}|${x >= S0 + 4.4}`;
      if (key !== EL.snk) {
        EL.snk = key;
        const X = Z.x0 + (narrow ? 18 : 70), W = Z.x1 - Z.x0 - (narrow ? 36 : 140), Y = Z.y0 + (narrow ? 62 : 70), H = Z.y1 - Y - (narrow ? 34 : 40);
        const sx = X + W * 0.25, sy = Y + H, cxp = X + W * gxv, cyp = Y + H - 0.45 * H * (1 - fall * fall);
        st.trail = `M${sx.toFixed(1)},${sy.toFixed(1)} Q${(sx + 10).toFixed(1)},${(Y + H * 0.2).toFixed(1)} ${cxp.toFixed(1)},${(cyp - 4).toFixed(1)}`;
        const sc = scene(X, Y, W, H, st, true);
        let o = `<rect class="sn-st" x="${(sx - sc.bs / 2).toFixed(1)}" y="${(sy - sc.bs).toFixed(1)}" width="${sc.bs.toFixed(1)}" height="${sc.bs.toFixed(1)}" rx="3"/>` + sc.s;
        if (x >= S0 + 2.9) { const fx = sc.gx + 12, fy = Y - (narrow ? 22 : 16); o += `<g class="sn-fin"><rect x="${fx.toFixed(1)}" y="${fy.toFixed(1)}" width="${narrow ? 64 : 76}" height="${narrow ? 20 : 24}" rx="5"/><text x="${(fx + (narrow ? 32 : 38)).toFixed(1)}" y="${(fy + (narrow ? 14 : 16.5)).toFixed(1)}" text-anchor="middle">finish()</text></g>`; }
        if (x >= S0 + 4.4) {
          const g0 = sc.bx + sc.bs / 2 + 3, g1 = sc.P0 - 3, gy = sc.ty + (narrow ? 12 : 16);
          o += `<g class="sn-gap"><path d="M${g0.toFixed(1)},${(gy - 5).toFixed(1)} L${g0.toFixed(1)},${(gy + 5).toFixed(1)} M${g0.toFixed(1)},${gy.toFixed(1)} L${g1.toFixed(1)},${gy.toFixed(1)} M${g1.toFixed(1)},${(gy - 5).toFixed(1)} L${g1.toFixed(1)},${(gy + 5).toFixed(1)}"/>
            <text x="${sc.bx.toFixed(1)}" y="${(sc.bz - sc.bs - 10).toFixed(1)}" text-anchor="middle">✗</text></g>`;
        }
        EL.snb.innerHTML = o;
      }
    } else if (EL.snk) { EL.snk = ''; }
    // the view: rows, then the turn view, then the token view, then rows again
    svg.classList.toggle('zm', win(x, TU + 0.5, TK + 6.0));
    svg.classList.toggle('zt', win(x, TU + 0.9, TK + 0.6) && !win(x, S0 + 0.6, S0 + 6.4));
    svg.classList.toggle('zk', win(x, TK + 0.9, TK + 5.8));
    svg.classList.toggle('zk2', x >= TK + 2.6);
    svg.classList.toggle('zb2', win(x, TU + 5.0, TU + 9.0));
    svg.classList.toggle('zb3', win(x, TU + 15.5, TU + 18.0));
    svg.classList.toggle('zh', win(x, TU + 18.0, TK));
    const fr = FR.find(([a]) => win(x, a, a + 1.4));
    if (fr) {
      const p = ease((x - fr[0]) / 0.9), [s0, s1] = [fr[1], fr[2]];
      EL.zf.setAttribute('x', lerp(s0[0], s1[0], p).toFixed(1)); EL.zf.setAttribute('y', lerp(s0[1], s1[1], p).toFixed(1));
      EL.zf.setAttribute('width', lerp(s0[2], s1[2], p).toFixed(1)); EL.zf.setAttribute('height', lerp(s0[3], s1[3], p).toFixed(1));
      EL.zf.setAttribute('class', `rp-zf ${fr[3]}`);
      EL.zf.style.opacity = String(Math.min(1, 1 - (x - fr[0] - 0.9) / 0.5));
    } else if (EL.zf.style.opacity !== '0') EL.zf.style.opacity = '0';
    // the group mean: drawn once advantages appear, it moves when the failures are scored by progress
    svg.classList.toggle('mn', win(x, TJ + 7.0, WIF1)); svg.classList.toggle('wifh', wif);
    svg.classList.toggle('scm', win(x, TJ + 3.8, WIF1 + 0.5)); svg.classList.toggle('rcol', x >= TJ + 16.7);
    if (EL.mean._x !== mx) { EL.mean._x = mx; EL.mean.style.transform = `translateX(${mx.toFixed(1)}px)`; }
    svg.classList.toggle('hit', U.some(o => o.g.classList.contains('hit')));
    svg.classList.toggle('chk', x >= TJ);
    // ③ back in the row view: tool calls stay tall, the failure cap dims long failures, the shortest and longest wins compare
    svg.classList.toggle('w3', x >= TK + 6.0);
    svg.classList.toggle('cap', x >= TK + 6.2);
    svg.classList.toggle('cmp', win(x, TK + 9.8, TK + 13.5));
    svg.classList.toggle('drop', x >= UP + 0.2);
    // update: weighted tokens flow into the loss, the loss fills, the policy steps, the loop closes
    const u0 = UP + 0.6;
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
    { const el = segs[k]; head.style.left = (el.offsetLeft + el.offsetWidth * cl((x - ph[2]) / (segEnd(k) - ph[2]))).toFixed(1) + 'px'; }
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
  const at = e => {
    const px = e.clientX - track.getBoundingClientRect().left;
    let k = segs.findIndex(el => px < el.offsetLeft + el.offsetWidth + 1.5); if (k < 0) k = segs.length - 1;
    const el = segs[k], a = PH[k][2]; return a + (segEnd(k) - a) * cl((px - el.offsetLeft) / el.offsetWidth);
  };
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
  const HL = { cap: TK + 8.8, w: TK + 5.0, A: TK + 13.0, rho: P.update[3] - 0.4, L: P.update[3] - 0.4 };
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

  let fw = 0;
  const fit = () => {
    const n = wrap.clientWidth < 640;
    if (n !== narrow) { narrow = n; fw = wrap.clientWidth; build(); }
    else if (Math.abs(wrap.clientWidth - fw) > 4) { fw = wrap.clientWidth; measure(); last = -1; draw(t, true); }
  };
  fit(); new ResizeObserver(fit).observe(wrap);
  if (reduce) { seek(P.update[3] - 0.01); btn.hidden = true; return; }
  new IntersectionObserver(es => es.forEach(e => { inView = e.isIntersecting; if (inView) run(); else stop(); }), { threshold: 0.25 }).observe(wrap);
})();
