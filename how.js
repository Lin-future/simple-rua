/* How it works: three real rounds of the drawer run, stage by stage, then the RL loop. */
{
  const $ = s => document.querySelector(s);
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const fig = $('#howFig');
  if (fig) {
    // [turn, what it does, what it sees, think quotes [from, to], call text, receipt cut]
    const ROUNDS = [
      [2, 'finds the handle', 'the crop it zoomed into on the turn before', [['I can see two rose-colored handles', '(~150, 232).'], ['the lower handle pixel in agentview', 'Let me run locate at that point.']],
        'locate(cam="agentview", x=359, y=442)', r => r.split(' | ')[0].replace(/\n/g, ' ')],
      [3, 'moves in front of it', 'the reply to its last call: the handle located in 3D', [['Risk: colliding with the cabinet front', '4 cm in front.'], ['Execute move_to pre-grasp now.', 'Execute move_to pre-grasp now.']],
        'move_to(xyz_cm=[39.5, 24.1, 4.5], rpy_deg=[0, 0, 0])', r => r],
      [18, 'grips the handle', 'both camera views: fixed camera, and the wrist camera between the fingers', [["The handle's y is probably", 'between them.'], ['Close the gripper now', 'If not held, adjust.']],
        'gripper(action="close")', r => r],
    ];
    const TOOLS = [['look', ['perceive', 'locate', 'zoom']], ['act', ['move_to', 'move_by', 'home', 'wait']], ['grip', ['gripper']], ['end', ['finish']]];
    const BOTS = [['media/clips/libero_goal_win_1.jpg', 'Franka arm', 'LIBERO, where it trained'], ['media/clips/robotwin_win_2.jpg', 'Two arms', 'RoboTwin 2.0, RoboDojo'], ['media/wall/real_drawer.jpg', 'Unitree G1-D', 'real robot, this run']];
    $('#hwTools').innerHTML = TOOLS.map(([g, ts]) => ts.map(t => `<i class="${g}" data-t="${t}">${t}</i>`).join('')).join('');
    $('#hwBots').innerHTML = BOTS.map(([im, a, b], k) => `<li class="${k === 2 ? 'on' : ''}"><img src="${im}" alt=""><span><b>${a}</b><small>${b}</small></span></li>`).join('');
    const stages = [...document.querySelectorAll('#hwStages li')];
    const cells = [...fig.querySelectorAll('.hwact [data-s]')];
    const img = $('#hwImg'), think = $('#hwThink'), call = $('#hwCall'), reply = $('#hwReply'), loop = $('#hwLoop'), btn = $('#hwPlay');
    let R = [], k = 0, timers = [], raf = 0, playing = !reduce, inView = false, started = false;

    const setStage = s => {
      stages.forEach((li, i) => { li.classList.toggle('on', i === s); li.classList.toggle('done', i < s); });
      cells.forEach(c => { const v = +c.dataset.s; c.classList.toggle('on', v <= s); c.classList.toggle('hwnow', v === s); });
      loop.classList.toggle('on', s >= 5);
      const bar = document.querySelector('#hwRound button.on u'); if (bar) bar.style.setProperty('--p', Math.min(1, s / 5).toFixed(2));
    };
    const typeInto = (el, html, text, ms, done) => {
      cancelAnimationFrame(raf);
      if (reduce) { el.innerHTML = html(text); done && done(); return; }
      const t0 = performance.now(), n = text.length;
      const step = now => {
        const m = Math.min(n, Math.floor((now - t0) / ms * n));
        el.innerHTML = html(text.slice(0, m)) + (m < n ? '<span class="cursor"></span>' : '');
        if (m < n) raf = requestAnimationFrame(step); else done && done();
      };
      raf = requestAnimationFrame(step);
    };
    const later = (ms, f) => timers.push(setTimeout(f, ms));
    const clear = () => { timers.forEach(clearTimeout); timers = []; cancelAnimationFrame(raf); };

    function show(i, animate) {
      clear();
      k = (i + R.length) % R.length;
      const r = R[k];
      $('#hwRound').innerHTML = R.map((x, j) => `<button type="button" role="tab" aria-selected="${j === k}" class="${j < k ? 'past' : j === k ? 'on' : ''}" data-i="${j}"><i>turn ${x.turn}</i><b>${esc(x.label)}</b><u style="--p:${j < k ? 1 : 0}"></u></button>`).join('');
      $('#hwTn').textContent = r.turn; $('#hwGoal').textContent = r.label;
      const act = fig.querySelector('.hwact'); act.classList.remove('swap'); void act.offsetWidth; act.classList.add('swap');
      fig.querySelectorAll('#hwTools i').forEach(t => t.classList.toggle('lit', t.dataset.t === r.tool));
      img.src = r.img; $('#hwSee').textContent = 'What it sees: ' + r.see;
      const quote = r.quote.map(q => `“${q}”`).join(' … ');
      if (!animate) {
        think.innerHTML = esc(quote); call.textContent = r.call;
        reply.innerHTML = `<span class="st">${esc(r.status)}</span>${esc(r.receipt)}`;
        setStage(5); return;
      }
      think.innerHTML = ''; call.textContent = ''; reply.innerHTML = '';
      setStage(0);
      later(900, () => {
        setStage(1);
        typeInto(think, esc, quote, Math.max(1600, quote.length * 14), () => later(450, () => {
          setStage(2); call.textContent = r.call;
          later(1100, () => {
            setStage(3);
            typeInto(reply, s => `<span class="st">${esc(r.status)}</span>${esc(s)}`, r.receipt, Math.max(900, r.receipt.length * 12), () => later(500, () => {
              setStage(4);
              later(1500, () => { setStage(5); later(1700, () => { if (playing && inView) show(k + 1, true); }); });
            }));
          });
        }));
      });
    }

    const run = () => { if (!started && R.length && inView && playing) { started = true; show(k, true); } };
    btn.addEventListener('click', () => {
      playing = !playing; btn.textContent = playing ? 'Pause' : 'Play';
      if (playing) { started = true; show(k, true); } else { clear(); show(k, false); }
    });
    $('#hwRound').addEventListener('click', e => {
      const b = e.target.closest('button'); if (!b) return;
      show(+b.dataset.i, playing && !reduce);
    });
    if ('IntersectionObserver' in window) new IntersectionObserver(es => es.forEach(e => {
      inView = e.isIntersecting;
      if (inView) run(); else if (started && playing) { clear(); started = false; show(k, false); }
    }), { threshold: 0.25 }).observe(fig.querySelector('.hwact'));
    else inView = true;

    fetch('data/episode_drawer.json').then(x => x.json()).then(E => {
      const T = n => E.turns.find(t => +t.n === n);
      R = ROUNDS.map(([n, label, see, qs, callText, cut]) => {
        const t = T(n), s = t.think;
        const quote = qs.map(([a, b]) => { const i = s.indexOf(a), j = i < 0 ? -1 : s.indexOf(b, i); return i < 0 || j < 0 ? null : s.slice(i, j + b.length).replace(/\s+/g, ' '); }).filter(Boolean);
        return { turn: n, label, see, quote, call: callText, status: t.status, receipt: cut(t.receipt), img: T(n - 1).img, tool: t.tool };
      });
      R.forEach(r => { const im = new Image(); im.src = r.img; });
      btn.hidden = reduce;
      show(reduce ? 2 : 0, false);
      if (!reduce) { started = false; run(); }
    }).catch(() => { think.textContent = 'The run data could not be loaded.'; });
  }
}
