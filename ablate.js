/* ---------- what matters: training runs from the same base, one part changed ---------- */
(() => {
  const box = document.getElementById('abMx');
  if (!box) return;
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const fmtK = n => (n / 1000).toFixed(1) + 'K';
  const SW = [
    ['x10', '10× steps', 'Practice at ten times the official step limit.'],
    ['shp', 'Turn shaping', 'Progress credit, false-finish, knock-over and repeat penalties.'],
    ['len', 'Length terms', 'Short-win bonus and rambling-turn penalty.'],
    ['cap', 'Length caps', 'Loss weight of long failures capped at 1.25× the winners.'],
    ['st2', 'Stage 2', 'Last 20 steps: one-image collage, grasp credit, longer budget for long tasks.']];
  // LIBERO (40 tasks x start states 0-9) at 10× steps: native success, completion tokens per episode. General: 8 math and spatial benchmarks, thinking on.
  const ROWS = [
    { name: 'Before RL', sub: 'Qwen4-35B-A3B', cls: 'base', sw: null, sr: 47.0, tok: 48397, gr: 1, acc: 80.85 },
    { name: 'Success that holds, only', sub: '0/1 reward · step 60', sw: { x10: 1, shp: 0, len: 0, cap: 0, st2: 0 }, sr: 66.5, tok: 33516, gr: 0.83, acc: 81.07 },
    { name: 'No length terms', sub: 'step 60', sw: { x10: 1, shp: 1, len: 0, cap: 1, st2: 0 }, sr: 65.5, tok: 37734, gr: 0.843, acc: 80.83 },
    { name: 'Stage 1, re-run', sub: 'step 70', sw: { x10: 1, shp: 1, len: 1, cap: 1, st2: 0 }, sr: 63.5, tok: 35045, gr: 0.831, acc: 80.71 },
    { name: 'Official step limit', sub: '1× steps · step 90', sw: { x10: 0, shp: 1, len: 1, cap: 1, st2: 0 }, sr: 65.25, tok: 32855, gr: 0.901, acc: 80.55 },
    { name: 'RUPO', sub: 'Simple-RUA, released · step 120', cls: 'us', sw: { x10: 1, shp: 1, len: 1, cap: 1, st2: 1 }, sr: 72.0, tok: 22664, gr: 0.73, acc: 80.58 },
  ];
  const FINDS = [
    ['A success that holds goes far.', 'A 0/1 reward that counts a win only if it still holds after letting go lifts LIBERO from 47.0% to 66.5% in 60 steps, and cuts general thinking 17% at the same score.'],
    ['Room to act teaches brevity.', 'Every run trained with 10× steps thinks 16–17% less on general questions. Trained at the official limit, 10%, after more steps.'],
    ['The full recipe goes furthest.', 'The released run reaches 72.0% at 22.7K tokens and thinks 27% less. A re-run of stage 1 reached 70.0% by step 90.']];
  const MAXT = 50000;
  box.innerHTML = `<div class="ab-r ab-h"><div>Training run</div>${SW.map(([, l, t]) => `<div class="ab-sw" title="${esc(t)}">${l}</div>`).join('')}
      <div>LIBERO success</div><div>LIBERO tokens / episode</div><div>General tokens vs base</div><div class="ab-num">General score</div></div>` +
    ROWS.map(r => `<div class="ab-r ${r.cls || ''}">
      <div class="ab-n"><b>${esc(r.name)}</b><small>${esc(r.sub)}</small></div>
      ${SW.map(([k]) => `<div class="ab-sw"><i class="${r.sw ? (r.sw[k] ? 'on' : 'off') : 'na'}" aria-label="${r.sw ? (r.sw[k] ? 'on' : 'off') : 'not trained'}"></i></div>`).join('')}
      <div class="ab-bar s"><i style="--w:${r.sr}%"></i><b>${r.sr.toFixed(1)}%</b></div>
      <div class="ab-bar t"><i style="--w:${(r.tok / MAXT * 100).toFixed(1)}%"></i><b>${fmtK(r.tok)}</b></div>
      <div class="ab-bar g"><i style="--w:${(r.gr * 100).toFixed(1)}%"></i><b>${r.gr === 1 ? '1.00×' : r.gr.toFixed(2) + '×'}${r.gr < 1 ? ` <em>−${Math.round((1 - r.gr) * 100)}%</em>` : ''}</b></div>
      <div class="ab-num">${r.acc.toFixed(2)}</div>
    </div>`).join('');
  const fl = document.getElementById('abFinds');
  if (fl) fl.innerHTML = FINDS.map(([h, t]) => `<li><b>${esc(h)}</b>${esc(t)}</li>`).join('');
  const cap = document.getElementById('abCap');
  if (cap) cap.textContent = 'One run per row. Rows before RUPO are evaluated with two 256/320 camera images, RUPO with its one-image collage. General: 8 math and spatial benchmarks, tokens relative to the base model.';
  const fig = box.closest('figure');
  const go = () => fig.classList.add('in');
  if (!('IntersectionObserver' in window) || matchMedia('(prefers-reduced-motion: reduce)').matches) return go();
  const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { go(); io.disconnect(); } }), { threshold: 0.25 });
  io.observe(box);
})();
