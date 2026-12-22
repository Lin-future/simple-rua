/* ---------- what matters: training runs from the same base, one part changed ---------- */
(() => {
  const box = document.getElementById('abMx');
  if (!box) return;
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const fmtK = n => (n / 1000).toFixed(1) + 'K';
  // LIBERO, 400 episodes (40 tasks x start states 0-9) at 10x the official step limit: Settled success, completion tokens per episode (site_data/curves/rupo_ablation.csv)
  const ROWS = [
    { name: 'Before RL', sub: 'Qwen4-35B-A3B', cls: 'base', sr: 48.0, tok: 46764 },
    { name: 'Release recipe', sub: 'the run behind Simple-RUA', cls: 'us', sr: 64.0, tok: 28414 },
    { name: 'Release recipe, second seed', sub: 'same settings, another seed', sr: 63.8, tok: 36104 },
    { name: 'No length terms', sub: 'no concise-win bonus, no long-turn penalty', sr: 63.3, tok: 37734 },
    { name: 'Trained at the official limit', sub: '1× steps instead of 10×', sr: 63.0, tok: 30113 },
  ];
  const FINDS = [['The gain rests on no single choice.', 'The release recipe and three variants that each change one thing all reach 63–64% Settled success after 60 RL steps, up from 48.0% before RL. The released model trains for 120.']];
  const MAXT = 50000;
  box.innerHTML = `<div class="ab-r ab-h"><div>Training run</div><div>LIBERO, Settled success</div><div>Tokens per episode</div></div>` +
    ROWS.map(r => `<div class="ab-r ${r.cls || ''}">
      <div class="ab-n"><b>${esc(r.name)}</b><small>${esc(r.sub)}</small></div>
      <div class="ab-bar s"><i style="--w:${r.sr}%"></i><b>${r.sr.toFixed(1)}%</b></div>
      <div class="ab-bar t"><i style="--w:${(r.tok / MAXT * 100).toFixed(1)}%"></i><b>${fmtK(r.tok)}</b></div>
    </div>`).join('');
  const fl = document.getElementById('abFinds');
  if (fl) fl.innerHTML = FINDS.map(([h, t]) => `<li><b>${esc(h)}</b>${esc(t)}</li>`).join('');
  const cap = document.getElementById('abCap');
  if (cap) cap.textContent = 'One run per row, all evaluated the same way on start states 0–9 of the 40 LIBERO tasks.';
  const fig = box.closest('figure');
  const go = () => fig.classList.add('in');
  if (!('IntersectionObserver' in window) || matchMedia('(prefers-reduced-motion: reduce)').matches) return go();
  const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { go(); io.disconnect(); } }), { threshold: 0.25 });
  io.observe(box);
})();
