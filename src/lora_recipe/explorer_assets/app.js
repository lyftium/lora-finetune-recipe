const D = JSON.parse(document.getElementById('data').textContent);
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const pct = (x) => (x == null ? '–' : (100 * x).toFixed(x === 1 || x === 0 ? 0 : 1) + '%');
const fmtP = (p) => (p == null ? '–' : p < 0.001 ? '&lt; 0.001' : '= ' + p);
const MODE_LABEL = { unprompted: 'Unprompted', schema: 'Schema only', fewshot: 'Schema + three-shot' };
const TABS = [['overview', 'One-minute summary'], ['modes', 'Prompt modes'], ['task', 'Try the task'],
  ['training', 'Training'], ['lineage', 'Lineage & audit'], ['budget', 'Budget']];
const hashOk = D.task.test_data_hash_regenerated === D.task.test_data_hash_published;

function show(t) {
  if (!TABS.some(([k]) => k === t)) t = 'overview';
  TABS.forEach(([k]) => { $('s-' + k).classList.toggle('on', k === t); $('b-' + k).classList.toggle('on', k === t); });
  history.replaceState(null, '', '#' + t);
}
$('nav').innerHTML = TABS.map(([k, l]) => `<button id="b-${k}">${l}</button>`).join('');
TABS.forEach(([k]) => { $('b-' + k).onclick = () => show(k); });

function ciRow(label, v, ci, color) {
  const bracket = ci ? `<i style="left:${100 * ci[0]}%;width:${Math.max(0.5, 100 * (ci[1] - ci[0]))}%"></i>` : '';
  return `<div class="row"><span>${label}</span><div class="ci"><span style="left:0;width:${100 * v}%;background:${color}"></span>${bracket}</div><b>${pct(v)}</b></div>`;
}

function renderOverview() {
  const un = D.modes.find(m => m.mode === 'unprompted'), fs = D.modes.find(m => m.mode === 'fewshot');
  const t = D.training, L = D.lineage;
  $('s-overview').innerHTML = `<div class="grid">
  <div class="card"><h2>Question</h2>Does a rank-${t.lora.r} LoRA adapter beat the <em>same</em> base model given the <em>same</em> prompt? Base and adapter are scored on one held-out set (n=${un.n}, hash <code>${esc(D.task.test_data_hash_published)}</code>) under three prompt modes.</div>
  <div class="card"><h2>Unprompted instruction</h2><div class="kpi"><span class="sub">${pct(un.base.exact_match)}</span> → <span class="ok">${pct(un.adapter.exact_match)}</span></div>exact match, base → adapter (two-proportion p ${fmtP(un.p_value)}).</div>
  <div class="card"><h2>Strong prompted baseline</h2><div class="kpi"><span class="sub">${pct(fs.base.exact_match)}</span> → <span class="ok">${pct(fs.adapter.exact_match)}</span></div>schema + three-shot, base → adapter (p ${fmtP(fs.p_value)}). A good prompt closes most of the gap; the adapter still adds a measurable margin on this set.</div>
  <div class="card"><h2>Cost</h2><div class="kpi">${(100 * t.params.fraction).toFixed(2)}%</div>${t.params.trainable.toLocaleString('en-US')} trainable of ${t.params.total.toLocaleString('en-US')} parameters, ${t.steps} steps, ${t.seconds} s on ${esc(t.device)} (torch ${esc(t.libs.torch)}).</div>
  <div class="card"><h2>Lineage audit</h2><div class="kpi ${L.audit_ok ? 'ok' : 'no'}">${L.audit_ok ? 'PASS' : 'FAIL'}</div>Same model, test hash and clean git SHA on both eval files. Held-out split regenerated in Python: <span class="${hashOk ? 'ok' : 'no'}">${hashOk ? 'hash matches' : 'hash differs'}</span>.</div>
  <div class="card"><h2>Limits</h2>Synthetic, narrow, fixed-format task with one seed. Not a measurement on real drawings. The adapter from this run is not published; reproducing it means training again.</div>
  </div>`;
}

function renderModes(cur) {
  const m = D.modes.find(x => x.mode === cur);
  const kinds = Object.keys(m.base.exact_match_by_kind);
  const t4 = D.separate_t4_task;
  const t4Card = t4 ? `<div class="card"><h2>Separate task on a T4 (not pooled)</h2><p class="sub">Calendar, order and sensor lines to JSON, n=${t4.config.n_test}, from <code>results/kaggle-t4-synthetic-json/report.json</code>.</p><table><tr><th>Condition</th><th>JSON valid</th><th>Exact match</th></tr>${Object.entries(t4.results).map(([k, v]) => `<tr><td>${esc(k)}</td><td>${pct(v.json_valid)}</td><td>${pct(v.exact_match)}</td></tr>`).join('')}</table><p class="sub">The three-shot base already reaches 100% here, so this set does not show that fine-tuning was required.</p></div>` : '';
  $('s-modes').innerHTML = `<div class="card"><h2>Base vs adapter by prompt mode</h2>
  <div class="seg">${D.modes.map(x => `<button data-m="${x.mode}" class="${x.mode === cur ? 'on' : ''}">${MODE_LABEL[x.mode] || x.mode}</button>`).join('')}</div>
  <p class="sub">Bars: exact match on n=${m.n}. White brackets: Wilson 95% interval from <code>lora-recipe audit</code>. Two-proportion p ${fmtP(m.p_value)}.</p>
  ${ciRow('Base', m.base.exact_match, m.base_ci95, 'var(--base)')}${ciRow('Adapter', m.adapter.exact_match, m.adapter_ci95, 'var(--lora)')}
  <h2 style="margin-top:14px">JSON valid</h2>${ciRow('Base', m.base.json_valid, null, 'var(--base)')}${ciRow('Adapter', m.adapter.json_valid, null, 'var(--lora)')}
  <h2 style="margin-top:14px">Exact match by annotation kind</h2>
  <table><tr><th>Kind</th><th>n</th><th>Base</th><th>Adapter</th></tr>${kinds.map(k => `<tr><td>${esc(k)}</td><td>${D.task.kinds[k] || '–'}</td><td>${pct(m.base.exact_match_by_kind[k])}</td><td>${pct(m.adapter.exact_match_by_kind[k])}</td></tr>`).join('')}</table>
  ${cur === 'schema' ? '<p class="warn">The adapter was trained on the unprompted instruction, so this row measures prompt shift, not a second training run.</p>' : ''}
  <p class="sub">Exact prompt for this mode (first held-out row):</p><pre>${esc(D.task.samples[0].prompts[cur])}</pre></div>${t4Card}`;
  document.querySelectorAll('#s-modes [data-m]').forEach(b => { b.onclick = () => renderModes(b.dataset.m); });
}

const FIELDS = ['json_valid', 'exact_match', 'strict_exact_match', 'failure_mode'];
const selfcheck = D.scorer_fixtures.map(f => { const r = scorePrediction(f.text, JSON.parse(f.gold)); return FIELDS.every(k => r[k] === f[k]); });
const agree = selfcheck.filter(Boolean).length;

function renderTask(si, mode) {
  const s = D.task.samples[si];
  $('s-task').innerHTML = `<div class="card"><h2>Held-out examples (synthetic)</h2>
  <p class="sub">${esc(D.task.description)} The first ${D.task.samples.length} rows of the regenerated test split, three per kind.</p>
  <div class="seg">${D.task.samples.map((x, i) => `<button data-i="${i}" class="${i === si ? 'on' : ''}">${esc(x.text)}</button>`).join('')}</div>
  <div class="seg">${Object.keys(s.prompts).map(m => `<button data-p="${m}" class="${m === mode ? 'on' : ''}">${MODE_LABEL[m] || m}</button>`).join('')}</div>
  <div class="grid"><div><p class="sub">Prompt sent to the model</p><pre>${esc(s.prompts[mode])}</pre></div>
  <div><p class="sub">Gold answer (kind <code>${esc(s.kind)}</code>)</p><pre>${esc(s.target)}</pre>
  <p class="sub">Type a model answer and score it</p><textarea id="ans" aria-label="model answer">${esc(s.target)}</textarea><div id="res"></div></div></div>
  <p class="sub">Scorer self-check: the JavaScript port agrees with the Python scorer on <b class="${agree === selfcheck.length ? 'ok' : 'no'}">${agree}/${selfcheck.length}</b> recorded cases.</p></div>`;
  document.querySelectorAll('#s-task [data-i]').forEach(b => { b.onclick = () => renderTask(+b.dataset.i, mode); });
  document.querySelectorAll('#s-task [data-p]').forEach(b => { b.onclick = () => renderTask(si, b.dataset.p); });
  const upd = () => {
    const r = scorePrediction($('ans').value, JSON.parse(s.target));
    const flag = (v) => `<b class="${v ? 'ok' : 'no'}">${v}</b>`;
    $('res').innerHTML = `<p>JSON valid ${flag(r.json_valid)} · exact match ${flag(r.exact_match)} · strict ${flag(r.strict_exact_match)} · <span class="pill">${r.failure_mode}</span></p>`;
  };
  $('ans').oninput = upd; upd();
}

function renderTraining() {
  const t = D.training, ls = t.losses, W = 640, H = 220, P = 36;
  const lg = ls.map(v => Math.log10(Math.max(v, 1e-6))), mn = Math.min(...lg), mx = Math.max(...lg);
  const x = i => P + (W - 2 * P) * i / (ls.length - 1), y = v => H - P - (H - 2 * P) * (v - mn) / (mx - mn || 1);
  const path = lg.map((v, i) => (i ? 'L' : 'M') + x(i).toFixed(1) + ',' + y(v).toFixed(1)).join('');
  const ticks = []; for (let e = Math.ceil(mn); e <= Math.floor(mx); e++) ticks.push(e);
  $('s-training').innerHTML = `<div class="card"><h2>Training loss (answer tokens only, log scale)</h2>
  <svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="training loss curve">
  ${ticks.map(e => `<line x1="${P}" x2="${W - P}" y1="${y(e)}" y2="${y(e)}" stroke="#2b3644"/><text x="4" y="${y(e) + 4}" fill="#8b98a5" font-size="11">1e${e}</text>`).join('')}
  <path d="${path}" fill="none" stroke="#4cc38a" stroke-width="2"/><text x="${W / 2}" y="${H - 6}" fill="#8b98a5" font-size="11" text-anchor="middle">step (1–${ls.length})</text></svg>
  <table><tr><td>LoRA</td><td>r=${t.lora.r}, alpha=${t.lora.alpha}, dropout=${t.lora.dropout}, targets ${t.lora.target_modules.map(esc).join(', ')}</td></tr>
  <tr><td>Optimiser</td><td>lr ${t.lr}, batch ${t.batch_size}, ${t.steps} steps, ${t.seconds} s</td></tr>
  <tr><td>Loss</td><td>first ${ls[0]}, last ${ls[ls.length - 1]}</td></tr>
  <tr><td>Stack</td><td>${Object.entries(t.libs).map(([k, v]) => esc(k + ' ' + v)).join(', ')} · device ${esc(t.device)}</td></tr>
  <tr><td>Source</td><td><code>${esc(t.file)}</code></td></tr></table>
  <p class="sub">A near-zero final loss on 400 synthetic rows shows the adapter fit the format; the result is held-out exact match, not loss.</p></div>`;
}

function renderLineage() {
  const L = D.lineage, g = L.git_sha, d = L.git_dirty;
  $('s-lineage').innerHTML = `<div class="card"><h2>Why these numbers can be compared</h2>
  <table><tr><th>Check</th><th>Base eval</th><th>Adapter eval</th><th>Train</th></tr>
  <tr><td>Git SHA</td><td><code>${esc(g.base)}</code></td><td><code>${esc(g.adapter)}</code></td><td><code>${esc(g.train)}</code></td></tr>
  <tr><td>Dirty tree</td><td>${d.base}</td><td>${d.adapter}</td><td>${d.train}</td></tr>
  <tr><td>Config hash</td><td colspan="2"><code>${esc(L.config_hash.eval)}</code></td><td><code>${esc(L.config_hash.train)}</code></td></tr>
  <tr><td>Data hash</td><td colspan="2">test <code>${esc(D.task.test_data_hash_published)}</code></td><td>train <code>${esc(L.data_hash_train)}</code></td></tr></table>
  <p class="sub">${esc(L.config_hash.note)}</p>
  <p>Audit (<code>lora-recipe audit --base ${esc(L.base_file)} --adapter ${esc(L.adapter_file)}</code>): <b class="${L.audit_ok ? 'ok' : 'no'}">${L.audit_ok ? 'pass' : 'fail'}</b>${L.audit_failures.length ? ' — ' + L.audit_failures.map(esc).join('; ') : ''}</p>
  <p>Regenerated held-out split hash <code>${esc(D.task.test_data_hash_regenerated)}</code> vs published <code>${esc(D.task.test_data_hash_published)}</code>: <b class="${hashOk ? 'ok' : 'no'}">${hashOk ? 'identical' : 'different'}</b>. Train and test come from different seeds and are de-duplicated.</p></div>`;
}

function renderBudget() {
  $('s-budget').innerHTML = D.budgets.map(b => `<div class="card"><h2><code>${esc(b.config)}</code></h2>
  <p class="sub">${esc(b.note)}</p>
  <table><tr><td>Architecture</td><td>${esc(b.arch)} · ${b.qlora ? 'QLoRA' : 'LoRA'} · base dtype ${esc(b.base_dtype)}</td></tr>
  <tr><td>Trainable</td><td>${b.params.trainable.toLocaleString('en-US')} of ${b.params.total_with_lora.toLocaleString('en-US')} (${(100 * b.params.trainable_fraction).toFixed(3)}%)</td></tr>
  ${Object.entries(b.memory_mib_estimate).filter(([k]) => k !== 'total_gib').map(([k, v]) => `<tr><td>${esc(k.replace(/_/g, ' '))}</td><td>${v} MiB</td></tr>`).join('')}
  <tr><td><b>Total</b></td><td><b>${b.memory_mib_estimate.total_gib} GiB</b> (estimate)</td></tr>
  <tr><td>Fits</td><td>${Object.entries(b.device_fit_estimate).map(([k, v]) => `<span class="pill ${v ? 'ok' : 'no'}">${esc(k.replace('fits_', ''))}</span>`).join(' ')}</td></tr></table></div>`).join('')
    + '<p class="sub">The QLoRA 7B config has not been run; its card is an analytical estimate only.</p>';
}

renderOverview(); renderModes('unprompted'); renderTask(0, 'fewshot'); renderTraining(); renderLineage(); renderBudget();
show(location.hash.slice(1));
