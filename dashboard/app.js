const $ = (sel) => document.querySelector(sel);
let demoSamples = [];

function animateGauge(pct) {
  const circumference = 540;
  const offset = circumference - (circumference * Math.min(pct, 100)) / 100;
  $('#gauge-arc').style.strokeDashoffset = offset;
  let n = 0;
  const step = () => {
    n += Math.max(1, (pct - n) / 6);
    if (n >= pct) n = pct;
    $('#gauge-number').textContent = n.toFixed(1) + '%';
    if (n < pct) requestAnimationFrame(step);
  };
  step();
}

async function loadHealth() {
  try {
    const r = await fetch('/health');
    const data = await r.json();
    $('#api-pill').classList.add('ok');
    $('#api-pill-text').textContent = 'API online';
    $('#rail-feature-count').textContent = `${data.feature_count} features`;
    renderSpec(data);
  } catch (e) {
    $('#api-pill').classList.add('bad');
    $('#api-pill-text').textContent = 'API offline';
  }
}

function renderSpec(data) {
  const rows = Object.entries(data).map(
    ([k, v]) => `<div class="spec-row"><span class="dim">${k}</span><span class="mono">${v}</span></div>`
  ).join('');
  $('#spec-table').innerHTML = rows;
}

async function loadStats() {
  const r = await fetch('assets/stats.json');
  const s = await r.json();
  $('#flow-count').textContent = s.total_flows.toLocaleString();
  $('#kpi-total').textContent = s.total_flows.toLocaleString();
  $('#kpi-normal').textContent = s.normal_flows.toLocaleString();
  $('#kpi-attacks').textContent = s.attack_flows.toLocaleString();
  $('#kpi-f1').textContent = s.macro_f1 ? s.macro_f1.toFixed(3) : '—';
  animateGauge(s.attack_pct);

  if (s.risk_histogram) {
    new Chart($('#risk-hist'), {
      type: 'bar',
      data: {
        labels: s.risk_histogram.labels,
        datasets: [{ data: s.risk_histogram.counts, backgroundColor: '#ffb454', borderRadius: 2 }],
      },
      options: {
        plugins: { legend: { display: false } },
        scales: {
          x: { ticks: { color: '#7c8796', font: { family: 'IBM Plex Mono', size: 10 } }, grid: { display: false } },
          y: { ticks: { color: '#7c8796', font: { family: 'IBM Plex Mono', size: 10 } }, grid: { color: '#1a2029' } },
        },
      },
    });
  }
}

async function loadDemoSamples() {
  const r = await fetch('assets/demo_samples.json');
  demoSamples = await r.json();
}

async function predict(features) {
  const r = await fetch('/predict', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ features }),
  });
  if (!r.ok) throw new Error(`API error ${r.status}`);
  return r.json();
}

let shapChart = null;
function renderShap(topFeatures) {
  const labels = topFeatures.map((f) => f.feature);
  const values = topFeatures.map((f) => f.contribution);
  const colors = topFeatures.map((f) => (f.direction === 'ATTACK' ? '#ff4d4d' : '#46c2b0'));
  if (shapChart) shapChart.destroy();
  shapChart = new Chart($('#shap-chart'), {
    type: 'bar',
    data: { labels, datasets: [{ data: values, backgroundColor: colors, borderRadius: 2 }] },
    options: {
      indexAxis: 'y',
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: '#7c8796', font: { family: 'IBM Plex Mono', size: 10 } }, grid: { color: '#1a2029' } },
        y: { ticks: { color: '#e7ebf0', font: { family: 'IBM Plex Mono', size: 11 } }, grid: { display: false } },
      },
    },
  });
}

$('#classify-btn').addEventListener('click', async () => {
  if (!demoSamples.length) return;
  const sample = demoSamples[Math.floor(Math.random() * demoSamples.length)];
  $('#classify-btn').textContent = 'Classifying…';
  try {
    const res = await predict(sample.features);
    $('#res-pred').textContent = res.prediction;
    $('#res-type').textContent = res.attack_type;
    $('#res-conf').textContent = (res.class_confidence * 100).toFixed(1) + '%';
    $('#res-risk').textContent = `${res.risk_level} · ${res.risk_score}`;
    $('#res-risk').className = `risk-tag risk-${res.risk_level}`;
    $('#res-truth').textContent = `Ground truth: ${sample.true_label} (${sample.true_attack_type})`;
    $('#live-result').hidden = false;
    renderShap(res.top_features);
  } catch (e) {
    alert('Prediction failed: ' + e.message);
  } finally {
    $('#classify-btn').textContent = 'Sample + classify';
  }
});

// --- Batch CSV ---
let parsedCsv = null;
$('#csv-input').addEventListener('change', (e) => {
  Papa.parse(e.target.files[0], {
    header: true, dynamicTyping: true, skipEmptyLines: true,
    complete: (res) => { parsedCsv = res.data; $('#batch-btn').disabled = false; },
  });
});

$('#batch-btn').addEventListener('click', async () => {
  if (!parsedCsv) return;
  const rows = parsedCsv.slice(0, 200);
  const progress = $('#batch-progress'); progress.hidden = false;
  const fill = progress.querySelector('.progress-fill');
  const results = [];
  for (let i = 0; i < rows.length; i++) {
    try {
      const res = await predict(rows[i]);
      results.push(res);
    } catch (e) {
      results.push({ prediction: 'ERROR', attack_type: e.message, risk_level: '-', risk_score: 0 });
    }
    fill.style.width = `${((i + 1) / rows.length) * 100}%`;
  }
  const attackCount = results.filter((r) => r.prediction === 'ATTACK').length;
  const tableRows = results.map(
    (r) => `<tr><td>${r.prediction}</td><td>${r.attack_type}</td><td>${r.risk_level}</td><td>${r.risk_score}</td></tr>`
  ).join('');
  $('#batch-result').innerHTML = `
    <p class="mono dim" style="margin-top:14px">${results.length} flows processed · ${attackCount} flagged ATTACK</p>
    <table class="data-table"><thead><tr><th>Prediction</th><th>Attack type</th><th>Risk</th><th>Score</th></tr></thead>
    <tbody>${tableRows}</tbody></table>`;
});

// --- Attack Analytics (from static CSVs) ---
async function loadAnalytics() {
  try {
    const cmText = await (await fetch('/reports-data/multiclass_confusion_matrix.csv')).text();
    const cm = Papa.parse(cmText, { header: true }).data.filter((r) => r[''] || Object.values(r)[0]);
    const cols = Object.keys(cm[0] || {}).filter((c) => c !== '');
    const idKey = Object.keys(cm[0] || {})[0];
    let html = '<table class="data-table"><thead><tr><th></th>' + cols.map((c) => `<th>${c}</th>`).join('') + '</tr></thead><tbody>';
    cm.forEach((row) => {
      html += `<tr><td>${row[idKey]}</td>` + cols.map((c) => `<td>${row[c] ?? ''}</td>`).join('') + '</tr>';
    });
    html += '</tbody></table>';
    $('#cm-table').innerHTML = html;
  } catch (e) { $('#cm-table').innerHTML = '<p class="dim">confusion matrix not available</p>'; }

  try {
    const fpText = await (await fetch('/reports-data/multiclass_fp_fn.csv')).text();
    const fp = Papa.parse(fpText, { header: true }).data.filter((r) => Object.values(r)[0]);
    const cols = Object.keys(fp[0] || {});
    let html = '<table class="data-table"><thead><tr>' + cols.map((c) => `<th>${c}</th>`).join('') + '</tr></thead><tbody>';
    fp.forEach((row) => { html += '<tr>' + cols.map((c) => `<td>${row[c] ?? ''}</td>`).join('') + '</tr>'; });
    html += '</tbody></table>';
    $('#fpfn-table').innerHTML = html;
  } catch (e) { $('#fpfn-table').innerHTML = '<p class="dim">fp/fn report not available</p>'; }
}

// --- Nav + tabs ---
document.querySelectorAll('.nav-item').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.nav-item').forEach((b) => b.classList.remove('active'));
    document.querySelectorAll('.view').forEach((v) => v.classList.remove('active'));
    btn.classList.add('active');
    $('#view-' + btn.dataset.view).classList.add('active');
    if (btn.dataset.view === 'analytics') loadAnalytics();
  });
});
document.querySelectorAll('.tab').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach((b) => b.classList.remove('active'));
    document.querySelectorAll('.tab-panel').forEach((p) => p.classList.remove('active'));
    btn.classList.add('active');
    $('#tab-' + btn.dataset.tab).classList.add('active');
  });
});

loadHealth();
loadStats();
loadDemoSamples();

// ===== animated data-grid background =====
(function initBackground() {
  const canvas = document.getElementById('bg-canvas');
  const ctx = canvas.getContext('2d');
  let w, h, dots;
  function resize() {
    w = canvas.width = window.innerWidth;
    h = canvas.height = window.innerHeight;
    const cols = Math.floor(w / 46), rows = Math.floor(h / 46);
    dots = [];
    for (let i = 0; i < cols; i++) for (let j = 0; j < rows; j++) {
      dots.push({ x: i * 46 + 23, y: j * 46 + 23, phase: Math.random() * Math.PI * 2 });
    }
  }
  function draw(t) {
    ctx.clearRect(0, 0, w, h);
    dots.forEach((d) => {
      const pulse = (Math.sin(t / 1800 + d.phase) + 1) / 2;
      ctx.fillStyle = `rgba(255,180,84,${0.03 + pulse * 0.07})`;
      ctx.beginPath(); ctx.arc(d.x, d.y, 1.4, 0, Math.PI * 2); ctx.fill();
    });
    requestAnimationFrame(draw);
  }
  window.addEventListener('resize', resize);
  resize(); requestAnimationFrame(draw);
})();

// ===== live replay ticker: cycles real demo flows through /predict =====
async function startTicker() {
  const track = document.getElementById('ticker-track');
  if (!demoSamples.length) await loadDemoSamples();
  const pool = demoSamples.slice(0, 12); // keep it light — this calls the real API
  const items = [];
  for (const sample of pool) {
    try {
      const res = await predict(sample.features);
      items.push(res);
    } catch (e) { /* skip on failure, keep ticker alive */ }
  }
  const html = items.map((r) => {
    const cls = r.prediction === 'ATTACK' ? 'attack' : 'benign';
    return `<span class="ticker-item ${cls}">flow → <b>${r.prediction}</b>${r.prediction === 'ATTACK' ? ' · ' + r.attack_type : ''} · risk ${r.risk_score}</span>`;
  }).join('');
  track.innerHTML = html + html; // duplicated for seamless loop
}
startTicker();
