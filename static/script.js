'use strict';
const $ = id => document.getElementById(id), charts = {};
let datasets = [], last = null, cy = null, reports = {};

async function api(path, body) { const r = await fetch(path, { ...(body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }), signal: AbortSignal.timeout(60000) }); const raw = await r.text(); let j; try {
    j = JSON.parse(raw);
}
catch {
    throw Error(`Server returned a non-JSON response (HTTP ${r.status}).`);
} if (!r.ok)
    throw Error(typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail ?? j)); return j; }

function status(id, msg, error = false) { $(id).textContent = msg; $(id).className = error ? 'bad' : 'muted'; }

function tiles(id, items) { $(id).replaceChildren(...items.map(([label, value]) => { const d = document.createElement('div'); d.className = 'tile'; const s = document.createElement('small'), b = document.createElement('strong'); s.textContent = label; b.textContent = value; d.append(s, b); return d; })); }

function table(id, headers, rows) { const wrap = document.createElement('div'); wrap.className = 'tablewrap'; const t = document.createElement('table'); const head = t.createTHead().insertRow(); headers.forEach(v => { const th = document.createElement('th'); th.textContent = v; head.append(th); }); const b = t.createTBody(); rows.forEach(row => { const tr = b.insertRow(); row.forEach(v => tr.insertCell().textContent = v ?? '—'); }); wrap.append(t); $(id).replaceChildren(wrap); }

function chart(id, labels, series, opts = {}) { if (!window.Chart)
    return; charts[id]?.destroy(); charts[id] = new Chart($(id), { type: 'bar', data: { labels, datasets: series }, options: { responsive: true, maintainAspectRatio: false, animation: { duration: matchMedia('(prefers-reduced-motion: reduce)').matches ? 0 : 350 }, plugins: { legend: { labels: { color: '#cbd5e1' } } }, scales: { x: { ticks: { color: '#aabbd3' }, grid: { color: '#26354d' } }, y: { beginAtZero: true, ticks: { color: '#aabbd3' }, grid: { color: '#26354d' }, ...opts } } } }); }

function bounds(select, input) { const d = datasets.find(d => d.id === $(select).value); if (d) {
    $(input).max = d.nodes - 1;
    if (Number($(input).value) >= d.nodes)
        $(input).value = d.nodes - 1;
} }

function pct(n) { return (Number(n) * 100).toFixed(2) + '%'; }

async function health() { try {
    const h = await api('/health');
    $('health').textContent = h.status === 'healthy' ? '● API healthy' : '● API degraded';
    $('health').className = h.status === 'healthy' ? 'good' : 'bad';
    $('availability').textContent = Object.entries(h.models).map(([k, v]) => `${k}: model ${v.model_available ? 'present' : 'missing'}, data ${v.dataset_available ? 'present' : 'missing'}`).join(' · ');
}
catch (e) {
    $('health').textContent = '● API unavailable';
    $('health').className = 'bad';
    status('availability', e.message, true);
} }

async function init() { health(); try {
    datasets = (await api('/datasets')).datasets;
    for (const id of ['dataset', 'graphDataset']) {
        $(id).replaceChildren(...datasets.map(d => new Option(d.name, d.id)));
    }
    bounds('dataset', 'node');
    bounds('graphDataset', 'graphNode');
    tiles('stats', [['Research nodes', datasets.reduce((a, d) => a + d.nodes, 0).toLocaleString()], ['Datasets', datasets.length], ['Dataset-specific classes', datasets.reduce((a, d) => a + d.classes, 0)], ['Deployment architectures', new Set(datasets.map(d => d.architecture)).size]]);
    tiles('datasetCards', datasets.map(d => [`${d.name} · ${d.architecture}`, `${d.nodes.toLocaleString()} nodes · ${d.features} features · ${d.classes} classes`]));
}
catch (e) {
    status('availability', e.message, true);
} try {
    reports = await api('/metrics');
    renderBenchmarks();
    renderPerformance();
}
catch (e) {
    status('benchmarkStatus', e.message, true);
    status('performanceStatus', e.message, true);
} }
$('dataset').addEventListener('change', () => bounds('dataset', 'node'));
$('graphDataset').addEventListener('change', () => bounds('graphDataset', 'graphNode'));
$('predictForm').addEventListener('submit', async (e) => { e.preventDefault(); const b = e.submitter || $('predictForm').querySelector('button'); b.disabled = true; b.setAttribute('aria-busy', 'true'); last = null; for (const id of ['jsonExport', 'csvExport', 'explorePrediction'])
    $(id).disabled = true; $('prediction').replaceChildren(); $('probTable').replaceChildren(); charts.probChart?.destroy(); delete charts.probChart; status('predictionStatus', 'Running classification…'); try {
    last = await api('/predict/dataset_node', { dataset: $('dataset').value, node_id: Number($('node').value) });
    tiles('prediction', [['Predicted class', last.predicted_class], ['Actual class', last.actual_class], ['Softmax score', pct(last.confidence)], ['Lookup time', Number(last.lookup_time_ms).toFixed(3) + ' ms']]);
    status('predictionStatus', `${last.dataset} · ${last.model} · ${last.correct ? 'Correct prediction' : 'Incorrect prediction'}`);
    chart('probChart', last.probabilities.map(p => 'Class ' + p.class_id), [{ label: 'Probability (%)', data: last.probabilities.map(p => p.probability * 100), backgroundColor: last.probabilities.map(p => p.class_id === last.predicted_class ? '#49dbc9' : '#6489e6') }], { max: 100 });
    table('probTable', ['Class', 'Probability'], last.probabilities.map(p => [p.class_id, pct(p.probability)]));
    for (const id of ['jsonExport', 'csvExport', 'explorePrediction'])
        $(id).disabled = false;
}
catch (err) {
    status('predictionStatus', err.message, true);
}
finally {
    b.disabled = false;
    b.removeAttribute("aria-busy");
} });

function download(name, content, type) { const u = URL.createObjectURL(new Blob([content], { type })); const a = document.createElement('a'); a.href = u; a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(u), 1000); }
$('jsonExport').onclick = () => last && download('prediction.json', JSON.stringify(last, null, 2), 'application/json');
$('csvExport').onclick = () => last && download('prediction.csv', 'dataset,node_id,predicted_class,actual_class,class_id,probability\n' + last.probabilities.map(p => [last.dataset, last.node_id, last.predicted_class, last.actual_class, p.class_id, p.probability].join(',')).join('\n'), 'text/csv');
$('explorePrediction').onclick = () => { if (!last)
    return; $('graphDataset').value = last.dataset; bounds('graphDataset', 'graphNode'); $('graphNode').value = last.node_id; location.hash = 'network'; $('graphForm').requestSubmit(); };
$('graphForm').addEventListener('submit', async (e) => { e.preventDefault(); const b = e.submitter || $('graphForm').querySelector('button'); b.disabled = true; b.setAttribute('aria-busy', 'true'); $('nodeDetail').textContent = 'Select a node to inspect it.'; status('graphStatus', 'Loading citation neighborhood…'); cy?.destroy(); cy = null; $('fitGraph').disabled = true; $('graphStats').replaceChildren(); try {
    const q = new URLSearchParams({ dataset: $('graphDataset').value, node_id: $('graphNode').value, hops: $('hops').value, limit: '100' });
    const g = await api('/graph/neighborhood?' + q);
    tiles('graphStats', [['Visible nodes', g.nodes.length], ['Visible edges', g.edges.length], ['Center node', g.center]]);
    status('graphStatus', `${g.dataset} · ${g.hops} hops · ${g.truncated ? 'Node limit reached; partial neighborhood' : 'Neighborhood complete'}`);
    if (!window.cytoscape)
        throw Error('Cytoscape unavailable. Check internet connection.');
    cy = cytoscape({ container: $('cy'), elements: [...g.nodes.map(n => ({ data: { id: String(n.id), label: String(n.id), classId: n.class_id, center: n.id === g.center } })), ...g.edges.map((e, i) => ({ data: { id: 'e' + i, source: String(e.source), target: String(e.target) } }))], style: [{ selector: 'node', style: { 'background-color': '#80aaff', 'label': 'data(label)', 'color': '#dce7fa', 'font-size': 10, 'text-valign': 'bottom', 'width': 20, 'height': 20 } }, { selector: 'node[?center]', style: { 'background-color': '#49dbc9', 'width': 34, 'height': 34 } }, { selector: 'edge', style: { 'width': 1, 'line-color': '#536784', 'opacity': .7 } }, { selector: ':selected', style: { 'border-width': 3, 'border-color': '#fff' } }], layout: { name: 'cose', animate: false, padding: 30 } });
    cy.on('tap', 'node', ev => { const d = ev.target.data(); $('nodeDetail').textContent = `Node ${d.id} · benchmark class ${d.classId} · visible degree ${ev.target.degree()}`; });
    $('fitGraph').disabled = false;
}
catch (err) {
    status('graphStatus', err.message, true);
}
finally {
    b.disabled = false;
    b.removeAttribute("aria-busy");
} });
$('fitGraph').onclick = () => cy?.fit(undefined, 30);

function renderBenchmarks() { const split = $('split').value; const source = split === 'test' ? (reports['final_results.csv'] || []) : [...(reports['baseline_results.csv'] || []), ...(reports['gnn_results.csv'] || [])]; const rows = source.filter(r => r.split === split && r.macro_f1 !== '' && Number.isFinite(Number(r.macro_f1))); const groups = new Map(); for (const r of rows) {
    const key = r.model + '|' + r.dataset;
    const a = groups.get(key) || [];
    a.push(Number(r.macro_f1));
    groups.set(key, a);
} const names = [...new Set(rows.map(r => r.model))].sort(), ds = [...new Set(rows.map(r => r.dataset))].sort(); const mean = (m, d) => { const a = groups.get(m + '|' + d); return a ? a.reduce((x, y) => x + y, 0) / a.length : null; }; status('benchmarkStatus', rows.length ? `${split} Macro F1 · mean of available runs per model and dataset` : 'No recorded results for this split.'); chart('benchmarkChart', names, ds.map((d, i) => ({ label: d, data: names.map(m => { const v = mean(m, d); return v === null ? null : v * 100; }), backgroundColor: ['#80aaff', '#a78bfa', '#49dbc9'][i % 3] })), { max: 100 }); table('benchmarkTable', ['Model', ...ds], names.map(m => [m, ...ds.map(d => mean(m, d) === null ? '—' : pct(mean(m, d)))])); }
$('split').onchange = renderBenchmarks;

function renderPerformance() { const rows = (reports['onnx_benchmark.csv'] || []).filter(r => r.pytorch_latency_ms !== '' && r.onnx_latency_ms !== '' && Number.isFinite(Number(r.pytorch_latency_ms)) && Number.isFinite(Number(r.onnx_latency_ms))); status('performanceStatus', rows.length ? 'Recorded CPU benchmark results' : 'No ONNX benchmark report available.'); chart('latencyChart', rows.map(r => r.dataset + ' ' + r.model), [{ label: 'PyTorch (ms)', data: rows.map(r => Number(r.pytorch_latency_ms)), backgroundColor: '#a78bfa' }, { label: 'ONNX (ms)', data: rows.map(r => Number(r.onnx_latency_ms)), backgroundColor: '#49dbc9' }]); table('performanceTable', ['Dataset', 'Model', 'PyTorch ms', 'ONNX ms', 'Speedup'], rows.map(r => [r.dataset, r.model, Number(r.pytorch_latency_ms).toFixed(3), Number(r.onnx_latency_ms).toFixed(3), Number(r.speedup).toFixed(2) + '×'])); }
// Keep navigation synchronized with the selected section.

function updateNavigation() {
    const current = location.hash || '#overview';
    document.querySelectorAll('nav a').forEach(link => {
        const active = link.getAttribute('href') === current;
        link.classList.toggle('active', active);
        if (active)
            link.setAttribute('aria-current', 'location');
        else
            link.removeAttribute('aria-current');
    });
}
window.addEventListener('hashchange', updateNavigation);
updateNavigation();
init();
