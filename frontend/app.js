/* AgentWeave studio — dependency-free drag-drop canvas + live run trace. */
const NODE_W = 214, PORT_Y0 = 53, PORT_DY = 22, HEADER = 34;
let SPECS = {};                       // type -> spec
const state = { nodes: [], edges: [], view: { tx: 60, ty: 40, scale: 1 }, sel: null, seq: 0 };
const $ = s => document.querySelector(s);
const el = (t, c, h) => { const e = document.createElement(t); if (c) e.className = c; if (h != null) e.innerHTML = h; return e; };
const uid = p => p + (++state.seq) + '_' + Math.random().toString(36).slice(2, 6);

/* ---------- boot ---------- */
async function boot() {
  SPECS = {};
  const cat = await (await fetch('/api/nodes')).json();
  cat.forEach(s => SPECS[s.type] = s);
  buildPalette(cat);
  wireToolbar();
  wireCanvas();
  applyTransform();
}
function buildPalette(cat) {
  const pal = $('#palette'); pal.innerHTML = '';
  const groups = {};
  cat.forEach(s => (groups[s.category] = groups[s.category] || []).push(s));
  const order = ['Input', 'Indexing', 'Retrieval', 'Generate', 'Agents', 'Workflows', 'Multi-Agent', 'Multimodal', 'Evaluation', 'Output'];
  order.filter(g => groups[g]).forEach(g => {
    pal.appendChild(el('h3', null, g));
    groups[g].forEach(s => {
      const n = el('div', 'pnode');
      n.innerHTML = `<div class="ic" style="color:${s.color}">${s.icon}</div><div><div class="nm">${s.label}</div></div>`;
      n.title = s.description;
      n.draggable = true;
      n.addEventListener('dragstart', e => e.dataTransfer.setData('type', s.type));
      pal.appendChild(n);
    });
  });
}

/* ---------- coordinate helpers ---------- */
function applyTransform() {
  const t = `translate(${state.view.tx}px,${state.view.ty}px) scale(${state.view.scale})`;
  $('#world').style.transform = t;
  $('#edges').style.transform = t;
}
function screenToWorld(cx, cy) {
  const r = $('#canvaswrap').getBoundingClientRect();
  return { x: (cx - r.left - state.view.tx) / state.view.scale, y: (cy - r.top - state.view.ty) / state.view.scale };
}
function portPos(node, io, portId) {
  const spec = SPECS[node.type];
  const list = io === 'in' ? spec.inputs : spec.outputs;
  const i = Math.max(0, list.findIndex(p => p.id === portId));
  return { x: node.x + (io === 'in' ? 0 : NODE_W), y: node.y + PORT_Y0 + i * PORT_DY };
}

/* ---------- nodes ---------- */
function addNode(type, x, y) {
  const spec = SPECS[type]; if (!spec) return;
  const data = {}; spec.params.forEach(p => data[p.id] = p.default);
  data.label = spec.label;
  const node = { id: uid('n'), type, data, x, y };
  state.nodes.push(node); renderNode(node); redrawEdges(); return node;
}
function renderNode(node) {
  const spec = SPECS[node.type];
  let d = $('#n_' + node.id);
  if (!d) { d = el('div', 'node'); d.id = 'n_' + node.id; $('#world').appendChild(d); }
  const rows = Math.max(spec.inputs.length, spec.outputs.length);
  d.style.left = node.x + 'px'; d.style.top = node.y + 'px';
  d.style.height = (HEADER + 8 + rows * PORT_DY + 10) + 'px';
  d.innerHTML =
    `<div class="hd" style="color:${spec.color}"><span class="ic">${spec.icon}</span>${node.data.label || spec.label}</div><div class="bd"></div>`;
  const bd = d.querySelector('.bd');
  spec.inputs.forEach((p, i) => {
    const row = el('div', 'prow in', p.label); row.style.position = 'absolute'; row.style.top = (8 + i * PORT_DY) + 'px'; row.style.left = '0';
    bd.appendChild(row);
    const port = el('div', 'port in'); port.style.top = (8 + i * PORT_DY + 4) + 'px';
    port.dataset.node = node.id; port.dataset.port = p.id; port.dataset.io = 'in';
    bd.appendChild(port);
  });
  spec.outputs.forEach((p, i) => {
    const row = el('div', 'prow out', p.label); row.style.position = 'absolute'; row.style.top = (8 + i * PORT_DY) + 'px'; row.style.right = '0';
    bd.appendChild(row);
    const port = el('div', 'port out'); port.style.top = (8 + i * PORT_DY + 4) + 'px';
    port.dataset.node = node.id; port.dataset.port = p.id; port.dataset.io = 'out';
    bd.appendChild(port);
  });
  if (state.sel === node.id) d.classList.add('sel');
  d.querySelector('.hd').addEventListener('mousedown', e => startNodeDrag(e, node));
  d.addEventListener('mousedown', e => { if (!e.target.classList.contains('port')) selectNode(node.id); });
  bd.querySelectorAll('.port.out').forEach(p => p.addEventListener('mousedown', e => startConnect(e, node, p.dataset.port)));
  bd.querySelectorAll('.port.in').forEach(p => p.addEventListener('mouseup', e => endConnect(e, node, p.dataset.port)));
}
function selectNode(id) {
  state.sel = id;
  document.querySelectorAll('.node').forEach(n => n.classList.toggle('sel', n.id === 'n_' + id));
  renderInspector();
}

/* ---------- dragging nodes ---------- */
let drag = null;
function startNodeDrag(e, node) {
  e.stopPropagation(); selectNode(node.id);
  const w = screenToWorld(e.clientX, e.clientY);
  drag = { node, dx: w.x - node.x, dy: w.y - node.y };
  document.addEventListener('mousemove', onNodeDrag);
  document.addEventListener('mouseup', () => { drag = null; document.removeEventListener('mousemove', onNodeDrag); });
}
function onNodeDrag(e) {
  if (!drag) return;
  const w = screenToWorld(e.clientX, e.clientY);
  drag.node.x = Math.round(w.x - drag.dx); drag.node.y = Math.round(w.y - drag.dy);
  const d = $('#n_' + drag.node.id); d.style.left = drag.node.x + 'px'; d.style.top = drag.node.y + 'px';
  redrawEdges();
}

/* ---------- connections ---------- */
let conn = null;
function startConnect(e, node, port) {
  e.stopPropagation(); e.preventDefault();
  conn = { from: node, port, io: 'out' };
  document.addEventListener('mousemove', onConnDrag);
  document.addEventListener('mouseup', cancelConnect);
}
function onConnDrag(e) {
  if (!conn) return;
  const a = portPos(conn.from, 'out', conn.port);
  const w = screenToWorld(e.clientX, e.clientY);
  drawTemp(a, w);
}
function endConnect(e, node, port) {
  if (!conn) return;
  e.stopPropagation();
  if (conn.from.id !== node.id) {
    state.edges = state.edges.filter(ed => !(ed.target === node.id && ed.targetHandle === port && !SPECS[node.type].inputs.find(p => p.id === port)));
    state.edges.push({ id: uid('e'), source: conn.from.id, sourceHandle: conn.port, target: node.id, targetHandle: port });
  }
  cancelConnect();
}
function cancelConnect() {
  conn = null; const t = $('#tempedge'); if (t) t.remove();
  document.removeEventListener('mousemove', onConnDrag);
  document.removeEventListener('mouseup', cancelConnect);
  redrawEdges();
}
function bez(a, b) {
  const dx = Math.max(40, Math.abs(b.x - a.x) * 0.5);
  return `M ${a.x} ${a.y} C ${a.x + dx} ${a.y}, ${b.x - dx} ${b.y}, ${b.x} ${b.y}`;
}
function drawTemp(a, b) {
  let p = $('#tempedge');
  if (!p) { p = document.createElementNS('http://www.w3.org/2000/svg', 'path'); p.id = 'tempedge'; p.setAttribute('class', 'edge hot'); $('#edges').appendChild(p); }
  p.setAttribute('d', bez(a, b));
}
function redrawEdges() {
  const svg = $('#edges');
  svg.querySelectorAll('.edge,.edge-hit').forEach(n => n.remove());
  const byId = Object.fromEntries(state.nodes.map(n => [n.id, n]));
  state.edges.forEach(ed => {
    const s = byId[ed.source], t = byId[ed.target]; if (!s || !t) return;
    const a = portPos(s, 'out', ed.sourceHandle), b = portPos(t, 'in', ed.targetHandle);
    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    path.setAttribute('class', 'edge'); path.setAttribute('d', bez(a, b)); path.dataset.edge = ed.id;
    const hit = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    hit.setAttribute('class', 'edge-hit'); hit.setAttribute('d', bez(a, b));
    hit.addEventListener('dblclick', () => { state.edges = state.edges.filter(x => x.id !== ed.id); redrawEdges(); });
    hit.addEventListener('contextmenu', e => { e.preventDefault(); state.edges = state.edges.filter(x => x.id !== ed.id); redrawEdges(); });
    svg.appendChild(path); svg.appendChild(hit);
  });
}

/* ---------- canvas pan/zoom ---------- */
function wireCanvas() {
  const wrap = $('#canvaswrap');
  wrap.addEventListener('dragover', e => e.preventDefault());
  wrap.addEventListener('drop', e => {
    e.preventDefault(); const type = e.dataTransfer.getData('type'); if (!type) return;
    const w = screenToWorld(e.clientX, e.clientY); addNode(type, Math.round(w.x - NODE_W / 2), Math.round(w.y - 20));
  });
  let pan = null;
  wrap.addEventListener('mousedown', e => {
    if (e.target.closest('.node') || e.target.classList.contains('port')) return;
    pan = { x: e.clientX, y: e.clientY, tx: state.view.tx, ty: state.view.ty };
    selectNode(null); state.sel = null; renderInspector();
    document.querySelectorAll('.node').forEach(n => n.classList.remove('sel'));
  });
  document.addEventListener('mousemove', e => {
    if (!pan) return;
    state.view.tx = pan.tx + (e.clientX - pan.x); state.view.ty = pan.ty + (e.clientY - pan.y); applyTransform();
  });
  document.addEventListener('mouseup', () => pan = null);
  wrap.addEventListener('wheel', e => {
    e.preventDefault();
    const r = wrap.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
    const old = state.view.scale, s = Math.min(1.8, Math.max(0.35, old * (e.deltaY < 0 ? 1.1 : 0.9)));
    state.view.tx = mx - (mx - state.view.tx) * (s / old);
    state.view.ty = my - (my - state.view.ty) * (s / old);
    state.view.scale = s; applyTransform();
  }, { passive: false });
  document.addEventListener('keydown', e => {
    if ((e.key === 'Delete' || e.key === 'Backspace') && state.sel && !/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)) {
      state.edges = state.edges.filter(x => x.source !== state.sel && x.target !== state.sel);
      state.nodes = state.nodes.filter(n => n.id !== state.sel);
      const d = $('#n_' + state.sel); if (d) d.remove(); state.sel = null; renderInspector(); redrawEdges();
    }
  });
}

/* ---------- inspector ---------- */
function renderInspector() {
  const ins = $('#inspector');
  const node = state.nodes.find(n => n.id === state.sel);
  if (!node) { ins.innerHTML = '<div class="empty">Drag nodes from the left. Click a node to edit its settings.</div>'; return; }
  const spec = SPECS[node.type];
  ins.innerHTML = `<h3>${spec.icon} ${spec.label}</h3><div class="hint">${spec.description}</div>`;
  spec.params.forEach(p => {
    if (p.id === 'uploads' || (p.id === 'path' && node.type === 'mm.image')) return; // handled below
    const f = el('div', 'field'); f.appendChild(el('label', null, p.label));
    let input;
    if (p.type === 'select') { input = el('select'); p.options.forEach(o => { const op = el('option', null, o); op.value = o; if (o == node.data[p.id]) op.selected = true; input.appendChild(op); }); }
    else if (p.type === 'textarea') { input = el('textarea'); input.value = node.data[p.id] ?? ''; }
    else if (p.type === 'bool') { input = el('select'); ['true', 'false'].forEach(o => { const op = el('option', null, o); op.value = o; if (String(!!node.data[p.id]) === o) op.selected = true; input.appendChild(op); }); }
    else { input = el('input'); input.type = p.type === 'number' ? 'number' : 'text'; input.value = node.data[p.id] ?? ''; }
    input.addEventListener('change', () => {
      let v = input.value; if (p.type === 'number') v = parseFloat(v); if (p.type === 'bool') v = v === 'true';
      node.data[p.id] = v; if (p.id === 'label') renderNode(node);
    });
    f.appendChild(input); if (p.help) f.appendChild(el('div', 'hint', p.help)); ins.appendChild(f);
  });
  // label editor
  const lf = el('div', 'field'); lf.appendChild(el('label', null, 'Node label'));
  const li = el('input'); li.value = node.data.label || spec.label;
  li.addEventListener('change', () => { node.data.label = li.value; renderNode(node); });
  lf.appendChild(li); ins.appendChild(lf);
  // uploads
  if (node.type === 'input.docs' || node.type === 'mm.image') {
    const uf = el('div', 'field'); uf.appendChild(el('label', null, node.type === 'mm.image' ? 'Upload image' : 'Upload documents (PDF/txt/md)'));
    const fi = el('input'); fi.type = 'file'; fi.multiple = node.type === 'input.docs';
    if (node.type === 'mm.image') fi.accept = 'image/*';
    fi.addEventListener('change', async () => {
      const fd = new FormData(); [...fi.files].forEach(f => fd.append('files', f));
      $('#status').textContent = 'uploading…';
      const r = await (await fetch('/api/upload', { method: 'POST', body: fd })).json();
      const paths = r.files.map(x => x.path);
      if (node.type === 'mm.image') node.data.path = paths[0]; else node.data.uploads = paths.join('|');
      $('#status').textContent = paths.length + ' file(s) attached';
    });
    uf.appendChild(fi);
    if (node.data.uploads) uf.appendChild(el('div', 'hint', node.data.uploads.split('|').length + ' file(s) attached'));
    if (node.data.path) uf.appendChild(el('div', 'hint', 'image: ' + node.data.path.split(/[\\/]/).pop()));
    ins.appendChild(uf);
  }
}

/* ---------- run ---------- */
async function run() {
  $('#events').innerHTML = ''; $('#status').textContent = 'running…';
  document.querySelectorAll('.node').forEach(n => n.classList.remove('run', 'done', 'err'));
  let lastNode = null;
  const graph = { nodes: state.nodes.map(n => ({ id: n.id, type: n.type, data: n.data })), edges: state.edges };
  const body = JSON.stringify({ graph, llm: { provider: $('#provider').value } });
  let resp;
  try { resp = await fetch('/api/run/stream', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body }); }
  catch (err) { pushEvent({ kind: 'error', title: 'Network error', detail: String(err) }); $('#status').textContent = 'error'; return; }
  const reader = resp.body.getReader(); const dec = new TextDecoder(); let buf = '';
  while (true) {
    const { done, value } = await reader.read(); if (done) break;
    buf += dec.decode(value, { stream: true });
    let i; while ((i = buf.indexOf('\n\n')) >= 0) {
      const chunk = buf.slice(0, i); buf = buf.slice(i + 2);
      if (!chunk.startsWith('data: ')) continue;
      const obj = JSON.parse(chunk.slice(6));
      if (obj._final) { finalize(obj._final); continue; }
      if (obj._error) { pushEvent({ kind: 'error', title: 'Run error', detail: obj._error }); continue; }
      // trace event
      if (obj.kind === 'start') {
        if (lastNode) markNode(lastNode, 'done');
        markNode(obj.node_id, 'run'); lastNode = obj.node_id;
      }
      if (obj.kind === 'error') markNode(obj.node_id, 'err');
      pushEvent(obj);
    }
  }
  if (lastNode) markNode(lastNode, 'done');
}
function markNode(id, cls) {
  const d = $('#n_' + id); if (!d) return;
  d.classList.remove('run', 'done', 'err'); d.classList.add(cls);
}
function pushEvent(ev) {
  const box = $('#events');
  if (box.querySelector('.empty')) box.innerHTML = '';
  const e = el('div', 'ev k-' + (ev.kind || 'log'));
  e.innerHTML = `<div class="t">${ev.title || ev.kind || ''}</div>` + (ev.detail ? `<div class="d">${escapeHtml(ev.detail)}</div>` : '');
  if (ev.data && ev.data.hits) {
    const h = el('div', 'hits');
    ev.data.hits.forEach((x, i) => h.appendChild(el('div', 'hit', `<span class="sc">${(x.score ?? 0).toFixed ? x.score.toFixed(2) : x.score}</span> · ${escapeHtml((x.source || '') + ' ')}${escapeHtml(x.text || '')}`)));
    e.appendChild(h);
  }
  box.appendChild(e); box.scrollTop = box.scrollHeight;
}
function finalize(res) {
  $('#status').textContent = res.failed && res.failed.length ? 'done with errors' : 'done ✔';
  const box = $('#events');
  const m = res.metrics || {};
  const mm = el('div', 'metrics');
  [['nodes', state.nodes.length], ['llm calls', m.llm_calls], ['retrievals', m.retrievals], ['tool calls', m.tool_calls], ['elapsed s', m.elapsed]].forEach(([k, v]) => { if (v !== undefined) mm.appendChild(el('div', 'metric', `${k}: <b>${v}</b>`)); });
  box.appendChild(mm);
  let val = res.final;
  const fin = el('div', 'final');
  fin.textContent = (typeof val === 'string') ? val : JSON.stringify(val, null, 2);
  const head = el('div'); head.innerHTML = '<h3 style="margin:10px 0 4px">FINAL OUTPUT</h3>';
  box.appendChild(head); box.appendChild(fin); box.scrollTop = box.scrollHeight;
}
function escapeHtml(s) { return String(s).replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c])); }

/* ---------- toolbar + templates ---------- */
function wireToolbar() {
  $('#btnRun').addEventListener('click', run);
  $('#btnFit').addEventListener('click', fitView);
  $('#btnClear').addEventListener('click', () => { state.nodes = []; state.edges = []; state.sel = null; $('#world').innerHTML = ''; redrawEdges(); renderInspector(); });
  $('#btnExport').addEventListener('click', () => {
    const g = { name: 'my-graph', nodes: state.nodes, edges: state.edges };
    const blob = new Blob([JSON.stringify(g, null, 2)], { type: 'application/json' });
    const a = el('a'); a.href = URL.createObjectURL(blob); a.download = 'agentweave-graph.json'; a.click();
  });
  $('#btnImport').addEventListener('click', () => $('#fileImport').click());
  $('#fileImport').addEventListener('change', async e => { const f = e.target.files[0]; if (!f) return; loadGraph(JSON.parse(await f.text())); });
  const tp = $('#tmpl');
  $('#btnTemplates').addEventListener('click', async () => {
    if (tp.classList.contains('show')) { tp.classList.remove('show'); return; }
    const list = await (await fetch('/api/templates')).json();
    tp.innerHTML = '<h3 style="margin:2px 8px 6px">Prebuilt graphs</h3>';
    list.forEach(t => {
      const r = el('div', 'row', `<div><b>${t.name}</b><br><small>${t.description || ''}</small></div>`);
      r.addEventListener('click', () => { loadGraph(t.graph); tp.classList.remove('show'); });
      tp.appendChild(r);
    });
    if (!list.length) tp.innerHTML += '<div class="empty">No templates found</div>';
    tp.classList.add('show');
  });
}
function nodeHeight(node) {
  const sp = SPECS[node.type]; if (!sp) return 74;
  const rows = Math.max(sp.inputs.length, sp.outputs.length);
  return HEADER + 8 + rows * PORT_DY + 10;
}
function fitView() {
  if (!state.nodes.length) return;
  let minX = 1e9, minY = 1e9, maxX = -1e9, maxY = -1e9;
  state.nodes.forEach(n => {
    minX = Math.min(minX, n.x); minY = Math.min(minY, n.y);
    maxX = Math.max(maxX, n.x + NODE_W); maxY = Math.max(maxY, n.y + nodeHeight(n));
  });
  const wrap = $('#canvaswrap').getBoundingClientRect();
  const pad = 50, gw = maxX - minX, gh = maxY - minY;
  let s = Math.min((wrap.width - pad * 2) / gw, (wrap.height - pad * 2) / gh, 1);
  s = Math.max(0.3, s);
  state.view.scale = s;
  state.view.tx = pad - minX * s + Math.max(0, (wrap.width - pad * 2 - gw * s) / 2);
  state.view.ty = pad - minY * s;
  applyTransform();
}
function loadGraph(g) {
  state.nodes = []; state.edges = []; $('#world').innerHTML = ''; state.sel = null;
  (g.nodes || []).forEach(n => {
    const node = { id: n.id, type: n.type, data: n.data || {}, x: (n.position ? n.position.x : n.x) || 60, y: (n.position ? n.position.y : n.y) || 60 };
    if (!node.data.label && SPECS[n.type]) node.data.label = SPECS[n.type].label;
    state.nodes.push(node); renderNode(node);
  });
  state.edges = (g.edges || []).map(e => ({ id: e.id || uid('e'), source: e.source, sourceHandle: e.sourceHandle || 'out', target: e.target, targetHandle: e.targetHandle || 'in' }));
  redrawEdges(); renderInspector(); fitView();
}
boot();
