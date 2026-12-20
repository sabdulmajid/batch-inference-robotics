const decisions = ['keep', 'exclude', 'review'];
const text = v => typeof v === 'string' && v.trim().length > 0;
const uint = v => Number.isSafeInteger(v) && v >= 0;
const digest = v => typeof v === 'string' && /^[a-f0-9]{64}$/.test(v);
const strings = a => Array.isArray(a) && a.every(text) && new Set(a).size === a.length;
function check(ok, message) { if (!ok) throw Error(message); }

// JSON.parse keeps only the last duplicate key. Reject ambiguous input before using it.
export function readJSON(source) {
  const value = JSON.parse(source), stack = [];
  for (const [token] of source.matchAll(/"(?:[^"\\]|\\.)*"\s*:?|[{}]/g)) {
    if (token === '{') stack.push(new Set());
    else if (token === '}') stack.pop();
    else if (token.endsWith(':')) {
      const key = JSON.parse(token.slice(0, -1)), keys = stack.at(-1);
      check(!keys.has(key), 'Duplicate field in JSON.');
      keys.add(key);
    }
  }
  return value;
}

export function validateInspection(r) {
  check(r?.schema === 'bir.inspection.v1' && digest(r.dataset_id) && Array.isArray(r.episodes) &&
    r.episode_count === r.episodes.length && r.episode_count > 0 && Number.isFinite(r.fps) && r.fps > 0 &&
    uint(r.frame_count) && uint(r.action_dim) && r.action_dim > 0 && strings(r.camera_keys) &&
    typeof r.split_verified === 'boolean', 'Open the JSON report from bir dataset-inspect.');
  const verified = r.rows_id != null;
  check(verified ? digest(r.rows_id) && r.verified_rows === r.frame_count : r.verified_rows === 0,
    'Row identity and verification count disagree.');
  let frames = 0, mismatches = 0;
  const tasks = new Set();
  r.episodes.forEach((e, i) => {
    const error = 'Invalid inspection for episode ' + i;
    check(e?.episode_index === i && uint(e.length) && e.length > 0 && strings(e.tasks) && e.tasks.length &&
      (e.policy_type === null || typeof e.policy_type === 'string') && e.duration_s === e.length / r.fps, error);
    const counts = [e.action_stats_count, e.state_stats_count];
    check(counts.every(n => n === null || uint(n)) &&
      e.stats_count_mismatch === counts.some(n => n !== null && n !== e.length), error);
    const range = e.action_range, channels = e.constant_action_channels;
    if (range === null) check(!verified && channels === null, error);
    else {
      check(Array.isArray(range) && range.length === r.action_dim &&
        range.every(x => Number.isFinite(x) && x >= 0) && Array.isArray(channels), error);
      const flat = range.flatMap((v, j) => v === 0 ? [j] : []);
      check(flat.length === channels.length && flat.every((v, j) => v === channels[j]), error);
    }
    check(verified ? uint(e.static_steps) && e.static_steps < e.length : e.static_steps === null, error);
    const hold = e.longest_hold;
    if (hold != null) check(uint(hold.start_frame) && uint(hold.stop_frame) && hold.stop_frame <= e.length &&
      hold.stop_frame > hold.start_frame + 1 && hold.stop_frame - hold.start_frame <= e.static_steps + 1, error);
    frames += e.length;
    mismatches += Number(e.stats_count_mismatch);
    e.tasks.forEach(t => tasks.add(t));
  });
  check(frames === r.frame_count && mismatches === r.stats_count_mismatches && tasks.size === r.task_count,
    'Inspection totals disagree with episode details.');
  return r;
}

export function readSelection(report, selection) {
  check(selection?.schema === 'bir.selection.v1' && selection.dataset_id === report.dataset_id &&
    (selection.rows_id ?? null) === (report.rows_id ?? null) &&
    Object.keys(selection).every(k => ['schema', 'dataset_id', 'rows_id', 'episodes'].includes(k)),
    'Select decisions for this dataset and the same verification level.');
  check(Array.isArray(selection.episodes) && selection.episodes.length, 'Record at least one decision.');
  const result = new Map();
  for (const row of selection.episodes) {
    const i = row?.episode_index;
    check(uint(i) && i < report.episode_count && !result.has(i), 'Unknown or duplicate episode.');
    check(Object.keys(row).length === 3 && decisions.includes(row.decision) && text(row.reason),
      'Every decision needs a reason.');
    result.set(i, row);
  }
  return result;
}

export function exportSelection(report, choices) {
  const selection = {schema: 'bir.selection.v1', dataset_id: report.dataset_id,
    ...(report.rows_id ? {rows_id: report.rows_id} : {}),
    episodes: [...choices.values()].sort((a, b) => a.episode_index - b.episode_index)};
  readSelection(report, selection);
  return selection;
}

export function installCuration(container) {
  function el(tag, content = '', className = '') {
    const node = document.createElement(tag);
    node.textContent = content;
    node.className = className;
    return node;
  }
  function group(parent, name, ...children) {
    const box = el('div', '', name);
    box.append(...children);
    parent.append(box);
    return box;
  }
  function control(label, id, kind, options) {
    const node = el(options ? 'select' : kind === 'textarea' ? 'textarea' : 'input');
    node.id = id;
    if (options) for (const [value, name] of options) node.add(new Option(name, value));
    else if (kind !== 'textarea') node.type = kind;
    if (kind === 'file') node.accept = '.json,application/json';
    const wrap = el('label', label);
    wrap.append(node);
    return [wrap, node];
  }
  function button(name, click, style) {
    const b = el('button', name, style);
    b.type = 'button';
    b.onclick = click;
    return b;
  }
  let report, choices = new Map(), page = 0, index, dirty = false, request = 0;
  const pageSize = 100;
  const [openLabel, open] = control('Inspection JSON', 'inspection-file', 'file');
  const [loadLabel, load] = control('Reopen selection', 'selection-file', 'file');
  const [findLabel, find] = control('Episode, task or policy', 'episode-search', 'search');
  const [filterLabel, filter] = control('Show', 'episode-filter', '', [
    ['all','All episodes'], ['mismatch','Count mismatch'], ['constant','Constant channels'],
    ['repeats','Repeated commands'], ['recorded','Recorded decisions'], ['undecided','No decision']]);
  const [pickLabel, pick] = control('Decision', 'episode-decision', '', decisions.map(d => [d, d]));
  const [reasonLabel, reason] = control('Reason (required)', 'episode-reason', 'textarea');
  reason.required = true;
  reason.spellcheck = find.spellcheck = false;
  reason.autocomplete = find.autocomplete = 'off';
  const status = el('p', 'Open a bir dataset-inspect report. Files stay in this tab.', 'note');
  status.id = 'curation-status';
  status.setAttribute('role', 'status');
  const summary = el('p'), counts = el('p'), position = el('span'), title = el('h3'), details = el('p');
  const previous = button('Previous', () => { page--; render(); });
  const next = button('Next', () => { page++; render(); });
  const save = button('Download selection', download, 'primary');
  const table = el('table'), body = el('tbody'), header = table.createTHead().insertRow();
  for (const h of ['Episode', 'Task / policy', 'Frames', 'Checks', 'Decision / reason']) header.append(el('th', h));
  table.append(body);
  const panel = group(container, 'stack');
  group(panel, 'controls', openLabel, loadLabel);
  panel.append(status);
  const work = group(panel, 'stack', summary);
  group(work, 'row', counts, save);
  const editor = group(work, 'card stack', title, details, pickLabel, reasonLabel);
  group(editor, 'controls', button('Record decision', record, 'primary'), button('Cancel', () => { editor.hidden = true; }));
  group(work, 'controls', findLabel, filterLabel);
  group(work, 'scroll', table);
  group(work, 'row', previous, position, next);
  work.hidden = editor.hidden = load.disabled = true;
  const draft = () => !editor.hidden && (reason.value !== (choices.get(index)?.reason ?? '') ||
    pick.value !== (choices.get(index)?.decision ?? 'review'));
  window.addEventListener('beforeunload', e => {
    if (dirty || draft()) { e.preventDefault(); e.returnValue = true; }
  });
  for (const input of [open, load]) input.onchange = async () => {
    const file = input.files[0], ticket = ++request;
    input.value = '';
    if (!file) return;
    try {
      check(file.size <= 32 * 1024 ** 2, 'Choose a JSON file up to 32 MiB.');
      const data = readJSON(new TextDecoder('utf-8', {fatal:true}).decode(await file.arrayBuffer()));
      if (ticket !== request) return;
      const incoming = input === open ? validateInspection(data) : report;
      const entries = input === open ? new Map() : readSelection(report, data);
      if ((dirty || draft()) && !confirm('Replace decisions and discard unsaved changes?')) return;
      report = incoming; choices = entries; dirty = false; editor.hidden = true;
      work.hidden = load.disabled = false;
      summary.textContent = `${report.episode_count} episodes · ${report.frame_count} frames · ${report.fps} Hz · ${report.stats_count_mismatches} count mismatches · ${report.rows_id ? 'Rows verified' : 'Metadata only'}`;
      filter.querySelector('[value=repeats]').disabled = !report.rows_id;
      status.textContent = 'Only keep decisions enter keep_indices. Check split membership before training.' +
        (report.rows_id ? '' : ' Run with --verify-rows to check repeats.');
      find.value = ''; filter.value = 'all'; page = 0; render();
    } catch (e) {
      if (ticket === request) status.textContent = 'Cannot open file. ' +
        (e instanceof SyntaxError ? 'Choose valid JSON.' : e.message);
    }
  };
  find.oninput = filter.onchange = () => { page = 0; render(); };
  function edit(e) {
    if (draft() && !confirm('Discard the unfinished decision?')) return;
    index = e.episode_index;
    const hold = e.longest_hold, row = choices.get(index);
    const channels = e.constant_action_channels;
    title.textContent = 'Episode ' + index + ' · ' + e.tasks.join(', ');
    details.textContent = `${e.length} frames · Action count ${e.action_stats_count ?? 'unknown'} · State count ${e.state_stats_count ?? 'unknown'} · Constant channels ${channels ? channels.join(', ') || 'none' : 'unknown'}` +
      (hold ? ` · Longest repeat from frame ${hold.start_frame} to ${hold.stop_frame - 1}` : '');
    pick.value = row?.decision ?? 'review'; reason.value = row?.reason ?? '';
    editor.hidden = false; pick.focus();
  }
  function record() {
    if (!text(reason.value)) { status.textContent = 'Enter a reason for this decision.'; reason.focus(); return; }
    choices.set(index, {episode_index:index, decision:pick.value, reason:reason.value});
    editor.hidden = true; dirty = true; render();
    status.textContent = 'Recorded episode ' + index + ' in this tab. Download to keep your changes.';
  }
  function download() {
    if (draft()) { status.textContent = 'Record or cancel your unfinished decision before download.'; reason.focus(); return; }
    const file = new Blob([JSON.stringify(exportSelection(report, choices), null, 2)], {type:'application/json'});
    const a = el('a');
    a.href = URL.createObjectURL(file); a.download = 'choices.json'; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 30000);
    dirty = false; status.textContent = 'Download requested. Check choices.json before closing this tab.';
  }
  function render() {
    const q = find.value.trim().toLowerCase();
    const list = report.episodes.filter(e => {
      const id = e.episode_index, decided = choices.has(id);
      return ({all:true, mismatch:e.stats_count_mismatch, constant:e.constant_action_channels?.length,
        repeats:e.static_steps, recorded:decided, undecided:!decided})[filter.value] &&
        (!q || String(id) === q || [e.policy_type, ...e.tasks].some(t => t?.toLowerCase().includes(q)));
    });
    page = Math.max(0, Math.min(page, Math.ceil(list.length / pageSize) - 1));
    const start = page * pageSize;
    previous.disabled = page === 0; next.disabled = start + pageSize >= list.length;
    position.textContent = list.length ? `${start+1}–${Math.min(start+pageSize,list.length)} of ${list.length}` : 'No matching episodes';
    save.disabled = !choices.size;
    counts.textContent = decisions.map(d => d + ' ' + [...choices.values()].filter(x => x.decision === d).length).join(' · ') +
      (dirty ? ' · Unsaved' : '');
    body.replaceChildren();
    for (const e of list.slice(start, start + pageSize)) {
      const tr = body.insertRow(), id = e.episode_index, row = choices.get(id), checks = [];
      if (e.stats_count_mismatch) checks.push('Count mismatch');
      if (e.constant_action_channels?.length) checks.push(e.constant_action_channels.length + ' constant channels');
      if (e.static_steps) checks.push(e.static_steps + ' repeats');
      tr.insertCell().append(button('Episode ' + id, () => edit(e)));
      for (const value of [[...e.tasks, e.policy_type].filter(Boolean).join(' · '), e.length, checks.join(' · ') || '—',
        row ? row.decision + ' · ' + row.reason : 'Undecided']) tr.insertCell().textContent = value;
    }
  }
}
