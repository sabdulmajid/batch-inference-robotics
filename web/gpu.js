import {sha256} from './bundle.js';
import {PLAYBACK_CLOCK_TOLERANCE_S} from './timeline.js';

const views = {top:'Top', left_wrist:'Left wrist', right_wrist:'Right wrist'};
const tasks = {transfer_cube:'Cube transfer', open_lamp_door:'Lamp door', insert_candle:'Candle insertion'};

function el(tag, cls, ...content) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  node.append(...content);
  return node;
}

export function captionAt(segments, seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return -1;
  const time = seconds + PLAYBACK_CLOCK_TOLERANCE_S;
  return segments.findIndex(s => s.start_s <= time && time < s.end_s);
}

export async function verifyCamera(file, expected) {
  if (file.size !== expected.bytes || await sha256(await file.arrayBuffer()) !== expected.sha256)
    throw Error('This file does not match the selected recording and camera. Select the original MP4.');
}

export function repeatedCaption(segments, i) {
  return i > 0 && segments[i].caption === segments[i-1].caption;
}

export function gpu(panel, data, source, outcomes) {
  if (outcomes.schema !== 'bir.field.outcomes.v1' || outcomes.dataset !== source.dataset ||
      outcomes.revision !== source.revision || outcomes.manifest_sha256 !== data.manifest_sha256)
    throw Error('Recording and outcome sources differ.');
  if (data.schema !== 'bir.field.captions.v1' || !data.episodes?.length)
    throw Error('No verified recording is available.');
  const select = el('select');
  select.setAttribute('aria-label','Recording');
  for (const ep of data.episodes) {
    const [task, policy, number] = ep.id.split('/');
    if (outcomes.episodes.filter(e => e.id === ep.id).length !== 1 ||
        !source.episodes.some(e => e.id === ep.id) || !(ep.duration_s > 0) ||
        !ep.segments?.length || ep.segments.some(s => !Number.isFinite(s.start_s) ||
          !Number.isFinite(s.end_s) || s.start_s < 0 || s.end_s <= s.start_s ||
          s.end_s > ep.duration_s + .001 || !s.caption?.trim()) ||
        ep.segments.some((s,i) => i > 0 && ep.segments[i-1].end_s > s.start_s))
      throw Error('Caption or recording data is incomplete.');
    select.append(new Option((tasks[task] || task) + ' · ' + policy.toUpperCase() + ' ' + Number(number), ep.id));
  }
  const initial = new URLSearchParams(location.search).get('recording');
  if (data.episodes.some(e => e.id === initial)) select.value = initial;
  const cameras = el('div','gpu-cameras');
  cameras.setAttribute('role','group');
  cameras.setAttribute('aria-label','Camera');
  const player = el('div','gpu-player'), status = el('p','note');
  status.setAttribute('role','status');
  const link = el('a','','Original MP4');
  link.target = '_blank';
  link.rel = 'noreferrer';
  const file = el('input');
  file.type = 'file';
  file.accept = 'video/mp4';
  const local = el('label','','Select the downloaded MP4 to play it locally', file);
  const task = el('span'), outcome = el('strong','gpu-outcome');
  const heading = el('h3'), list = el('ol','gpu-labels');
  panel.append(el('section','card stack gpu-review',
    el('div','row',el('div','',el('p','kicker','ArmnetBench · Recorded ACT policy'),
      el('h2','','Inspect FLORA captions')),el('label','','Recording',select)),
    el('div','row gpu-task',task,outcome),
    el('div','gpu-grid',
      el('div','gpu-column', cameras, player, el('div','row',status,link),local),
      el('div','gpu-column', heading,
        el('p','note','Select an interval to check the model’s description against the video.'),list))));

  let video, url, request, episode, role, seconds, active, ticket = 0;
  function release() {
    ticket++;
    request?.abort();
    if (video) {
      video.onloadedmetadata = video.ontimeupdate = video.onseeked = video.onerror = null;
      video.pause();
      video.removeAttribute('src');
      video.load();
    }
    if (url) URL.revokeObjectURL(url);
    video = url = request = undefined;
    player.replaceChildren();
  }
  function mark(time) {
    seconds = time;
    const index = captionAt(episode.segments,time);
    if (active === index) return;
    list.children[active]?.firstChild.removeAttribute('aria-current');
    active = index;
    const row = list.children[index];
    if (!row) return;
    row.firstChild.setAttribute('aria-current','time');
    if (!list.matches(':focus-within, :hover') &&
        (row.offsetTop < list.scrollTop || row.offsetTop + row.offsetHeight > list.scrollTop + list.clientHeight))
      list.scrollTop = row.offsetTop;
  }

  async function load(view, chosen) {
    const record = source.episodes.find(e => e.id === episode.id).cameras[view];
    if (video?.readyState) mark(video.currentTime);
    release();
    role = view;
    for (const button of cameras.children) button.setAttribute('aria-pressed',String(button.value === role));
    link.href = 'https://huggingface.co/datasets/'+source.dataset+'/resolve/'+source.revision+'/'+record.path;
    local.hidden = true;
    const token = ticket;
    status.textContent = 'Checking camera file…';
    try {
      if (!chosen) {
        request = new AbortController();
        const r = await fetch('./data/'+record.sha256+'.mp4', {
          mode:'same-origin', credentials:'omit', signal:request.signal
        });
        if (!r.ok) throw Error('Video unavailable. Download the original MP4 below.');
        chosen = await r.blob();
      }
      await verifyCamera(chosen,record);
      if (token !== ticket) return;
      video = el('video');
      video.setAttribute('aria-label',select.selectedOptions[0].text+' · '+views[role]+' camera');
      video.controls = video.playsInline = true;
      video.onloadedmetadata = () => {
        video.currentTime = seconds;
        status.textContent = 'Verified MP4 · '+episode.duration_s+' s';
      };
      video.ontimeupdate = video.onseeked = () => mark(video.currentTime);
      video.onerror = () => {
        release();
        status.textContent = 'Cannot play this video. Use a browser with H.264 support.';
        local.hidden = false;
      };
      url = URL.createObjectURL(chosen);
      video.src = url;
      player.replaceChildren(video);
    } catch (error) {
      if (token !== ticket) return;
      status.textContent = error.message;
      local.hidden = false;
    }
  }
  for (const [view,name] of Object.entries(views)) {
    const button = el('button','',name);
    button.value = view;
    button.onclick = () => { if (view !== role) load(view); };
    cameras.append(button);
  }
  file.onchange = () => {
    const choice = file.files[0];
    file.value = '';
    if (choice) load(role,choice);
  };
  function draw() {
    release();
    episode = data.episodes.find(e => e.id === select.value);
    const label = outcomes.episodes.find(e => e.id === episode.id);
    task.textContent = label.task;
    outcome.textContent = 'Dataset outcome · '+label.quality_label;
    heading.textContent = episode.segments.length+' generated caption'+(episode.segments.length === 1 ? '' : 's');
    list.replaceChildren(...episode.segments.map((s,i) => {
      const button = el('button','', el('strong','',s.start_s+'–'+s.end_s+' s'),s.caption);
      if (repeatedCaption(episode.segments,i))
        button.append(el('small','gpu-repeat','Review · Same text as previous interval'));
      button.onclick = () => {
        mark(s.start_s);
        if (video?.readyState) video.currentTime = seconds;
        else if (!local.hidden) status.textContent = 'Select the camera file to start at '+seconds+' s.';
      };
      return el('li','',button);
    }));
    active = -1;
    list.scrollTop = 0;
    mark(0);
    load('top');
  }
  select.onchange = draw;
  draw();
  return release;
}
