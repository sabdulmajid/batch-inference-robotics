import {policyTest} from './policy.js';
import {gpu} from './gpu.js';
import {installCuration} from './curation.js';
import {sha256} from './bundle.js';

const byId = id => document.getElementById(id);
const panel = byId('panel');
const hub = 'https://huggingface.co/datasets/';
const docs = 'https://github.com/sabdulmajid/batch-inference-robotics/blob/main/docs/';
const data = new Map();
let dispose = () => {}, revision = 0;
function load(name) {
  if (!data.has(name)) data.set(name, fetch('./data/' + name + '.json', {credentials:'omit'})
    .then(r => { if (!r.ok) throw Error('Cannot load ' + name); return r.json(); }));
  return data.get(name);
}
function el(tag, cls, ...children) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  node.append(...children);
  return node;
}
function link(name, href) {
  const a = el('a', '', name);
  a.href = href;
  if (!href.startsWith('#')) a.target = '_blank';
  a.rel = 'noreferrer';
  return a;
}
const note = (...s) => el('p','note', ...s);
const stack = (...nodes) => el('div','stack',...nodes);
const card = (...nodes) => el('section','card stack',...nodes);
function picker(label, items) {
  const select = el('select');
  select.setAttribute('aria-label', label);
  select.append(...items.map(([id, name]) => new Option(name, id)));
  return [el('label','',label, select), select];
}
function table(headers, rows) {
  const header = el('tr','', ...headers.map(h => el('th','',h)));
  const body = el('tbody');
  for (const row of rows) body.append(el('tr','',...row.map(x => el('td','',x))));
  return el('div','scroll',el('table','',el('thead','',header),body));
}
function svg(tag, attrs) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k,v] of Object.entries(attrs)) node.setAttribute(k,v);
  return node;
}
function summary(kicker, title, explanation, metric, bars, max) {
  const chart = el('div','chart',el('h3','',metric));
  for (const [name, value, suffix=''] of bars) {
    const bar = svg('svg',{'aria-hidden':true});
    bar.append(svg('rect',{width:value/max*100+'%',height:'100%',fill:chart.childElementCount===1?'#1a54bb':'#9baec5'}));
    chart.append(el('figure','',el('figcaption','row',name,el('strong','',value+suffix)),bar));
  }
  panel.append(el('section','hero card',el('div','',el('div','kicker',kicker),
    el('h2','',title),el('p','',explanation)),chart));
}
function references(name, report) {
  const a = link('Download results', './data/'+report+'.json');
  a.download = report+'.json';
  panel.append(el('div','controls', link('Methods and sources',docs+name+'.md'), a));
}

function yam({rack:r}, camera) {
  const {gap:g} = r;
  summary('Tool rack · 30 episodes', g.hits+' of '+r.onsets+' takeovers found',
    'Reviewing the largest gaps between commanded and measured positions found '+
    (g.hits/r.random_hits).toFixed(2)+'× the expected random count. The same rule raised '+
    g.false_alerts+' false alerts and missed '+g.missed_total+' takeovers.',
    'Hits in '+r.review_budget+' of '+r.windows+' windows', [
      ['Command–state gap',g.hits],['Random expectation',+r.random_hits.toFixed(2)],['Command change',r.change.hits]
    ],Math.max(g.hits,r.change.hits,r.random_hits));
  const [control,choose] = picker('Recording',r.episodes.map(e=>[e.id,'Episode '+e.id]));
  const body = stack(), heading = el('div','',el('h2','','Operator takeover timeline'),
    note('Place screwdrivers in the rack · 40 Hz · Each bar shows two seconds of motion.'));
  panel.append(card(el('div','row',heading,control),body));
  const ranks = new Map(g.selected.map((pair,i)=>[pair.join(),i+1]));
  let url, video, ticket=0, currentFile;
  function release() {
    ticket++;
    if (video) {
      video.ontimeupdate = video.onloadedmetadata = video.onerror = null;
      video.pause(); video.removeAttribute('src'); video.load();
    }
    if (url) URL.revokeObjectURL(url);
    video = url = currentFile = undefined;
  }
  dispose = release;
  function draw() {
    ticket++;
    const ep = r.episodes.find(e=>e.id===Number(choose.value));
    const scores = r.scores.filter(s=>s[0]===ep.id);
    const lookup = f => ranks.get([ep.id,f].join());
    const limit = Math.max(...scores.map(s=>s[2]));
    const chart = svg('svg',{class:'plot',viewBox:'0 0 1000 115',preserveAspectRatio:'none',
      role:'img','aria-label':'Command gap by episode time. The table gives exact times and outcomes.'});
    const x = f => 1000*f/ep.frames;
    for (const [,f,gap] of scores) {
      const h = limit ? gap/limit*85 : 0;
      chart.append(svg('rect',{x:x(f),y:114-h,width:x(76),height:h,fill:lookup(f)?'#1a54bb':'#9baec5'}));
    }
    for (const [start,end] of ep.interventions) chart.append(svg('rect',{
      x:x(start),width:x(end-start),y:6,height:13,rx:2,fill:'#16243a'}));
    const labels = el('div','legend',el('span','hit','Selected'),el('span','','Other eligible window'),
      el('span','operator','Operator control'));
    const takeovers = ep.interventions.map(([a,b])=>(a/40).toFixed(3)+'–'+(b/40).toFixed(3)+' s');
    const [filter,mode] = picker('Windows',[['selected','Selected or followed by takeover'],['all','All eligible windows']]);
    const list = el('div'), status = note(), player = el('div','player');
    const cam = ep.video, file = camera.files.find(v=>v.path.endsWith('file-'+String(cam.file).padStart(3,'0')+'.mp4'));
    const start = scores.find(s=>s[4].length)?.[1] ?? scores[0]?.[1] ?? 0;
    if (currentFile !== file) release();
    else video.pause();
    function jump(f) {
      video.currentTime = cam.start_s+f/40;
      status.textContent = 'Episode time '+(f/40).toFixed(3)+' s · Camera time '+video.currentTime.toFixed(3)+' s';
    }
    function mount() {
      player.replaceChildren(video);
      video.ontimeupdate = () => {
        if (video.currentTime >= cam.start_s+ep.frames/40 || video.currentTime < cam.start_s-.001) {
          video.pause(); status.textContent = 'Outside this episode. Select a window to return.';
        } else status.textContent = 'Episode time '+(video.currentTime-cam.start_s).toFixed(3)+' s';
      };
      video.onerror = () => { status.textContent = 'Cannot decode this recording. Use a browser with AV1 support.'; };
      if (video.readyState) jump(start);
      else video.onloadedmetadata = () => jump(start);
    }
    function renderRows() {
      const filtered = scores.filter(([,f,,,onsets]) => mode.value==='all'||lookup(f)||onsets.length);
      const rows = filtered.map(([,f,gap,change,onsets])=>{
        const seconds = f/40+'–'+(f/40+2)+' s';
        const seek = el('button','',seconds);
        seek.onclick = () => jump(f);
        return [video ? seek : seconds,gap.toFixed(5),change.toFixed(5),lookup(f) || 'Outside top 193',
          onsets.length ? onsets.map(s=>(s/40).toFixed(3)+' s').join(', ') : 'None'];
      });
      list.replaceChildren(rows.length ? table(['Episode time','Mean gap','Mean change','Review rank','Takeover in next 2 s'],rows)
        : note('No windows in this view. Select all eligible windows.'));
    }
    const upload = el('input');
    upload.type='file'; upload.accept='video/mp4';
    const source = el('details','',el('summary','','Check this episode against the source video'),
      note('Get ',link(file.path.split('/').pop(), hub+camera.source+'/'+file.path),' from Hugging Face ('+
        Math.ceil(file.bytes/1e6)+' MB). Select that file here to verify it and jump to an interval. Video stays local.'),
      el('label','','Select original AV1 video',upload));
    upload.onchange = async () => {
      const f = upload.files[0]; if (!f) return;
      upload.value='';
      const token = ++ticket;
      status.textContent='Verifying local video…';
      try {
        if (f.size!==file.bytes || await sha256(await f.arrayBuffer())!==file.sha256)
          throw Error('This video does not match the selected episode.');
        if(token!==ticket) return;
        release(); currentFile=file; url=URL.createObjectURL(f);
        video=el('video'); video.controls=true; video.playsInline=true; video.src=url;
        mount(); renderRows();
      } catch(e) { if(token===ticket) status.textContent=e.message; }
    };
    if(video) mount();
    status.setAttribute('role','status');
    mode.onchange=renderRows; renderRows();
    body.replaceChildren(el('figure','',chart,el('figcaption','row note','0 s',labels,(ep.frames/40).toFixed(2)+' s')),
      el('div','',el('strong','',takeovers.length?'Operator control from '+takeovers.join(', '):'No operator takeover'),
        note('A hit means the operator took control in the next two seconds. Blank regions lack an eligible window.')),
      source,player,status,filter,list);
  }
  choose.onchange = draw; draw(); references('FIELD_DATASETS','field-results');
}

function folding({folding:f, inventory}) {
  summary('Fold the brown tea towel · 28 attempts', 'The seven smallest gaps missed every clean fold',
    'Operators marked six successes, two suboptimal folds and 20 failures. Shortest first found all six successes. Trimming successful recordings can give that rule an advantage.',
    'Successful folds in seven picks',[['Smallest gap',f.gap.hits],['Random expectation',f.random_hits],['Shortest first',f.shortest.hits]],7);
  const [ctrl,filter] = picker('Show attempts',[['all','All 28'],['gap','Smallest gaps'],['shortest','Shortest first']]);
  const list = el('div');
  function render() {
    const method = f[filter.value];
    const rows = method ? method.ids.map(id=>f.attempts.find(a=>a.id===id)) : f.attempts;
    list.replaceChildren(table(['Episode','Policy','Operator label','Duration','Mean gap','Rows / stats count'],
      rows.map(a=>[a.id,a.policy,a.outcome,(a.frames/20).toFixed(2)+' s',a.gap.toFixed(4),a.frames+' / '+a.stats_frames])));
  }
  filter.onchange=render; render();
  panel.append(card(el('div','row',el('h2','','Seven policies · four attempts each'),ctrl),list,
    note('Mean gap uses source units across all joints. The score cannot tell whether the towel ended up folded.')),
    card(el('h2','','Check statistics before selecting data'),note('The published action or state counts differ from the retained length in these ArmnetBench inventories. Check the retained rows before using those statistics.'),
      table(['Inventory','Episodes','Mismatches','Excess action counts'],['arm','dual'].map((k,i)=>{
        const v=inventory[k]; return [i?'Bimanual SO101':'Single SO101', v.episode_count, v.stats_count_mismatches, v.excess_action_counts];
      })),el('div','',link('Inspect your dataset','#inspect'))));
  references('FIELD_DATASETS','field-results');
}

function arena(a) {
  const joint=a.binary_counts.neither;
  summary('RoboArena · 15 matched pairs','Reviewers chose a winner in '+a.binary_tied_decisive+' of '+joint+' joint failures',
    'A preferred failure still counts as a failure. In all 13 decisive pairs, the human choice agreed with the higher partial score. Both ratings came from the same evaluation.',
    'Pairs by binary outcome',[['Both failed',joint],['One succeeded',a.binary_counts.one],['Both succeeded',a.binary_counts.both]],a.sessions);
  const [ctrl,filter] = picker('Pairs',[['all','All sessions'],['failed','Both failed'],['tie','Preference tied']]);
  const list = el('div');
  function render() {
    const rows = a.rows.filter(e=>filter.value==='all'||(filter.value==='tie'?e.preference==='tie':!e.A.binary&&!e.B.binary));
    list.replaceChildren(table(['Session ID','Policy A','A partial','Policy B','B partial','Preferred'],
      rows.map(e=>[e.session_id.slice(0,8),e.A.policy,e.A.partial,e.B.policy,e.B.partial,e.preference])));
  }
  filter.onchange=render; render();
  panel.append(card(el('div','row',el('h2','','Human judgments'),ctrl),note('Partial completion ranges from 0 to 1. Each matchup occurs once or twice. The sample cannot rank policies.'),list));
  references('FIELD_ARENA','field-arena');
}

function media(m, source) {
  const {cache,stream} = m.methods;
  summary('ArmnetBench · 12 ACT recordings',m.speedup.toFixed(2)+'× faster CPU preparation',
    'All '+m.totals.slots.toLocaleString('en-US')+' image slots matched in order, pixels and time. Peak memory fell from '+
    Math.round(cache.peak_rss_mib)+' to '+Math.round(stream.peak_rss_mib)+' MiB. No model ran.',
    'Median for 36 videos · two passes each',[['Stream',+stream.median_s.toFixed(2),' s'],['Released cache',+cache.median_s.toFixed(2),' s']],Math.ceil(cache.median_s));
  const rows = m.episodes.map((e,i)=>{
    const cameras=source.episodes.find(v=>v.id===e.id).cameras;
    const seconds=method=>method.runs.map(run=>run.episode_seconds[i].toFixed(2)).join(' / ');
    return [e.id.replaceAll('_',' '),e.duration_s+' s',e.windows,seconds(cache),seconds(stream),
      el('div','controls',...Object.entries(cameras).map(([key,v])=>link(key.replace('_',' '),hub+source.dataset+'/resolve/'+source.revision+'/'+v.path)))];
  });
  panel.append(card(el('h2','','Three-camera recordings'),note('Times include validation, scheduling, decoding and composition. Each cell shows both passes in seconds. Camera links open the original files on Hugging Face.'),
    table(['Task / policy / ID','Length','Windows','Cache','Stream','Source video'],rows)));
  references('FIELD_MEDIA','field-media');
}

function captions(result, source, outcomes, hardware) {
  const run = (hardware.paired || hardware.pilot).candidate;
  if (run.export_sha256 !== result.export_sha256 || run.episodes.length !== result.episodes.length)
    throw Error('The measurement and the video results differ.');
  dispose = gpu(panel, result, source, outcomes);
  const count = result.episodes.length;
  byId('scope').textContent = count+' annotated recording'+(count === 1 ? '' : 's')+' · '+run.devices.length+' RTX 3090 GPUs';
  panel.append(note('Full annotation run · '+run.native_inputs+' model calls · '+run.captions+
    ' captions · '+run.subprocess_seconds.toFixed(1)+' s including model loading · ',
    link('GPU measurements', './data/field-hardware.json')));
  references('ROBOT_HARDWARE','field-captions');
  const outcomesFile = link('Download dataset labels', './data/field-outcomes.json');
  outcomesFile.download = 'field-outcomes.json';
  const raw = link('Download labels (JSONL)', './data/field-labels.jsonl');
  raw.download = 'field-labels.jsonl';
  panel.lastElementChild.append(raw, outcomesFile);
  panel.append(note('Video from ArmnetBench v0.1. ', link('Recording terms', './data/NOTICE.txt'),
    ' · ', link('Apache 2.0', './data/LICENSE-ArmnetBench.txt'),
    ' · ', link('FLORA research license', './data/LICENSE-NVIDIA.txt')));
}

async function route() {
  dispose(); dispose=()=>{};
  const id=++revision, local=location.hash==='#inspect';
  byId('error').hidden=true;
  byId('results').hidden=local; byId('inspect').hidden=!local;
  const key=['policy','gpu','folding','arena','media','inspect'].includes(location.hash.slice(1))?location.hash.slice(1):'yam';
  for(const a of document.querySelectorAll('nav a')) {
    if(a.id==='results-link'?!local:a.hash==='#'+key) a.setAttribute('aria-current','page');
    else a.removeAttribute('aria-current');
  }
  const study = key === 'policy';
  document.querySelector('#results h1').textContent = study ? 'Training data test' : 'Physical robot results';
  const footer = document.querySelector('footer');
  footer.querySelector('span').textContent = study ? 'Simulation · Saved results' : 'Recorded attempts · No live inference';
  footer.querySelector('a').href=docs+(study?'POLICY_STUDY':'FIELD_PROTOCOL')+'.md';
  if(local) return;
  if(study) byId('scope').textContent='Simulation · 2 tasks · 96 trials';
  else byId('scope').textContent = key === 'gpu' ? '' : '100 recorded attempts · 3 datasets';
  panel.replaceChildren('Loading reports…');
  const showStudy = (results,replays) => {
    dispose = policyTest(panel,results,replays,{el,svg,note,table,card});
    references('POLICY_STUDY','policy-results');
    const a = link('Download replay data','./data/policy-replay.json');
    a.download='policy-replay.json';
    panel.lastElementChild.append(a);
  };
  const [render,...names] = {policy:[showStudy,'policy-results','policy-replay'],yam:[yam,'field-results','camera'],folding:[folding,'field-results'],
    arena:[arena,'field-arena'],gpu:[captions,'field-captions','recordings','field-outcomes','field-hardware'],media:[media,'field-media','recordings']}[key];
  try {
    const results=await Promise.all(names.map(load));
    if(id!==revision) return;
    panel.replaceChildren();render(...results);
  } catch(e) {
    if(id!==revision) return;
    panel.replaceChildren(); data.clear();
    byId('error').hidden=false; byId('error').textContent='Could not display this report. Reload or open the GitHub results. '+e.message;
  }
}
document.querySelector('.skip').onclick = event => {
  event.preventDefault();
  byId('content').focus();
};
installCuration(byId('curation'));
window.addEventListener('hashchange',route);
route();
