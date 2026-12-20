// Measured simulator positions. The second projection omits one horizontal axis.
export function verifyReplay(task, replay, id) {
  const first = task.groups[0], start = first.trials[0];
  if ((replay.scene.axis !== (id==='lift'?'x':'y')) ||
      replay.traces.all.xyz_mm[0].join() !== replay.traces.short.xyz_mm[0].join() ||
      first.seed !== replay.seed || start.reset !== replay.reset ||
      start.initial !== replay.initial || replay.hz !== 20)
    throw Error('The replay and trial have different starts.');
  for (const key of ['all','short']) {
    const trace = replay.traces[key];
    if (trace.steps !== start[key].steps || trace.success !== start[key].success ||
        trace.xyz_mm.length !== trace.steps + 1 || trace.xyz_mm.some(
          row => row.length !== 6 || !row.every(Number.isFinite)))
      throw Error('The replay does not match the trial.');
  }
}

export function policyTest(panel, report, replays, {el,svg,note,table,card}) {
  if (report.schema !== 'bir.policy-results.v1' || replays.schema !== 'bir.policy-replay.v1'
      || replays.columns.join() !== 'hand_x,hand_y,hand_z,object_x,object_y,object_z')
    throw Error('Unsupported policy data.');
  const tasks = [['can','Place the can'], ['lift','Lift the cube']];
  const arms = ['all','random','short'];
  for (const [id] of tasks) verifyReplay(report.tasks[id],replays.tasks[id],id);
  const totals = tasks.map(([id,label]) => {
    const {successes,starts} = report.tasks[id].summary;
    const best = Math.max(...arms.map(k=>successes[k]));
    return [label,...arms.map(k => {
      const score = successes[k]+' / '+starts;
      return successes[k] === best ? el('strong','',score) : score;
    })];
  });
  const intro = el('section','card study-intro',
    el('div','',el('div','kicker','Robomimic · Behavior cloning'),
      el('h2','','Do shorter demonstrations help?'),
      el('p','', 'Same policy and training budget. Each half keeps 15 demonstrations from each of nine starting areas.')),
    el('div','',el('h3','','Successful trials'),
      table(['Task','All 270','Random 135','Short 135'],totals)));
  const choices = el('div','controls'), views = el('div','stack');
  const buttons = tasks.map(([id,label]) => {
    const b = el('button','',label);
    b.onclick = () => show(id);
    choices.append(b);
    return b;
  });
  const replay = card(el('div','row',el('h2','','Compare one start'),choices),views);
  const details = el('details','card',el('summary','','See all 32 matched starts'),
    note('The same policy learned from human demonstrations four times per condition. Each seed sets the initial weights. Each start sets the simulated scene. A timeout means the policy used all 500 steps without success.'),
    note('Short had to beat each control in total and for at least three of four seeds on each task.'));
  for (const [id,label] of tasks) {
    const rows = report.tasks[id].groups.flatMap(group => group.trials.map(t =>
      [group.seed,t.reset,...arms.map(k => t[k].success ? t[k].steps+' steps' : 'Timeout')]));
    details.append(el('h3','',label),table(['Seed','Start','All','Random','Short'],rows));
  }
  const verdict = report.passed ? 'The filter passed the directional test on both tasks. This small study needs replication.'
    : 'The filter failed the consistency test. Compare the scores across all starts before choosing training data.';
  intro.append(note(verdict));
  panel.append(intro,replay,details);
  let frame;
  function show(id) {
    cancelAnimationFrame(frame);
    buttons.forEach((b,i) => b.setAttribute('aria-pressed',String(tasks[i][0]===id)));
    const {traces,scene,hz,reset,seed} = replays.tasks[id];
    const end = Math.max(traces.all.steps,traces.short.steps);
    const axis = scene.axis==='x' ? 0 : 1;
    const points = Object.values(traces).flatMap(t=>t.xyz_mm);
    const horizontal = points.flatMap(p=>[p[axis],p[axis+3]]).concat(scene.bin_y_mm || []);
    const vertical = points.flatMap(p=>[p[2],p[5]]).concat(scene.bin_floor_mm || scene.threshold_mm);
    const left = Math.min(...horizontal), right = Math.max(...horizontal);
    const bottom = Math.min(...vertical), top = Math.max(...vertical);
    const scale = Math.min(344/(right-left),138/(top-bottom));
    const x = v => 200+(v-(left+right)/2)*scale;
    const z = v => 92-(v-(bottom+top)/2)*scale;
    const pair = el('div','trace-pair');
    const draw = ['all','short'].map(key => {
      const trace=traces[key], title=key==='all'?'All 270':'Short 135';
      const chart=svg('svg',{viewBox:'0 0 400 184','aria-hidden':'true'});
      if (scene.bin_y_mm) {
        const [lo,hi]=scene.bin_y_mm;
        const floor=z(scene.bin_floor_mm);
        chart.append(svg('path',{d:'M'+x(lo)+' '+(floor-18)+'v18H'+x(hi)+'v-18',
          stroke:'#798da8','stroke-width':3,fill:'none'}));
      } else {
        chart.append(svg('line',{x1:12,x2:388,y1:z(scene.threshold_mm),y2:z(scene.threshold_mm),
          stroke:'#798da8','stroke-dasharray':'5 4','stroke-width':2}));
      }
      const trails = ['#7b90ac','#1a54bb'].map(stroke=>svg('polyline',{fill:'none',stroke,'stroke-width':2}));
      const hand=svg('circle',{r:7,fill:'white',stroke:'#16243a','stroke-width':3});
      const object=svg('rect',{width:14,height:14,rx:2,fill:'#1a54bb'});
      chart.append(...trails,hand,object);
      const status=note('');
      pair.append(el('div','trace',el('div','row',el('h3','',title),status),chart));
      return step => {
        const at = Math.min(step,trace.steps), current = trace.xyz_mm[at];
        trails.forEach((trail,i)=>trail.setAttribute('points',trace.xyz_mm.slice(0,at+1)
          .map(p=>x(p[axis+3*i])+','+z(p[2+3*i])).join(' ')));
        hand.setAttribute('cx',x(current[axis])); hand.setAttribute('cy',z(current[2]));
        object.setAttribute('x',x(current[axis+3])-7); object.setAttribute('y',z(current[5])-7);
        status.textContent = (at===trace.steps ? (trace.success?'Success':'Timeout') : 'Step '+at)
          +' · '+(at/hz).toFixed(2)+' s';
      };
    });
    const scrub=el('input'), play=el('button','primary','Play'), time=el('output');
    Object.assign(scrub,{type:'range',min:0,max:end,step:1,value:0});
    scrub.setAttribute('aria-label','Simulation step');
    function paint(step) {
      scrub.value=step;
      draw.forEach(f=>f(step));
      time.textContent=(step/hz).toFixed(2)+' / '+(end/hz).toFixed(2)+' s';
    }
    function stop() {
      cancelAnimationFrame(frame); frame=undefined;
      play.textContent=Number(scrub.value)===end?'Replay':'Play';
    }
    scrub.oninput=()=>{paint(Number(scrub.value));stop();};
    play.onclick=()=>{
      if (frame !== undefined) {stop();return;}
      const start=performance.now(), offset=Number(scrub.value)%end;
      play.textContent='Pause';
      function tick(now) {
        const step=Math.min(end,offset+Math.max(0,Math.floor((now-start)*hz/1000)));
        if(step!==Number(scrub.value)) paint(step);
        if(step===end) stop(); else frame=requestAnimationFrame(tick);
      }
      frame=requestAnimationFrame(tick);
    };
    const scores=report.tasks[id].summary.short_vs;
    const compare = (label,s) => label+' · '+s.gains+(s.gains===1?' gain, ':' gains, ')+
      s.losses+(s.losses===1?' loss, ':' losses, ')+s.ties+' ties';
    views.replaceChildren(note('Start '+reset+' · Training seed '+seed+
      ' · Side view · Circle for the gripper, blue square for the object. '+
      (axis ? 'The bracket marks the bin in this view.' : 'The dashed line marks the lift threshold.')),
      pair,el('div','trace-player',play,scrub,time),
      el('div','row',note(compare('Short vs All',scores.all)),note(compare('Short vs Random',scores.random))),
      note(axis ? 'Success requires the can inside the bin and the gripper clear.'
        : 'Success requires the cube center more than 4 cm above the table.'));
    paint(end); stop();
  }
  show('can');
  return ()=>cancelAnimationFrame(frame);
}
