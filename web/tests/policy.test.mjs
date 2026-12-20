import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {verifyReplay} from '../policy.js';

function data(name){
  return JSON.parse(readFileSync(new URL('../../reports/policy-'+name+'.json',import.meta.url)));
}

test('first pair on each task matches recorded resets, durations and outcomes',()=>{
  const results=data('results'), replay=data('replay');
  for (const id of ['lift','can']){
    const task=results.tasks[id], pair=replay.tasks[id];
    verifyReplay(task,pair,id);
    for (const change of [
      r=>r.traces.short.steps++, r=>r.traces.all.xyz_mm.pop(), r=>r.traces.short.xyz_mm[0][0]++,
      r=>r.initial='invalid', r=>r.hz=10, r=>r.scene.axis='z',
      r=>r.traces.all.success=!r.traces.all.success, r=>r.traces.all.xyz_mm[1][1]=null
    ]){
      const copy=structuredClone(pair);
      change(copy);
      assert.throws(()=>verifyReplay(task,copy,id));
    }
  }
});
