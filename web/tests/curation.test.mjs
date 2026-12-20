import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readJSON, validateInspection, readSelection, exportSelection} from '../curation.js';

function fixture(verified = true) {
  return {
    schema:'bir.inspection.v1', dataset_id:'c'.repeat(64), rows_id:verified ? 'a'.repeat(64) : null,
    frame_count:6, verified_rows:verified ? 6 : 0, stats_count_mismatches:1, episode_count:2,
    fps:10, task_count:1, action_dim:2, camera_keys:['front'], split_verified:false,
    episodes:[0,1].map(i => ({
      episode_index:i, length:3, duration_s:0.3, tasks:['Synthetic fixture'], policy_type:null,
      action_stats_count:3+i, state_stats_count:3, stats_count_mismatch:!!i,
      action_range:verified ? [1,0] : null, constant_action_channels:verified ? [1] : null,
      static_steps:verified ? 1 : null, longest_hold:verified ? {start_frame:0,stop_frame:2} : null
    }))
  };
}

const decisions = [
  {episode_index:1, decision:'review', reason:'Check <tag> & command counts'},
  {episode_index:0, decision:'keep', reason:'Reviewed'}
];

test('verified decisions round-trip in episode order without rewriting reasons', () => {
  const report = validateInspection(fixture());
  const selection = exportSelection(report, new Map(decisions.map(x => [x.episode_index,x])));
  assert.equal(selection.rows_id, report.rows_id);
  const entries = readSelection(report, readJSON(JSON.stringify(selection, null, 2)));
  assert.deepEqual([...entries.values()], [...decisions].reverse());
  assert.deepEqual(exportSelection(report, entries), selection);
});

test('metadata-only decisions omit the row identity and never mix with verified decisions', () => {
  const report = validateInspection(fixture(false));
  const selection = exportSelection(report, new Map([[1, decisions[0]]]));
  assert.ok(!Object.hasOwn(selection, 'rows_id'));
  assert.equal(readSelection(report, selection).size, 1);
  assert.throws(() => readSelection(fixture(), selection));
  assert.throws(() => readSelection(fixture(), {...selection, rows_id:'b'.repeat(64)}));
  assert.throws(() => readSelection(report, {...selection, dataset_id:'e'.repeat(64)}));
});

test('reject empty, ambiguous and malformed selections', () => {
  const report = fixture(), row = decisions[0];
  const selection = exportSelection(report, new Map([[1,row]]));
  for (const episodes of [[], [row,row], ...[
    {episode_index:-1}, {episode_index:2}, {episode_index:true}, {decision:'skip'}, {reason:' \n'},
    {reason:[]}, {other:'unexpected'}
  ].map(change => [{...row,...change}])]) {
    assert.throws(() => readSelection(report, {...selection, episodes}));
  }
  assert.throws(() => readJSON('{"episodes":[{"a":1,"\\u0061":2}]}'), /Duplicate/);
  assert.equal(readJSON('{"a":[{"a":"}{"},{"a":1}]}').a[0].a, '}{');
});

test('reject inconsistent counts, identities, indices, holds and motion features', () => {
  for (const change of [{frame_count:3}, {task_count:2}, {verified_rows:0}, {rows_id:'invalid'},
    {schema:'bir.curated.v1'}, {stats_count_mismatches:0}, {dataset_id:'x'.repeat(64)}]) {
    assert.throws(() => validateInspection({...fixture(), ...change}));
  }
  for (const change of [{episode_index:1}, {tasks:[]}, {duration_s:0}, {action_stats_count:5},
    {constant_action_channels:[0]}, {static_steps:3}, {longest_hold:{start_frame:2,stop_frame:4}},
    {action_range:[Infinity,0]}]) {
    const report = fixture();
    Object.assign(report.episodes[0], change);
    assert.throws(() => validateInspection(report));
  }
});
