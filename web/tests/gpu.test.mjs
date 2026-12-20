import {test} from 'node:test';
import assert from 'node:assert/strict';
import {webcrypto} from 'node:crypto';
import {sha256} from '../bundle.js';
import {captionAt, verifyCamera, repeatedCaption} from '../gpu.js';

if (!globalThis.crypto) Object.defineProperty(globalThis, 'crypto', {value:webcrypto});

test('robot caption selection respects gaps, boundaries, and playback rounding', () => {
  const rows = [{start_s:.25,end_s:1}, {start_s:1,end_s:1.5}, {start_s:2,end_s:3}];
  for (const [time, index] of [[0,-1],[.25,0],[.999,0],[.999999,1],[1,1],[1.5,-1],[2,2],[3,-1],[NaN,-1]])
    assert.equal(captionAt(rows, time), index);
});

test('the selected file must match both the camera byte count and SHA-256', async () => {
  const record = {bytes:4, sha256:await sha256('left')};
  await verifyCamera(new Blob(['left']),record);
  await assert.rejects(verifyCamera(new Blob(['view']),record), /does not match/);
  await assert.rejects(verifyCamera({size:5, arrayBuffer:()=>assert.fail('read wrong size')},record), /does not match/);
});

test('only exact adjacent caption repeats get a review flag', () => {
  const segments = ['Pick', 'Pick', 'pick', 'Place', 'Pick'].map(caption => ({caption}));
  assert.deepEqual(segments.map((_,i) => repeatedCaption(segments,i)), [false,true,false,false,false]);
});
