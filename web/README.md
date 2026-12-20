# Rollout Inspector

The public site compares recorded physical attempts. The separate
[policy test](https://flora-rollout-review.aymanftw.chatgpt.site/#policy)
shows results for 96 simulator trials and two matched replay pairs. It also opens local
LeRobot inspections and video review bundles. The static build includes
the measured reports, FLORA captions and source references. It excludes
old examples, test fixtures, private data and inference code.

From the repository root or a fresh directory from `bir resources`, run

```sh
python scripts/field_site.py .local/public
python -m http.server 8080 --bind 127.0.0.1 --directory .local/public
```

Choose a new destination for each build. Visit <http://127.0.0.1:8080/>.
For a hosted site, use HTTPS. The browser needs a secure context for SHA-256.

- **GPU captions** lets you seek to a predicted action and switch cameras.
  For local playback, download the selected source file in the viewer and
  open it in the same tab. You can also [prepare the recordings](../docs/FIELD_MEDIA.md#reproduce-from-the-repository-root)
  and build with `--media .local/field-media/media`. This bundles only
  the original, hash-verified MP4s for the published annotations. See the
  [recording terms](../THIRD_PARTY_NOTICES.md#armnetbench-recordings).
- **Field results** shows the frozen samples and provides JSON downloads.
  Source media links go to Hugging Face. Choose the matching local MP4
  on the YAM timeline to seek to the scored interval.
- **Review dataset** opens a local inspection of up to 32 MiB. Record
  decisions and download them before closing the tab. To resume, open
  the same inspection and load its selection. `bir curate` verifies the
  selection against local files. Use row verification for loader checks.
- **Review video** opens a rollout bundle and matching local media.
  Browser storage can retain a draft for that payload. Export the bundle
  for portable edits. Clear local site data to remove drafts.

The public app has no upload endpoint. Local inputs stay in the browser.
The archived examples remain in the repository for compatibility tests.
Run `node --test web/tests/*.test.mjs` from the checkout.
