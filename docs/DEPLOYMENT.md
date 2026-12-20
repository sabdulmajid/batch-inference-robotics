# Static robot results

[Rollout Inspector](https://flora-rollout-review.aymanftw.chatgpt.site)
is the anonymous public site. Its [GPU captions](https://flora-rollout-review.aymanftw.chatgpt.site/#gpu)
are precomputed. No credentials, model server, cluster route or upload
endpoint are part of the build.

Run the [local build](../web/README.md) to stage the static files. The
[builder](../scripts/field_site.py) uses an explicit list of reports and
manifests. It reconstructs the original UTF-8 JSONL export from
[the exported rows](../reports/field-labels.json) and verifies its digest.
To include playback, use `--media .local/field-media/media` with the
[pinned downloads](FIELD_MEDIA.md#reproduce-from-the-repository-root).
Only the three matching cameras per annotated attempt are included.
The builder checks sizes and SHA-256 hashes. License texts and a notice
are part of the build. The default build asks for matching local media.
User files stay in the browser.

We tested the public version 4 in a clean Chrome session. It opened
without authentication. The GPU panel loaded all nine camera files across
three recordings and sought to all five caption intervals. Camera changes
preserved playback time. The downloaded labels matched the engine export
byte for byte. The other two downloads matched the caption summary and
the source tasks and outcomes. In a simulated missing-media case, the
viewer rejected a wrong local file and accepted the correct one with
no additional requests. We checked desktop and 390-pixel-wide layouts.

The earlier public check covered the four CPU panels. It played the
hash-verified original YAM video at the selected interval, downloaded
and reopened a selection, and opened an existing review bundle.
No network requests occurred during local playback or dataset decisions.

The source of record is GitHub. The public Sites mirror uses only the staged
directory as its static output. Preserve public access on updates. Keep
credentials and operational records outside the repository. Run the web
tests, compare the built files and verify the anonymous workflow.

[GitHub Pages](../.github/workflows/pages.yml) stages the default build without bundled MP4 files. The
account's inherited domain previously failed to resolve. Use the verified
public address above. No account-wide DNS changes are required.
