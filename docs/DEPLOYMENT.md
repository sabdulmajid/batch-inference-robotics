# Static robot results

[Rollout Inspector](https://flora-rollout-review.aymanftw.chatgpt.site)
is the anonymous public site. The hosting service assigned this address
when it deployed version 3. Earlier receipts retain their original address.

Run the [local build](../web/README.md) to stage the same files. The
[builder](../scripts/field_site.py) copies the interface, three reports,
and two media manifests. The site contains no recordings, test fixtures,
cluster access, model service or upload endpoint. The browser reads user
files locally. Source media links open Hugging Face only on request.

A clean Chrome session on the public URL loaded all four result panels,
played the hash-verified original YAM video at the selected interval,
downloaded and reopened a selection, and opened an existing review bundle.
No requests occurred during local playback or dataset decisions. The host
injected an inline script that the site security policy blocked. The checks
passed with the restriction intact.

The source of record is GitHub. The public Sites mirror uses only the staged
directory as its static output. Preserve public access on updates. Keep
credentials and operational records outside the repository. Run the web
tests, compare the built files and verify the anonymous workflow.

[GitHub Pages](../.github/workflows/pages.yml) also stages this build. The
account's inherited domain previously failed to resolve. Use the verified
public address above. No account-wide DNS changes are required.
