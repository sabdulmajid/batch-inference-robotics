"""Check the published 12-recording experiment on CPU and recover its four-GPU JSONL."""
import argparse
from hashlib import sha256
from pathlib import Path

from bir.manifest import canonical_json
from bir.workflow import digest

if __package__:
    from . import field_cost_compare as cost
    from .field_memory_check import report
else:
    import field_cost_compare as cost
    from field_memory_check import report


# Bind hardware telemetry and scheduling evidence that cannot be reconstructed
# from predictions. Hash the JSON content to ignore formatting differences.
STREAM_DIGEST = "483e8597ade5a2af42d0d72961ba3a1900dcf22f7ff2cc1fe93c61fefe71b17e"
BOUNDED_DIGEST = "8777dd48ea7be080bf0332bc46ba10864dc7ae55a33c3fc61b0291ff0e65c748"


def verify(stream, bounded, labels):
    """Check this fixed release. An incomplete deployment never enters cost.compare."""
    require = cost.require
    sources = cost.cameras()
    durations = {r["id"]: r["duration_s"] for r in cost.reference("media", cost.MEDIA_PIN)["episodes"]}
    baseline = cost.reference("hardware", cost.HARDWARE_PIN)["paired"]["candidate"]
    controls = {r["id"]: r for r in baseline["episodes"]}
    metrics = cost.check_run(stream, sources, durations, baseline)
    full = stream["fresh"]["candidate"]
    failed = bounded["allocation"]
    require(full["condition"] == cost.STREAM and bounded["condition"] == cost.BOUNDED
            and bounded["schema"] == "bir.field.cost-incomplete.v1" and bounded["resume"] is None
            and failed["state"] == "FAILED" and failed["exit_code"] == "1:0"
            and failed["gpu_count"] == 3 and failed["restart_index"] == 0
            and failed["elapsed_seconds"] >= bounded["subprocess_seconds"] > 0,
            "Expected a complete four-GPU run and an incomplete three-GPU run")
    require(stream["code_commit"] == bounded["code_commit"]
            and all(stream["fresh"][k] == bounded[k] for k in ("manifest_sha256", "model_revisions", "flora_revision"))
            and all(full[k] == bounded[k] for k in ("workload_sha256", "shared_contract_sha256", "runtime_sha256", "allocator"))
            and [r["id"] for r in bounded["episodes"]] == list(sources), "Different workload or settings")

    raw = "".join(canonical_json(r) + "\n" for r in labels).encode()
    require(len(labels) == full["captions"] and sha256(raw).hexdigest() == full["export_sha256"],
            "Label export differs from the four-GPU receipt")
    reached = shared = complete = 0
    for a, b in zip(full["episodes"], bounded["episodes"], strict=True):
        name = a["id"]
        rows = sorted((r for r in labels if r["episode_id"] == name), key=lambda r: r["interval_index"])
        require([r["interval_index"] for r in rows] == list(range(a["captions"]))
                and all(r["source_sha256"] == sources[name] and r["inference_status"] == "complete"
                        and r["generated_caption"] == r["effective_caption"] and not r["review_revision"]
                        and not r["generation"]["precomputed"] for r in rows)
                and digest([r["generated_caption"] for r in rows]) == a["captions_sha256"]
                and digest([[r["start_s"], r["end_s"]] for r in rows]) == a["intervals_sha256"],
                f"Invalid exported predictions for {name}")
        if name in controls:
            require(all(a[k] == controls[name][k] for k in cost.CONTENT), f"Historical mismatch for {name}")
        require(b["source_sha256"] == sources[name] and b["duration_s"] == durations[name]
                and b["planned_captions"] == a["captions"]
                and digest([[x, y] for x, y, _ in b["intervals"]]) == b["intervals_sha256"] == a["intervals_sha256"],
                f"Different source or intervals for {name}")
        missing = name == "transfer_cube/act/000005"
        for stage in cost.STAGES:
            expected = a["ordered_inputs"][stage]
            if missing and stage == "caption":
                expected = expected[:1]  # The first request failed. The worker skipped the second.
            require(b["ordered_inputs"][stage] == expected, f"Different {stage} inputs for {name}")
            reached += len(expected)
        texts = [text for _, _, text in b["intervals"]]
        if missing:
            require(b["status"] == "failed" and b["captions"] == 0 and texts == [None, None]
                    and b["failure"]["kind"] == "cuda_out_of_memory" and b["failure"]["ordinal"] == 0,
                    "Missing cube transfer failure")
            continue
        cost.check_episode(b, sources[name], durations[name], 3, baseline["episodes"][0]["parameter_bytes_by_device"])
        require(b["status"] == "complete" and digest(texts) == b["captions_sha256"]
                and all(a[k] == b[k] for k in cost.CONTENT), f"Different captions or plans for {name}")
        complete += 1
        shared += len(texts)
    require(metrics["evidence_sha256"] == STREAM_DIGEST and digest(bounded) == BOUNDED_DIGEST,
            "Published allocation or run evidence changed")
    return metrics, complete, reached, shared, raw


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="Write the original 24 prediction rows to a new JSONL file")
    args = parser.parse_args(argv)
    stream = report("cost-stream")
    metrics, complete, reached, shared, raw = verify(stream, report("cost-bounded"), report("cost-labels"))
    if args.export:
        with args.export.open("xb") as out:
            out.write(raw)
    total = metrics["completed"]
    print(f"Four GPUs completed {total} recordings and saved {stream['fresh']['candidate']['captions']} captions.")
    print(f"Three GPUs completed {complete}/{total}. All {reached} shared inputs and {shared} shared captions match.")
    print(f"Four GPUs used {metrics['gpu_seconds_per_source_minute']:.2f} GPU-seconds per source minute.")
    print("The incomplete run prevents a savings estimate.")


if __name__ == "__main__":
    main()
