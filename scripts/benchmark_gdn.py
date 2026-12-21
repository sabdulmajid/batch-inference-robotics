"""Compare the pinned Gated DeltaNet fallback with bounded execution on CPU.

Run with PYTHONPATH=src python scripts/benchmark_gdn.py [--full].
Each variant runs once in a fresh process on identical synthetic inputs.
The full shape corresponds to the first transfer_cube/act/000003 caption.
This measures one operator, without checkpoint weights, video, or GPU inference.
"""
import argparse
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
from time import perf_counter


SEED = 1729
VARIANTS = ("stock", "bounded")


def peak_bytes():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == "darwin" else rss * 1024


def measure(variant, full):
    import torch
    import transformers
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule
    from bir.bounded_gdn import bounded_rule

    if transformers.__version__ != "5.8.1":
        raise RuntimeError("This comparison requires transformers==5.8.1")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    shape = (1, 11426, 48, 128) if full else (1, 2113, 2, 128)

    def digest(tensor):
        # View bytes directly. NumPy does not need to support bfloat16.
        return sha256(tensor.contiguous().view(torch.uint8).numpy()).hexdigest()

    with torch.inference_mode():
        q, k, v = [torch.randn(shape, dtype=torch.bfloat16, generator=generator) for _ in range(3)]
        g = -torch.rand(shape[:-1], dtype=torch.float32, generator=generator)
        beta = torch.rand(shape[:-1], dtype=torch.bfloat16, generator=generator)
        inputs = (q, k, v, g, beta)
        hashes = [digest(t) for t in inputs]
        kwargs = dict(initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True)
        fallback = torch_chunk_gated_delta_rule
        before = peak_bytes()
        start = perf_counter()
        if variant == "stock":
            output, state = fallback(*inputs, **kwargs)
        else:
            output, state = bounded_rule(fallback, *inputs, **kwargs)
        elapsed = perf_counter() - start
        peak = peak_bytes()
        if output.shape != shape or state.shape != (1, shape[2], 128, 128):
            raise ValueError("Unexpected output or state shape")
        if output.dtype != torch.bfloat16 or state.dtype != torch.float32:
            raise ValueError("Unexpected output or state dtype")
        if not torch.isfinite(output).all() or not torch.isfinite(state).all():
            raise ValueError("Non-finite output or state")

    return dict(
        metadata=dict(shape=shape, seed=SEED, device="cpu", threads=torch.get_num_threads(),
                      python=platform.python_version(), os=platform.system(), arch=platform.machine(),
                      torch=torch.__version__, transformers=transformers.__version__,
                      fallback_sha256=sha256(inspect.getsource(fallback).encode()).hexdigest(),
                      adapter_sha256=sha256(Path(inspect.getfile(bounded_rule)).read_bytes()).hexdigest(),
                      input_dtypes=[str(t.dtype) for t in inputs], input_sha256=hashes,
                      output_dtype=str(output.dtype), state_dtype=str(state.dtype)),
        peak_rss_before_call_bytes=before, peak_rss_through_call_bytes=peak,
        call_seconds=elapsed, output_sha256=digest(output), state_sha256=digest(state),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true",
                        help="Use 11,426 tokens and 48 heads. Requires several GiB of free RAM.")
    parser.add_argument("--worker", choices=VARIANTS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if sys.platform not in ("darwin", "linux"):
        parser.error("RSS measurement requires Linux or macOS")
    if args.worker:
        print(json.dumps(measure(args.worker, args.full)))
        return 0
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1")
    cases = {}
    for variant in VARIANTS:
        cmd = [sys.executable, __file__, "--worker", variant]
        if args.full:
            cmd.append("--full")
        cases[variant] = json.loads(subprocess.check_output(cmd, env=env))
    metadata = cases["stock"].pop("metadata")
    if cases["bounded"].pop("metadata") != metadata:
        raise ValueError("The two processes used different inputs or runtimes")
    same_output = cases["stock"]["output_sha256"] == cases["bounded"]["output_sha256"]
    same_state = cases["stock"]["state_sha256"] == cases["bounded"]["state_sha256"]
    print(json.dumps(dict(schema="bir.gdn.cpu.v1", profile="full" if args.full else "smoke",
                          scope="Synthetic tensors, one cold operator call per CPU process. "
                                "Peak RSS includes imports and inputs. No GPU or full-model measurement.",
                          metadata=metadata, cases=cases, output_equal=same_output,
                          state_equal=same_state), indent=2))
    return 0 if same_output and same_state else 1


if __name__ == "__main__":
    sys.exit(main())
