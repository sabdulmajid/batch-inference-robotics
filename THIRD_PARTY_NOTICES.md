# Third-party software

The engine calls NVIDIA FLORA at source revision
`129a2ada74c526ee4692f3d1b111bea6ca19d5b7`. The upstream source, models,
prompts, and verification files remain in a separate, ignored checkout.
The loader adapter follows the released loading procedure. It remains subject
to the NVIDIA research and evaluation use restriction. See [LICENSE-NVIDIA](LICENSE-NVIDIA).
Do not use this project to imply a permissive license for FLORA or its weights.

Upstream dependency notices remain in the downloaded source at
`captioner/batch_utils/THIRD_PARTY_NOTICES.md`. Each dependency keeps its license.
The source checkout and model manifests must pass their integrity checks.

## Recorded robot results

The following source cards identify their terms at the revisions used.
This repository provides measurements, identifiers and reproduction code.
It links to original media and omits recordings from the public site.
Consult each source before obtaining or sharing any files.

- ArmnetBench v1.0, Apache-2.0 on the
  [single-arm](https://huggingface.co/datasets/armnet/armnetbench_v01_lerobot_so101/blob/v1.0/README.md),
  [bimanual](https://huggingface.co/datasets/armnet/armnetbench_v01_lerobot_bimanual_so101/blob/v1.0/README.md)
  and [RoboMeter](https://huggingface.co/datasets/armnet/armnetbench_v01_robometer/blob/v1.0/README.md)
  dataset cards.
- [YAM bimanual tool rack](https://huggingface.co/datasets/knpt/yam_bimanual_tool_rack/blob/f54bf2cc1c22d035007b0531b0708d295f659689/README.md)
  by knpt, marked MIT. Intervention labels and original camera clocks come from the released data.
- [RoboArena](https://huggingface.co/datasets/RoboArena/DataDump_07-17-2026/blob/7931db81f3f6a48a3245427f7213a4c461f92ccc/README.md),
  marked MIT. We summarize operator ratings and omit evaluator details.
- [LeRobot 0.7.1](https://github.com/huggingface/lerobot/tree/v0.7.1)
  supplies the optional CPU dataset reader. Install it separately.
