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

## Policy data selection

The [robomimic multi-human datasets](https://huggingface.co/datasets/robomimic/robomimic_datasets)
provide the Lift and Can demonstrations. The dataset card lists the MIT
license. See the [source description](https://robomimic.github.io/docs/datasets/robomimic_v0.1.html)
and Mandlekar et al., *What Matters in Learning from Offline Human
Demonstrations for Robot Manipulation*, CoRL 2021. The study uses the
robomimic, robosuite and MuJoCo packages under their respective terms.
The public files contain measured results and positions from fresh policy
runs. They exclude demonstrations, weights and simulator assets.

## Recorded robot results

The following source cards identify their terms at the revisions used.
This repository provides measurements, identifiers and reproduction code.
The public viewer includes the original camera files for annotated ArmnetBench
recordings. The source repository links to these recordings.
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
  supplies the optional dataset reader. Install it separately.

### ArmnetBench recordings

The hosted viewer serves three unmodified camera files per annotated ACT
attempt from [ArmnetBench v0.1](https://huggingface.co/datasets/armnet/armnetbench_v01_robometer/tree/v1.0),
collected on the [Armnet arm farm](https://armnet.dev). Their names, hashes
and sizes appear in the [recording manifest](manifests/field-media.json).
The [dataset license](LICENSE-ArmnetBench) applies to these files. The
[recorded tasks and outcomes](reports/field-outcomes.json) are an extract
from the bimanual split. The README image shows the original overhead view
inside the inspector. The separately generated descriptions come from NVIDIA FLORA and can contain
mistakes. Use the tool for research and evaluation.

### YAM video excerpt

The README walkthrough includes sampled frames from episode 36 of Kevin
Patel's *YAM bimanual — tool-rack placement* (2026), listed above. The
walkthrough adds a timeline, control labels and review steps. The control
change comes from the recorded intervention labels. The dataset card
specifies the MIT license.

MIT License

Copyright (c) 2026 Kevin Patel

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
