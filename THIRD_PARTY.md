# Third-party code

| Component | Upstream | License | Where | What we use |
|---|---|---|---|---|
| Flow-GRPO | [yifan123/flow_grpo](https://github.com/yifan123/flow_grpo), commit `879042cf` | MIT, `licenses/LICENSE.flow_grpo` | `kafe/sampler.py`, `scripts/train.py` | The SDE step with log-probabilities and the structure of the GRPO trainer, rewritten for one GPU with per-token log-probabilities and a separate noise level for the decoder step |
| EditScore | [VectorSpaceLab/EditScore](https://github.com/VectorSpaceLab/EditScore), commit `4609c5d2` | Apache-2.0, `third_party/EditScore/LICENSE` | `third_party/EditScore/` | `vie_prompts.py` and `json_parser.py`, unchanged; the batched scorer is `kafe/editscore.py` |

Models and datasets are downloaded from the Hugging Face Hub under their own licenses: FLUX.2-klein, FLUX.1-Kontext-dev,
Qwen-Image-Edit, Qwen2.5-VL, EditScore-7B, MagicBrush and PIE-Bench++.

`data/splits/piebench_instructions.jsonl` is derived from the captions of PIE-Bench++ and shared under the same license, CC BY-SA 4.0.
The images in `assets/` are edits of MagicBrush images (CC BY 4.0).
