# Where does a Token's Credit Belong in Image Editing?

**KAFE: Kernel-Aware Factored Credit for Editing**

Abhishek Jha, Srirupa Datta · New York University

<p align="center"><img src="assets/teaser.png" width="90%"></p>
<p align="center"><em>A local edit can change content outside the requested region. KAFE trains the editor to leave it alone.</em></p>

When an image editor is trained with reinforcement learning, the reward is one score for the whole image, but the editor acts
through many latent tokens. Which tokens deserve the credit? We perturb single groups of tokens at every denoising step and
measure where the decoded image changes:

- **At the transformer steps**, a token's effect spreads over the whole image. Its position says little about its influence.
- **At the last step before decoding**, the effect stays close to the token. There, and only there, credit by location is valid.

<p align="center"><img src="assets/locality.png" width="85%"></p>

KAFE measures this local effect once as a fixed **decoder kernel**. At the decoder step, each token gets preservation credit only
from the background cells inside its kernel, and edit credit only if its kernel overlaps the edit. All earlier steps keep the
usual global credit.

<p align="center"><img src="assets/method.png" width="90%"></p>

The method is one short file, [`kafe/credit.py`](kafe/credit.py).

## Contents

- [Installation](#installation)
- [Quick check without a GPU](#quick-check-without-a-gpu)
- [Reproducing the paper](#reproducing-the-paper): [data](#step-1-data), [mechanism](#step-2-where-tokens-act),
  [training](#step-3-training), [evaluation](#step-4-evaluation), [tables and figures](#step-5-tables-and-figures)
- [Results](#results)
- [Code map](#code-map)

## Installation

You need Linux, Python 3.10 and an NVIDIA GPU with 48 GB (we used the L40S). The paper's runs used the versions pinned here:
PyTorch 2.6 with CUDA 12.4, diffusers 0.37.1 and transformers 4.57.6.

```bash
git clone https://github.com/abj247/kernel-aware-factored-credit.git
cd kernel-aware-factored-credit
```

**With uv (recommended, this is how we ran the paper).** `uv.lock` pins every package.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # if you do not have uv
uv sync
source .venv/bin/activate
```

**With conda.** The same versions, from `requirements.txt`.

```bash
conda env create -f environment.yml
conda activate kafe
```

**Storage and models.** Datasets, checkpoints and outputs go to `store/`. Link it to a large disk before you start. Models are
downloaded on first use to `HF_HOME`.

```bash
ln -s /path/to/large/disk store
export HF_HOME=/path/to/large/disk/huggingface
hf auth login        # only for FLUX.1-Kontext, which needs its license accepted on the Hub
```

## Quick check without a GPU

The per-edit scores behind the paper's tables are in [`results/`](results). This prints Tables 1, 2, 3 and S3 from them:

```bash
python -m pytest -q                  # unit tests of the credit rules, the sampler and the trainer state
python scripts/eval/tables.py        # the paper's tables
```

## Reproducing the paper

Each step is one script. Run them from the repository root, in order.

| Step | Script | Reproduces | Cost on one L40S |
|---|---|---|---|
| 1 | `experiments/1_data.sh` | datasets | CPU, about an hour |
| 2 | `experiments/2_mechanism.sh` | Fig. 2, Secs. 5.2 and 5.3, Tables S1 and S2, Fig. S1 | about a day, most of it for the 20-step and the larger editors |
| 3 | `experiments/3_train.sh` | the trained editors | about 19 hours per run, 19 runs in total |
| 4 | `experiments/4_evaluate.sh` | scores for Tables 1, 2, 3 and S3 | under an hour per run |
| 5 | `experiments/5_tables_figures.sh` | the tables, plots and image grids | CPU, minutes |

**On a Slurm cluster**, set your partition in `slurm/job.sbatch` and prefix any step with `LAUNCH=slurm`. Every command then
becomes its own job instead of running one after the other:

```bash
LAUNCH=slurm bash experiments/3_train.sh main
```

**To see the main result only**, train KAFE and its control with seed 1 and compare them:

```bash
bash experiments/1_data.sh
python scripts/train.py --arm kafe --seed 1
python scripts/train.py --arm control --seed 1
python scripts/eval/magicbrush.py base kafe_s1_u280 control_s1_u280
python scripts/eval/tables.py --results store/outputs/eval
```

### Step 1: data

```bash
bash experiments/1_data.sh
```

Downloads [MagicBrush](https://huggingface.co/datasets/osunlp/MagicBrush) and exports it at 512 px with its edit masks: the 1,500
training edits of the paper ([list](data/splits/magicbrush_train1500.txt)) and 517 dev edits for evaluation. Also downloads
[PIE-Bench++](https://huggingface.co/datasets/UB-CVML-Group/PIE_Bench_pp). It has captions instead of instructions, so we wrote one
instruction per edit with Qwen2.5-VL-7B and use the same [instructions](data/splits/piebench_instructions.jsonl) for every model.

### Step 2: where tokens act

```bash
bash experiments/2_mechanism.sh
```

| Question | Script | Editors |
|---|---|---|
| Where does a token's action land at each step? | `scripts/probes/locality.py` | `klein`, `klein_base`, `kontext`, `qwen` |
| What is the decoder kernel? | `scripts/probes/kernel.py` | `klein`, `kontext` |
| Does kernel credit match the exact background gradient? | `scripts/probes/gradient.py` | `klein`, `kontext` |

All three take `--editor` and `--n` (number of edits), so `python scripts/probes/locality.py --editor klein --n 1` is a quick first
look. You can skip this step and go straight to training: the kernels of the paper are in [`data/kernels`](data/kernels).

FLUX.1-Kontext and Qwen-Image-Edit need about 100 and 120 GB of host memory. On Slurm, add `SBATCH_ARGS="--mem=120G"`.

### Step 3: training

```bash
bash experiments/3_train.sh main         # KAFE, control and 3x3@dec, seeds 1, 2 and 6   (9 runs)
bash experiments/3_train.sh baselines    # the other rows of Tables 1 and 2               (4 runs)
bash experiments/3_train.sh ablations    # the remaining rows of Table 3                   (4 runs)
bash experiments/3_train.sh size         # Table S3, gain at matched update size           (2 runs)
```

Every run is one call of `scripts/train.py --arm <arm> --seed <seed>`. The arms share all settings and differ only in who gets
the credit:

| `--arm` | Name in the paper | Spatial credit |
|---|---|---|
| `kafe` | **KAFE** | decoder step, the 55 cells of the measured kernel |
| `control` | Per-token control | none: every token gets the full reward |
| `dec_3x3` | 3×3@dec | decoder step, the 3×3 cells around the token |
| `wrong_kernel` | Wrong kernel | decoder step, KAFE's kernel shifted by half the image |
| `box_dec` | Box@dec | decoder step, inside or outside the edit box |
| `box_all` | Box@all | every step, inside or outside the edit box |
| `flow_grpo` | Flow-GRPO | none, and one policy ratio per image |
| `kernel50` | Kernel-50% | KAFE with a 5-cell support |
| `own_cell` | Own cell@dec | decoder step, only the token's own cell |
| `kafe_all_steps` | KAFE at all steps | kernel credit at all four steps |
| `kafe_w1` | KAFE, ω<sub>T</sub> = 1 | KAFE without the smaller decoder-step loss weight |
| `control_rescaled` | Rescaled control | control, with decoder-step advantages scaled to KAFE's size |
| `control_lowweight` | Low-weight control | control, with decoder-step loss weight 0.01 |

Good to know:

- **Settings** are in [`kafe/config.py`](kafe/config.py), one line each. Change any of them with `--set`, for example
  `--set lr=3e-5 lam=0.2`.
- **Outputs** go to `store/outputs/runs/<arm>_s<seed>/`: a LoRA checkpoint every 40 updates and the held-out reward every 20
  updates (`heldout.jsonl`).
- **Interrupted runs** continue when you run the same command again. If your cluster only allows short jobs, add
  `--time_budget 13500` (seconds): the run saves its state and exits before the limit, and the next job picks it up.
- **Weights & Biases** logging is off by default. Turn it on with `export WANDB_MODE=online`.

### Step 4: evaluation

```bash
bash experiments/4_evaluate.sh main      # same groups as training: main, baselines, ablations, size
```

This calls `scripts/eval/magicbrush.py` and `scripts/eval/piebench.py` with run names of the form `<arm>_s<seed>_u<update>`, such as
`kafe_s1_u280`, or `base` for the editor without training. Both edit every image with four deterministic steps and write one
row of scores per edit to `store/outputs/eval/`.

### Step 5: tables and figures

```bash
bash experiments/5_tables_figures.sh
```

Prints the tables from your own scores, with the runs behind each row, and draws the plots and image grids in
`store/outputs/figures/`. They show the same data as the paper's figures in a plainer layout, since Figs. 1 to 3 were arranged by hand.

## Results

Background preservation, PSNR outside the edit mask in dB (higher is better):

| | Runs | MagicBrush (517 edits) | PIE-Bench++ (171 edits) |
|---|---|---|---|
| Base (no training) | | 23.29 | 22.37 |
| Flow-GRPO | seed 1, update 40 | 24.02 | 23.16 |
| Box@all | seed 1, update 40 | 23.93 | 22.95 |
| Box@dec | seed 1, update 280 | 24.14 | 23.01 |
| Wrong kernel | seed 1, update 280 | 25.09 | 23.08 |
| Per-token control | seeds 1, 2, 6, update 280 | 24.60 | 23.72 |
| 3×3@dec | seeds 1, 2, 6, update 280 | 25.79 | 24.57 |
| **KAFE** | seeds 1, 2, 6, update 280 | **26.32** | **25.64** |

PIE-Bench++ uses the seed-1 checkpoint for every arm. `python scripts/eval/tables.py` prints all metrics and intervals.

<p align="center"><img src="assets/qualitative.jpg" width="90%"></p>

What to expect when you rerun the training:

- **Checkpoints.** We evaluate update 280. Flow-GRPO and Box@all are evaluated at update 40, where their held-out reward peaks;
  both degrade later.
- **Seeds.** The gain over the control depends on the training seed. With seeds 1 to 6 it was +3.05, +0.56, −1.88, +0.53, −0.55 and
  +1.54 dB on MagicBrush. The tables average seeds 1, 2 and 6, and the ablations compare runs of seed 1 with the seed-1 control,
  where KAFE gains 3.05 dB.
- **Numerics.** Expect small differences between GPU models, because training runs in bf16. Bootstrap intervals can differ from
  the paper in the last digit.

## Code map

```
kafe/
  credit.py         decoder-step credit: KAFE and the other per-token rules
  box_credit.py     Box@all
  config.py         all settings and arms
  sampler.py        stochastic sampling of FLUX.2-klein with per-token log-probabilities
  reward.py         the reward: EditScore minus background change
  editscore.py      batched EditScore-7B
  editors.py        FLUX.2-klein, FLUX.1-Kontext and Qwen-Image-Edit behind one interface, for the probes
  evaluation.py     generation, background metrics and bootstrap
scripts/            data, probes, train.py, eval, figures
experiments/        the five steps above
data/               edit lists, PIE-Bench++ instructions, measured kernels
results/            per-edit scores and held-out rewards of the paper's runs
```

## Acknowledgements

The sampler and trainer build on [Flow-GRPO](https://github.com/yifan123/flow_grpo), and the edit reward is
[EditScore](https://github.com/VectorSpaceLab/EditScore). [THIRD_PARTY.md](THIRD_PARTY.md) lists what we use and the licenses.
