<div align="center">

<h1>CO₂Jump: Concurrent Image Understanding and Generation</h1>
<h3>with Self-Correcting Coupled Markov Jump Processes (SC-CMJP)</h3>

<p>
<a href="https://neurips.cc/virtual/2026/poster/154281"><img src="https://img.shields.io/badge/NeurIPS-2026-8c1b13?style=flat" alt="NeurIPS 2026"></a>
<a href="https://arxiv.org/abs/2607.13188"><img src="https://img.shields.io/badge/arXiv-2607.13188-b31b1b?style=flat&logo=arxiv&logoColor=white" alt="arXiv"></a>
<a href="https://coupled-jump.github.io"><img src="https://img.shields.io/badge/Project-Page-1f63b8?style=flat&logo=googlechrome&logoColor=white" alt="Project page"></a>
<a href="https://huggingface.co/lmquan/SC-CMJP-Edit"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-SC--CMJP--Edit-ffc107?style=flat" alt="Model"></a>
<a href="https://huggingface.co/datasets/lmquan/JFull-1.4M"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Data-JFull--1.4M-ffc107?style=flat" alt="Dataset"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-3da639?style=flat" alt="License"></a>
</p>

**Minh-Quan Le**<sup>1,3</sup> · **Armand Comas**<sup>1</sup> · **Alexandros Lattas**<sup>1</sup> · **Stylianos Moschoglou**<sup>1</sup> · **Pedro Vélez**<sup>2</sup> <br>
**Amit Raj**<sup>2</sup> · **Aaron Germuth**<sup>1</sup> · **Thabo Beeler**<sup>1</sup> · **Dimitris Samaras**<sup>3</sup> · **Di Qiu**<sup>1</sup>

<sup>1</sup>Google &nbsp;&nbsp; <sup>2</sup>Google DeepMind &nbsp;&nbsp; <sup>3</sup>Stony Brook University

<img src="assets/teaser.gif" width="100%" alt="CO2Jump teaser: text and image are generated together">

<p><b>Text and image, written together.</b> In one denoising trajectory, CO₂Jump writes the reasoning, a grounded scene graph and the edited image.<br>
<img src="https://img.shields.io/badge/masked-c9cfd8?style=flat-square" alt="masked"> tokens fill in as
<img src="https://img.shields.io/badge/revealed-11a585?style=flat-square" alt="revealed"> or get
<img src="https://img.shields.io/badge/remasked-c2185b?style=flat-square" alt="remasked"> (self-correction). The last frame draws the boxes from the model's own text.</p>

</div>

---

## 📰 News

- **[2026-12]** Code, the **SC-CMJP-Edit** checkpoint and the **JFull-1.4M** training corpora are released.
- **[2026-09]** CO₂Jump is accepted to **NeurIPS 2026**. Come see us at poster **#A1311, Hall C1**.

## ✨ Highlights

- **Concurrent, not sequential.** Masked diffusion models can update text and image tokens in the same step. Existing samplers either decode one modality after the other, or run them in parallel without sharing each other's latest decisions. CO₂Jump couples them inside every step.
- **Coupled confidence.** Image tokens are revealed according to how confident the model is about *related text*, using cross-modal attention on the model's own hidden states. An entropy gate decides how much to trust that signal.
- **Self-correcting.** A *death jump* re-masks committed tokens that cross-modal evidence turns against, so contradictions get repaired, not frozen.
- **Training-free and single-pass.** CO₂Jump is a drop-in sampler. It needs no extra networks, no second pass and no external grounder. Here it runs on [Lumina-DiMOO](https://github.com/Alpha-VLLM/Lumina-DiMOO) (8B).
- **New joint corpora.** JEdit-1M, JMaze-200K and JNono-200K, plus in- and out-of-distribution benchmarks in which both modalities can be checked independently.

## 🧠 How it works

<p align="center"><img src="assets/method.jpg" width="95%" alt="One CO2Jump step"></p>

One step from **z<sub>t</sub>** to **z<sub>s</sub>** uses a **single forward pass**:

1. **Self-confidence.** Sample candidates for every masked text and image token (Gumbel-max) and score each one by its own probability.
2. **Coupled assessment.** Pass text confidence to image positions through cross-modal attention **A**<sup>image→text</sup>. Then mix it with the image's own confidence using an **entropy gate** λ = H̄<sub>img</sub> / (H̄<sub>img</sub> + H̄<sub>txt</sub>).
3. **Death and birth jumps.** Re-mask the lowest-confidence committed tokens (self-correction) and reveal the highest-confidence masked ones, following the noise schedule.

The whole sampler is one self-contained file: [`co2jump/sampler.py`](co2jump/sampler.py).

## 📦 Installation

```bash
git clone https://github.com/coupled-jump/sc-cmjp.git && cd sc-cmjp
conda create -n co2jump python=3.10 -y && conda activate co2jump
pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install -e .                      # optional: makes `import co2jump` work from anywhere
```

> [!NOTE]
> We pin `transformers==4.46.2`, the version used in the paper. `transformers>=5` changes how tied weights are handled and fails to load the LLaDA backbone.

## 🚀 Quick start: edit an image and understand it, all at once

```bash
python scripts/infer.py --image examples/edit/hiker.jpg \
  --prompt "Add a person walking along the dirt path, facing toward the ocean, wearing a backpack and casual hiking clothes." \
  --save_gif
```

The checkpoint ([`lmquan/SC-CMJP-Edit`](https://huggingface.co/lmquan/SC-CMJP-Edit)) downloads automatically. Everything is written to `outputs/infer/`:

| File | Content |
|---|---|
| `hiker.png` | the edited image |
| `hiker.txt` | the reasoning trace and the SOURCE / TARGET scene graphs (with boxes) |
| `hiker_grounding.png` | the model's own boxes drawn on the source and the edited image |
| `hiker_concat.png` | input and output side by side |
| `hiker_trajectory.gif` / `.mp4` | the joint trajectory, as in the GIFs on this page (`--save_gif`; MP4 needs `ffmpeg`) |

<details>
<summary><b>Python API</b></summary>

```python
from co2jump import CO2JumpPipeline

pipe = CO2JumpPipeline.from_pretrained("lmquan/SC-CMJP-Edit")   # bf16, uses all visible GPUs
out = pipe("examples/edit/deer.jpg",
           "Add a deer standing near the edge of the snow-covered forest on the right side of the image, "
           "close to the leaning tree.",
           task="edit")

out.image.save("deer_edit.png")          # generated image
print(out.thinking)                      # reasoning trace
print(out.answer)                        # SOURCE / TARGET scene graphs with boxes
out.grounding_visualization().save("deer_boxes.png")
for box in out.boxes["target"]:
    print(box.name, box.attributes, box.xyxy)   # coordinates normalised to [0, 1000]
```

Sampler settings can be overridden per call, e.g. `pipe(img, prompt, num_steps=64, remasking_ratio_image=0.02)`, or by passing a full `CO2JumpConfig`.
</details>

<details>
<summary><b>Sampler options</b> (defaults = paper settings, see <a href="co2jump/tasks.py"><code>co2jump/tasks.py</code></a>)</summary>

| Flag | Edit | Maze | Nonogram | Meaning |
|---|:-:|:-:|:-:|---|
| `--steps` | 256 | 256 | 256 | denoising steps. Quality keeps improving with more steps (edit at 128 / 256 / 512: ImgEdit 1.91 / 1.92 / 1.93, mAP 0.351 / 0.358 / 0.369; the results table uses 512) |
| `--schedule` | cosine | cosine | cosine | masking schedule (`cosine`, `linear`, `sqrt`, `cosine_square`) |
| `--cfg_image` / `--cfg_image_uncond` | 4 / 2 | 4 / 2 | 4 / 2 | classifier-free guidance on image tokens |
| `--remasking_ratio_text` / `_image` | 0.01 / 0.01 | 0.002 / 0.01 | 0.01 / 0.01 | death-jump rate σ |
| `--correction_start` / `_end` | 0.25 / 0.75 | 0.25 / 0.9 | 0.25 / 0.75 | part of the trajectory where self-correction is active |
| `--no_coupling` | | | | ablation: score image tokens by their own confidence only |
| `--no_self_correction` | | | | ablation: never re-mask |

Thinking / answer lengths are 512 / 512 tokens (nonogram: 512 / 256). Text is decoded greedily, and image tokens are sampled at temperature 1.
</details>

**Maze and nonogram.** We release only the editing checkpoint. Train your own puzzle model (see below) and run it with the same script:

```bash
python scripts/infer.py --task maze --checkpoint outputs/train/maze/iter20000 \
  --image examples/maze/maze_000236.png --prompt_file examples/maze/maze_000236.txt --save_gif
python scripts/infer.py --task nonogram --checkpoint outputs/train/nonogram/iter20000 \
  --image examples/nonogram/nono_000073.png --prompt_file examples/nonogram/nono_000073.txt --save_gif
```

## 🗂️ Model zoo

| Model | Task | Init | Training data | Download |
|---|---|---|---|---|
| **SC-CMJP-Edit** | image editing + grounded understanding + reasoning | Lumina-DiMOO (8B) | JEdit-1M | [🤗 lmquan/SC-CMJP-Edit](https://huggingface.co/lmquan/SC-CMJP-Edit) |
| SC-CMJP-Maze | maze solving (path as text + drawn on the image) | Lumina-DiMOO (8B) | JMaze-200K | train with `scripts/train/train.sh maze` |
| SC-CMJP-Nonogram | nonogram solving (cells as text + filled on the image) | Lumina-DiMOO (8B) | JNono-200K | train with `scripts/train/train.sh nonogram` |

## 📚 Data: JFull-1.4M

<p align="center"><img src="assets/datasets.jpg" width="80%" alt="Dataset examples"></p>

Every sample has the same five fields: `prompt`, `image_path` (source), `edit_path` (target), `answer_text` (structured understanding) and `answer_thinking` (reasoning trace).

| Corpus | Size | Content | Text supervision | On the Hub ([lmquan/JFull-1.4M](https://huggingface.co/datasets/lmquan/JFull-1.4M)) |
|---|---|---|---|---|
| **JEdit-1M** | 1M pairs | ImgEdit (724k) + OmniEdit (368k) edits | SOURCE / TARGET scene graphs + thinking (Qwen3-VL-235B) | `imgedit_omniedit_1M.jsonl` (text) + `imgedit_omniedit_1M_pretokenized_512.zip` (VQ codes) |
| **JMaze-200K** | 200k | DFS-perfect mazes, 6×6 – 20×20 | path as (r,c) sequence + thinking (Gemini 3 Flash) | `Maze-6to20-200k.zip` |
| **JNono-200K** | 200k | nonograms, 5×5 – 25×25 | filled cells per row + thinking (Gemini 3 Flash) | `Nonogram-200k.zip` |
| JMaze-Test500 | 500 | 3×3 – 22×22 (incl. OOD sizes) | ground-truth path | `Maze-3to22-Test500/` |
| JNono-Test500 | 500 | 3×3 – 27×27 (incl. OOD sizes) | ground-truth grid | `Nonogram-Test500/` |

To generate more puzzles: `python scripts/data/make_jmaze.py --num_samples 1000 --output_dir data/my_mazes` (and `make_jnono.py`). Thinking traces need a `GOOGLE_API_KEY`.

## 🏋️ Training

Training fine-tunes Lumina-DiMOO with FSDP (bf16) through `torchrun`. You don't need a cluster scheduler: the same script runs on one machine or on many.

**1. Prepare the data** as VQ codes. JEdit-1M is already tokenized on the Hub. The puzzle corpora are tokenized locally, one shard per GPU, and the job can be resumed.

```bash
bash scripts/data/prepare.sh edit          # download + unzip (no GPU) → data/pretokenized/edit/all_records.json
bash scripts/data/prepare.sh maze          # → data/pretokenized/maze/all_records.json
bash scripts/data/prepare.sh nonogram      # → data/pretokenized/nonogram/all_records.json
```

The `configs/<task>.yaml` files point at these indices. To mix several corpora, list more paths there.

**2. Launch training.**

```bash
# one node, all GPUs
bash scripts/train/train.sh edit
bash scripts/train/train.sh maze
bash scripts/train/train.sh nonogram

# multi-node (paper: 8 nodes × 8 H100). Run this on every node:
NNODES=8 NODE_RANK=<0..7> MASTER_ADDR=<node-0 address> MASTER_PORT=29500 \
  bash scripts/train/train.sh edit
```

| Task | Batch / GPU | Max seq. len | Global batch (64 GPUs) | LR (constant) | Wd | Dropout |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| edit | 8 | 4096 | 512 | 2e-5 | 0.1 | 0.05 |
| maze | 4 | 7168 | 256 | 2e-5 | 0.1 | 0.05 |
| nonogram | 8 | 3072 | 512 | 2e-5 | 0.1 | 0.05 |

- **Objective.** Text and image targets are masked with one **shared timestep**. With probability 0.3, one modality is masked heavily and the other lightly (**asymmetric masking**), which teaches the model to denoise across modalities. 10% of samples drop the condition so that classifier-free guidance works.
- **Checkpoints.** A checkpoint is saved to `outputs/train/<task>/iter<N>/` every 1,000 iterations, in Hugging Face format with the tokenizer included, so `--checkpoint` / `from_pretrained` can load it directly. The VQ-VAE comes from `Alpha-VLLM/Lumina-DiMOO`.
- **Other settings.** Any `train.py` flag can be appended, e.g. `bash scripts/train/train.sh maze --epochs 10 --checkpointing`. Use environment variables to change `INIT_FROM`, `DATA_CONFIG`, `OUTPUT_DIR` and `NPROC_PER_NODE`. `--epochs` is an upper bound because the LR is constant; choose a checkpoint by validation.
- **Continuing a run.** Set `INIT_FROM=outputs/train/edit/iter7000`. Optimizer states are not saved, matching the paper setup. To fine-tune our released model further, use `INIT_FROM=lmquan/SC-CMJP-Edit`.

## 📊 Evaluation

```bash
bash scripts/eval/download_benchmarks.sh        # ImgEdit-Bench + JMaze/JNono-Test500 → data/
export GOOGLE_API_KEY=...                       # Gemini 3 Flash is the judge
```

**Image editing + understanding** (ImgEdit-Bench, 737 edits):

```bash
B=data/ImgEdit/Benchmark/singleturn
bash scripts/eval/generate_multigpu.sh --task edit --benchmark $B/singleturn.json --image_root $B --output_dir outputs/eval/edit
python scripts/eval/judge_imgedit.py   --result_dir outputs/eval/edit --benchmark $B/singleturn.json --image_root $B   # editing score
python scripts/eval/judge_grounding.py --result_dir outputs/eval/edit --benchmark $B/singleturn.json --image_root $B   # mAP@0.5:0.95
python scripts/eval/judge_text.py      --result_dir outputs/eval/edit --benchmark $B/singleturn.json                   # GPT-2-L PPL + entropy
```

**Maze / nonogram** (joint accuracy: text and image must both be correct):

```bash
T=data/JFull-1.4M/Maze-3to22-Test500
bash scripts/eval/generate_multigpu.sh --task maze --checkpoint outputs/train/maze/iter20000 \
  --benchmark $T/maze_records.jsonl --image_root $T/images --output_dir outputs/eval/maze
python scripts/eval/judge_maze.py --result_dir outputs/eval/maze --benchmark $T/maze_records.jsonl --image_root $T/images
# nonogram: the same commands with Nonogram-Test500 / nonogram_records.jsonl and judge_nonogram.py
```

Generation can be resumed, and `generate.py --limit 20` gives a quick check on a few samples.

## 🏆 Results

All samplers below run on the **same fine-tuned model**; only the sampler changes.

<table>
<tr><th rowspan="2">Sampler</th><th colspan="2">Text</th><th>Image</th><th colspan="3">Grounded understanding (mAP@0.5:0.95)</th></tr>
<tr><th>PPL ↓</th><th>Entropy ↑</th><th>ImgEdit ↑</th><th>Source</th><th>Target</th><th>Overall</th></tr>
<tr><td>MDM</td><td>8.58</td><td>4.52</td><td>1.78</td><td>0.386</td><td>0.322</td><td>0.354</td></tr>
<tr><td>ReMDM</td><td><b>8.49</b></td><td>4.49</td><td>1.73</td><td>0.388</td><td>0.318</td><td>0.353</td></tr>
<tr><td>MMaDA-Parallel</td><td>8.84</td><td><b>4.54</b></td><td>1.44</td><td>0.366</td><td>0.304</td><td>0.335</td></tr>
<tr><td><b>CO₂Jump (ours)</b></td><td>8.56</td><td>4.50</td><td><b>1.93</b></td><td><b>0.392</b></td><td><b>0.346</b></td><td><b>0.369</b></td></tr>
</table>

<table>
<tr><th rowspan="2">Sampler</th><th colspan="3">JMaze-Test500 (joint acc.)</th><th colspan="3">JNono-Test500 (joint acc.)</th></tr>
<tr><th>In-dist.</th><th>OOD</th><th>Total</th><th>In-dist.</th><th>OOD</th><th>Total</th></tr>
<tr><td>MDM</td><td>0.461</td><td>0.312</td><td>0.424</td><td>0.110</td><td>0.050</td><td>0.100</td></tr>
<tr><td>ReMDM</td><td>0.229</td><td>0.032</td><td>0.180</td><td>0.002</td><td>0.000</td><td>0.002</td></tr>
<tr><td>MMaDA-Parallel</td><td>0.419</td><td>0.304</td><td>0.390</td><td>0.143</td><td>0.113</td><td>0.138</td></tr>
<tr><td><b>CO₂Jump (ours)</b></td><td><b>0.469</b></td><td><b>0.320</b></td><td><b>0.432</b></td><td><b>0.167</b></td><td><b>0.175</b></td><td><b>0.168</b></td></tr>
</table>

<p align="center"><img src="assets/scaling.jpg" width="90%" alt="Scaling sampling steps"><br>
<em>CO₂Jump is the only sampler whose quality keeps improving as the number of denoising steps grows.</em></p>

## 🖼️ Gallery

Every clip shows **input | reasoning + answer | output** generated in one trajectory, and edits end on the boxes that the model wrote. Edits use the released checkpoint, and puzzles use the paper's maze / nonogram checkpoints, all at 256 steps (`scripts/make_demos.py`).

**Image editing + grounded understanding**

<img src="assets/gallery/deer.gif" width="100%">
<img src="assets/gallery/pumpkin.gif" width="100%">
<img src="assets/gallery/blue_fur.gif" width="100%">
<img src="assets/gallery/phone_box_remove.gif" width="100%">

<details>
<summary><b>More edits</b></summary>

<img src="assets/gallery/beach_ball.gif" width="100%">
<img src="assets/gallery/forest_spring.gif" width="100%">
<img src="assets/gallery/boot_mug.gif" width="100%">
<img src="assets/gallery/cactus.gif" width="100%">
</details>

**Maze**: the path is written as (r,c) steps and drawn in blue, in the same trajectory.

<img src="assets/gallery/maze_000236.gif" width="100%">
<img src="assets/gallery/maze_000322.gif" width="100%">

**Nonogram**: the filled cells are listed row by row and painted on the grid, both satisfying every clue.

<img src="assets/gallery/nono_000158.gif" width="100%">
<img src="assets/gallery/nono_000137.gif" width="100%">

More examples are on the [project page](https://coupled-jump.github.io).

## 📁 Repository layout

```
co2jump/              # the method: pip-installable, inference only
├── sampler.py        #   CO₂Jump sampler (coupled confidence, entropy gate, death/birth jumps)
├── pipeline.py       #   CO2JumpPipeline: image + prompt → image, answer, thinking, boxes, GIF
├── tasks.py          #   prompt formats + paper presets for edit / maze / nonogram
├── image_utils.py    #   VQ encode/decode, cropping
├── viz.py            #   scene-graph parsing, box drawing, trajectory GIF/MP4 rendering
└── model/            #   LLaDA / Lumina-DiMOO backbone
scripts/
├── infer.py          # single-sample CLI
├── make_demos.py     # batch demos from a JSON spec (+ render_trajectory.py to re-render)
├── train/            # train.py (unified trainer) + train.sh (torchrun launcher)
├── data/             # download / pre-tokenize corpora, generate new puzzles
└── eval/             # benchmark generation + Gemini / GPT-2 judges
xllmx/                # FSDP fine-tuning framework (from Lumina-mGPT / Lumina-DiMOO)
configs/              # training data configs
tests/                # CPU smoke tests: pytest -q
```

## 🙏 Acknowledgements

This project builds on [Lumina-DiMOO](https://github.com/Alpha-VLLM/Lumina-DiMOO) (backbone, VQ-VAE and training framework) and [LLaDA](https://github.com/ML-GSAI/LLaDA). We use data from [ImgEdit](https://github.com/PKU-YuanGroup/ImgEdit) and [OmniEdit](https://tiger-ai-lab.github.io/OmniEdit/), generate mazes with [maze-dataset](https://github.com/understanding-search/maze-dataset), and follow the [MDLM](https://github.com/kuleshov-group/mdlm) / [ReMDM](https://github.com/kuleshov-group/remdm) text-evaluation protocol. Thanks to all of these authors for sharing their work.

## 📜 Citation

If you find CO₂Jump useful, please cite:

```bibtex
@inproceedings{le2026concurrent,
  title     = {Concurrent Image Understanding and Generation: Self-Correcting Coupled Markov Jump Processes},
  author    = {Le, Minh-Quan and Comas, Armand and Lattas, Alexandros and Moschoglou, Stylianos and V{\'e}lez, Pedro and Raj, Amit and Germuth, Aaron and Beeler, Thabo and Samaras, Dimitris and Qiu, Di},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  url       = {https://arxiv.org/abs/2607.13188}
}
```

<p align="center"><a href="https://neurips.cc/virtual/2026/poster/154281"><img src="assets/poster.jpg" width="70%" alt="NeurIPS 2026 poster"></a></p>

## License

The code is released under the [Apache 2.0 license](LICENSE), and the model weights are derived from Lumina-DiMOO (Apache 2.0). JEdit-1M contains images from ImgEdit (Apache 2.0) and OmniEdit (MIT); see [NOTICE](NOTICE) for full attributions. The model and data are for research use. Please don't use them to create misleading or deceptive content.
