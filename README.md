# Factorized Diffusion — Hacker's Deliverables

Paper: **Factorized Diffusion: Perceptual Illusions by Noise Decomposition**
(Daniel Geng\*, Inbum Park\*, Andrew Owens — ECCV 2024) · [arXiv 2404.11615](https://arxiv.org/abs/2404.11615)

A from-scratch re-implementation of the sampler on top of `diffusers` building blocks
(`UNet2DConditionModel` + `DDPMScheduler` only — no pipeline, no official code),
running on an **8 GB RTX 4060 Laptop GPU**.

## The whole paper in one line

```python
eps_tilde = sum(decomp.components(eps_k)[k] for k, eps_k in enumerate(eps_per_prompt))   # Eq. (4)
```

See [`docs/diff/factorized.diff`](docs/diff/factorized.diff): vanilla IF sampling → factorized sampling is
**+2 lines** (Eq. 4) and **+4 lines** for the inverse problem (Eq. 20).

## Layout

| path | what |
|---|---|
| `factorized/decompositions.py` | all decompositions: hybrid (Gaussian), **hybrid_fft (ours)**, triple, color, **colorblind (ours)**, motion, spatial, scaling |
| `factorized/sampler.py` | our reverse-diffusion loop for IF stage I/II: CFG per prompt, Eq. (4), variance handling, Eq. (20) |
| `factorized/models.py` | 8 GB tricks: T5-XXL on CPU + embedding cache, fp16 UNets, partial download |
| `factorized/viz.py` | views that reveal each illusion (blur / grayscale / motion blur / colour-blind sim), pyramids, GIFs |
| `scripts/generate.py` | CLI for DeepFloyd IF illusions + inverse hybrids from real photos |
| `scripts/sd_generate.py` | Stable Diffusion v1.4: `--mode latent` (paper App. F, fails for colour) vs `--mode vae` (**our x̂₀-composition through the VAE**) vs `--mode vanilla` |
| `scripts/classic_hybrid.py` | Oliva-style baseline: low-pass of one image + high-pass of another, same Gaussian as ours |
| `scripts/make_text_ref.py` | render text/logo → fixed low-pass for "hidden message" hybrids |
| `scripts/export_figs.py`, `rerender_views.py`, `plot_crosstalk.py` | slide figures: one PNG per view, re-rendered views, cross-talk bar chart |
| `scripts/run_all.sh` (IF), `run_sd.sh`, `run_sd2.sh` (SD) | every experiment in the slides, one command each |
| `tests/test_decompositions.py` | completeness, linearity, and the **cross-talk** check of Eq. (13) |
| `docs/pitfalls.md` | everything that broke |
| `docs/講稿_10min.md`, `scripts/script_10min.py` | 10-minute narration script (generated into the slides' speaker notes) |
| `slides/project/` | the presentation deck (one HTML file per slide + `deck.css`) |
| `outputs/figs/` | every figure used in the slides |
| `data/` | reference images, text renders and masks |

> `data/rick_ref.png` (a frame from the *Never Gonna Give You Up* music video) and the crops of the paper's Fig. 1
> are not redistributed here. Put your own reference photo at `data/rick_ref.png` to run `scripts/run_rickroll.sh`.

Slides: <https://claude.ai/artifact/2tTvMdBiBcP39aFXiL8J9W>

## Setup

```bash
uv venv --python 3.11 .venv
VIRTUAL_ENV=.venv uv pip install --index-strategy unsafe-best-match -r requirements.txt
# accept the licence on https://huggingface.co/DeepFloyd/IF-I-M-v1.0 and IF-II-M-v1.0, then
.venv/bin/hf auth login
.venv/bin/python -c "from factorized.models import download_weights; download_weights()"
.venv/bin/python -m pytest tests -q
```

## Run

```bash
# hybrid image (prompt order = component order: low, high)
.venv/bin/python scripts/generate.py --decomp hybrid --sigma 2 \
    --prompts "a photo of a tiger" "a photo of houseplants" --seeds 0 1 2 3 --tag tiger_plants

# hidden-message hybrid: low frequencies = rendered text, high = prompt
.venv/bin/python scripts/make_text_ref.py "NYCU" data/text_nycu.png
.venv/bin/python scripts/generate.py --decomp hybrid --sigma 2 --ref data/text_nycu.png \
    --prompts "" "a photo of a forest" --tag nycu_forest

# colour-blind hybrid (ours)
.venv/bin/python scripts/generate.py --decomp colorblind \
    --prompts "a watercolor of a forest" "a watercolor of a fox" --tag cb_forest_fox
```

### Stable Diffusion (no licence needed, ~3.2 GB VRAM, ~19 s / image on an RTX 4060 Laptop)

```bash
export HF_HUB_OFFLINE=1   # after the first download of CompVis/stable-diffusion-v1-4
# hybrid with our VAE x0-composition (default --mode vae); sigma is in 64-px units, x8 at 512 px
.venv/bin/python scripts/sd_generate.py --decomp hybrid --sigma 2 \
    --prompts "a photo of a tiger" "a photo of houseplants" --seeds 0 1 2 3 --tag sd_tiger_plants
# hidden text: tinted, mid-contrast reference works much better than black-on-white
.venv/bin/python scripts/make_text_ref.py "NYCU" data/text_nycu_green.png --fg "#A7C060" --bg "#2E4A2B"
.venv/bin/python scripts/sd_generate.py --decomp hybrid --sigma 2 --ref data/text_nycu_green.png \
    --prompts "" "a photo of a dense forest" --seeds 0 1 2 3 --gif --tag sd_text_nycu_green_forest
# baseline + ablation
.venv/bin/python scripts/classic_hybrid.py outputs/sd_vanilla_tiger/seed0.png outputs/sd_vanilla_plants/seed0.png \
    --sigma 16 --out outputs/classic_tiger_plants/t0_p0.png
bash scripts/run_sd2.sh   # includes the sigma sweep 1.0 / 1.5 / 2.5 / 3.0
```

## Results at a glance (4 seeds each)

| experiment | SD v1.4 + VAE composition | DeepFloyd IF (paper's model) |
|---|---|---|
| hybrid tiger / houseplants | works; σ = 1.5–2 balanced, σ = 1 tiger everywhere, σ = 3 tiger gone | works (13.6 s / image, 2.4 GiB) |
| colour hybrid volcano / rabbit | works (latent-space version fails 4 / 4) | works |
| colour-blind hybrid (ours) | works: fox / strawberry disappear under deutan simulation | works |
| hidden text NYCU / 影像生成 | works with tinted references; black-on-white text dominates | needs σ = 4 (σ = 2: only text); 影像生成 does not hide well |
| motion hybrid teapot / horse | clear horse on 1 / 4 seeds (seed 2), faint on the others | works, horse also visible when still |
| triple lion / waterfall / plants | low and high work, mid (waterfall) never appears | same: mid never appears |
| owl / pine forest | fails 4 / 4 | **works on 2 / 4 seeds** → the SD failure is our pipeline's, not the prompts' |
| stage II factorized vs single prompt | – | identical (0.3 / 255 mean diff): stage I decides the illusion |
