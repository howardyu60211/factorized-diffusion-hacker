#!/usr/bin/env bash
# Plan B / extension: every illusion on Stable Diffusion v1.4 via OUR VAE x0-composition.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
G=".venv/bin/python scripts/sd_generate.py --mode vae"
S="0 1 2 3"
$G --decomp hybrid_fft --sigma 2 --prompts "a photo of a tiger" "a photo of houseplants" --seeds $S --tag sd_vae_fft_tiger_plants
$G --decomp hybrid --sigma 2 --ref data/text_nycu.png --prompts "" "a photo of a forest" --seeds $S --tag sd_text_nycu_forest --gif
$G --decomp hybrid --sigma 2 --ref data/text_ivg.png --prompts "" "a photo of a coral reef" --seeds $S --tag sd_text_ivg_reef
$G --decomp colorblind --prompts "a watercolor of a mountain landscape" "a watercolor of a red fox" --seeds $S --tag sd_cb_landscape_fox
$G --decomp colorblind --prompts "a painting of a tree" "a painting of a strawberry" --seeds $S --tag sd_cb_tree_strawberry
$G --decomp motion --kernel 7 --prompts "a photo of a horse" "a photo of a teapot" --seeds $S --tag sd_motion_horse_teapot
$G --decomp triple --sigma 1.0 --sigma2 1.6 --prompts "a photo of a lion" "a photo of a waterfall" "a photo of houseplants" --seeds $S --tag sd_triple_lion_waterfall_plants
$G --decomp hybrid --sigma 2 --prompts "a photo of an owl" "a photo of a pine forest" --seeds $S --tag sd_vae_owl_forest
