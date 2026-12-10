#!/usr/bin/env bash
# All DeepFloyd-IF experiments shown in the presentation. ~1 min per 4 seeds on an RTX 4060 Laptop.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
G="$PY scripts/generate.py"
S="0 1 2 3"

# ---- paper reproductions on OUR prompts ----------------------------------------------
$G --decomp hybrid --sigma 2 --prompts "a photo of a tiger" "a photo of houseplants" --seeds $S --tag hybrid_tiger_plants --gif
$G --decomp hybrid --sigma 2 --prompts "a photo of an owl" "a photo of a pine forest" --seeds $S --tag hybrid_owl_forest
$G --decomp hybrid --sigma 2 --prompts "a photo of a cat" "a photo of a night market in taiwan" --seeds $S --tag hybrid_cat_nightmarket
$G --decomp triple --sigma 1.0 --sigma2 1.6 --prompts "a photo of a lion" "a photo of a waterfall" "a photo of houseplants" --seeds $S --tag triple_lion_waterfall_plants
$G --decomp color --prompts "a watercolor of a volcano" "a watercolor of a rabbit" --seeds $S --tag color_volcano_rabbit
$G --decomp color --prompts "a watercolor of flower arrangements" "a watercolor of a duck" --seeds $S --tag color_flowers_duck
$G --decomp motion --kernel 7 --prompts "a photo of a horse" "a photo of a teapot" --seeds $S --tag motion_horse_teapot

# ---- sigma sweep (paper Fig. 3) ------------------------------------------------------
for s in 1.0 1.5 2.0 2.5 3.0; do
  $G --decomp hybrid --sigma $s --prompts "a photo of a tiger" "a photo of houseplants" --seeds 0 --tag sweep_sigma$s
done

# ---- our insight: Gaussian (paper, cross-talk) vs ideal FFT projection (no cross-talk) --
$G --decomp hybrid_fft --sigma 2 --prompts "a photo of a tiger" "a photo of houseplants" --seeds $S --tag fft_tiger_plants
$G --decomp hybrid_fft --sigma 2 --prompts "a photo of an owl" "a photo of a pine forest" --seeds $S --tag fft_owl_forest

# ---- our extension: colour-blind hybrids -----------------------------------------------
$G --decomp colorblind --prompts "a watercolor of a mountain landscape" "a watercolor of a red fox" --seeds $S --tag cb_landscape_fox
$G --decomp colorblind --prompts "a painting of a tree" "a painting of a strawberry" --seeds $S --tag cb_tree_strawberry

# ---- our task: hidden-message hybrids (inverse problem, low-pass fixed to rendered text) --
$G --decomp hybrid --sigma 2 --ref data/text_nycu_green.png --prompts "" "a photo of a dense forest" --seeds $S --tag text_nycu_green_forest --gif
$G --decomp hybrid --sigma 2 --ref data/text_ivg_reef.png --prompts "" "a photo of a coral reef" --seeds $S --tag text_ivg_reef

# ---- ablation: factorize stage II too (paper) vs plain stage II -------------------------
$G --decomp hybrid --sigma 2 --prompts "a photo of a tiger" "a photo of houseplants" --seeds $S --stage2-plain --tag ablate_stage2_plain

# ---- our own photos (put them in data/photos/) ------------------------------------------
shopt -s nullglob
for f in data/photos/*.{jpg,jpeg,png,JPG,JPEG,PNG}; do
  n=$(basename "${f%.*}")
  $G --decomp hybrid --sigma 2 --ref "$f" --prompts "" "a photo of a flower garden" --seeds 0 1 --tag photo_${n}_garden
  $G --decomp color --ref "$f" --ref-component 0 --prompts "" "a vivid watercolor painting" --seeds 0 1 --tag photo_${n}_colorize
done
