#!/usr/bin/env bash
# Round 2: tinted hidden-message refs, sigma sweep, vanilla baselines for the classic (Oliva) hybrid.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
G=".venv/bin/python scripts/sd_generate.py"
S="0 1 2 3"
$G --mode vae --decomp hybrid --sigma 2 --ref data/text_nycu_green.png --prompts "" "a photo of a dense forest" --seeds $S --tag sd_text_nycu_green_forest --gif
$G --mode vae --decomp hybrid --sigma 2 --ref data/text_ivg_reef.png --prompts "" "a photo of a coral reef" --seeds $S --tag sd_text_ivg_reef2
$G --mode vae --decomp hybrid --sigma 2 --ref data/text_nycu_night.png --prompts "" "a photo of a city at night" --seeds $S --tag sd_text_nycu_city
$G --mode vanilla --decomp hybrid --prompts "a photo of a tiger" --seeds 0 1 --tag sd_vanilla_tiger
$G --mode vanilla --decomp hybrid --prompts "a photo of houseplants" --seeds 0 1 --tag sd_vanilla_plants
for s in 1.0 1.5 2.5 3.0; do
  $G --mode vae --decomp hybrid --sigma $s --prompts "a photo of a tiger" "a photo of houseplants" --seeds 1 --tag sd_sweep_sigma$s
done
