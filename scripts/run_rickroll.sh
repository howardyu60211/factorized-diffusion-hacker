#!/usr/bin/env bash
# Rick Roll hybrid (inverse problem, paper Eq. 20): the low-pass is FIXED to a user-supplied photo
# (data/rick_ref.png); the high-pass is generated from a Christmas-tree prompt.
# From far away you see Rick; up close, a Christmas tree.
#   bash scripts/run_rickroll.sh if   # DeepFloyd IF (the paper's pixel model)
#   bash scripts/run_rickroll.sh luma # IF, fix only low-freq luminance (more natural)
#   bash scripts/run_rickroll.sh angel # IF, luma-only + an angel topper (face where Rick's face is)
#   bash scripts/run_rickroll.sh region # IF, body = luma only, face = colour + detail (best)
#   bash scripts/run_rickroll.sh scene  # IF, only the silhouette pinned, real background
#   bash scripts/run_rickroll.sh nature # IF, Rick silhouette as a volcano / mountain
#   bash scripts/run_rickroll.sh sd   # Stable Diffusion v1.4 + our x0-through-VAE composition
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
TREE="a photo of a decorated Christmas tree with lights"
case "${1:-if}" in
  region)
    # body: only coarse luminance pinned (keeps the pose); head (tight hair+skin mask):
    # colour + finer detail pinned (sigma2 < sigma) so the face actually looks like Rick
    [ -f data/rick_head_mask.png ] || $PY scripts/make_head_mask.py data/rick_ref.png data/rick_head_mask.png
    ANGEL="a photo of a Christmas tree topped with an angel figurine with ginger hair, warm fairy lights"
    for s2 in 1.0; do
      $PY scripts/generate.py --decomp hybrid_region --sigma 2.0 --sigma2 $s2 --mask data/rick_head_mask.png \
        --ref data/rick_ref.png --ref-component 0 --prompts "" "$ANGEL" --seeds 0 1 2 3 \
        --tag if_rickroll_head_angel_in$s2
    done ;;
  scene)
    # only Rick's SILHOUETTE is pinned (luma, sigma 2); the background is free, so the model paints a
    # real room instead of meaningless blobs. Head: optional coarse colour (ginger hair), no face detail.
    [ -f data/rick_person_mask.png ] || $PY scripts/make_person_mask.py data/rick_ref.png data/rick_person_mask.png --ellipse 252 165 68 92
    [ -f data/rick_head_mask.png ] || $PY scripts/make_head_mask.py data/rick_ref.png data/rick_head_mask.png
    ROOM="a photo of a decorated Christmas tree in a bright cozy living room with a fireplace and presents, warm fairy lights"
    AROOM="a photo of a decorated Christmas tree topped with an angel with ginger hair, in a bright cozy living room with a fireplace and presents"
    R="--decomp hybrid_region --sigma 2.0 --ref data/rick_ref.png --ref-component 0 --mask-luma data/rick_person_mask.png --seeds 0 1 2 3"
    $PY scripts/generate.py $R --prompts "" "$ROOM" --tag if_rickroll_scene_room
    $PY scripts/generate.py $R --mask data/rick_head_mask.png --sigma2 2.0 --prompts "" "$AROOM" --tag if_rickroll_scene_angel
    $PY scripts/generate.py $R --mask data/rick_head_mask.png --sigma2 2.0 --sigma-bg 6 --prompts "" "$AROOM" \
      --tag if_rickroll_scene_angel_bg6
    # same, but just a tree (no angel); with / without the coarse ginger-hair colour on the head
    $PY scripts/generate.py $R --sigma-bg 6 --prompts "" "$ROOM" --tag if_rickroll_scene_room_bg6
    $PY scripts/generate.py $R --mask data/rick_head_mask.png --sigma2 2.0 --sigma-bg 6 --prompts "" "$ROOM" \
      --tag if_rickroll_scene_room_head_bg6
    SROOM="a photo of a decorated Christmas tree with a big copper-orange star on top, in a bright cozy living room with presents, warm fairy lights"
    $PY scripts/generate.py $R --sigma-bg 6 --prompts "" "$SROOM" --tag if_rickroll_scene_star_bg6 ;;
  nature)
    # no Christmas tree: subjects whose own low frequencies look like Rick -- narrow glowing top
    # (= ginger hair) on a wide dark base (= suit), a bright streak down the middle (= white shirt)
    [ -f data/rick_person_mask.png ] || $PY scripts/make_person_mask.py data/rick_ref.png data/rick_person_mask.png --ellipse 252 165 68 92
    R="--decomp hybrid_region --sigma 2.0 --ref data/rick_ref.png --ref-component 0 --mask-luma data/rick_person_mask.png --sigma-bg 6 --seeds 0 1 2 3"
    VOLCANO="a photo of a volcano at dusk with glowing orange lava at the summit and a lava flow down the middle, bright hazy sky"
    MOUNTAIN="a photo of a rugged dark mountain peak at sunset, the summit glowing orange in alpenglow, a snow gully down the middle, bright hazy sky"
    $PY scripts/generate.py $R --prompts "" "$VOLCANO" --tag if_rickroll_volcano
    $PY scripts/generate.py $R --prompts "" "$MOUNTAIN" --tag if_rickroll_mountain
    # + the head's coarse colour (ginger hair / skin), blurred by normalised convolution so the
    #   lavender backdrop does not bleed in; the prompt asks for an orange summit to explain it
    [ -f data/rick_head_mask.png ] || $PY scripts/make_head_mask.py data/rick_ref.png data/rick_head_mask.png
    H="--mask data/rick_head_mask.png --sigma2 2.0 --mask-norm"
    VOLCANO2="a photo of an erupting volcano at dusk, the summit and ash plume glowing bright orange with lava, a lava flow down the middle, bright hazy sky"
    MOUNTAIN2="a photo of a rugged dark mountain at sunset, the summit glowing bright orange-red in alpenglow, a snow gully down the middle, bright hazy sky"
    $PY scripts/generate.py $R $H --prompts "" "$VOLCANO2" --tag if_rickroll_volcano_head
    $PY scripts/generate.py $R $H --prompts "" "$MOUNTAIN2" --tag if_rickroll_mountain_head ;;
  sd)
    for s in 1.5 2.0 2.5; do
      $PY scripts/sd_generate.py --mode vae --decomp hybrid --sigma $s --ref data/rick_ref.png --ref-component 0 \
        --prompts "" "$TREE" --seeds 0 1 2 3 --tag sd_rickroll_photo_s$s
    done ;;
  if)
    # sigma is in stage-I (64 px) pixels; stage II uses 4x
    for s in 2 2.5 3 4; do
      $PY scripts/generate.py --decomp hybrid --sigma $s --ref data/rick_ref.png --ref-component 0 \
        --prompts "" "$TREE" --seeds 0 1 2 3 --tag if_rickroll_photo_s$s
    done ;;
  luma)
    # only the low-frequency LUMINANCE is fixed to the photo; low-freq colour + detail are free
    # -> no orange-hair / pink-hand tint printed onto the tree
    TREE2="a photo of a Christmas tree with a glowing star on top and a white light garland, in a bright room"
    for s in 2.5 3; do
      $PY scripts/generate.py --decomp hybrid_luma --sigma $s --ref data/rick_ref.png --ref-component 0 \
        --prompts "" "$TREE" "$TREE" --seeds 0 1 2 3 --tag if_rickroll_luma_s$s
    done
    $PY scripts/generate.py --decomp hybrid_luma --sigma 2.5 --ref data/rick_ref.png --ref-component 0 \
      --prompts "" "$TREE2" "$TREE2" --seeds 0 1 2 3 --tag if_rickroll_luma_garland_s2.5
    # a copper-orange topper lands on Rick's hair -> the red hair comes back, but as a natural object
    STAR="a photo of a Christmas tree with a big glowing copper-orange star on top and warm fairy lights"
    $PY scripts/generate.py --decomp hybrid_luma --sigma 2.5 --ref data/rick_ref.png --ref-component 0 \
      --prompts "" "$STAR" "$STAR" --seeds 0 1 2 3 4 5 6 7 --tag if_rickroll_luma_star_s2.5 ;;
  angel)
    # the star hides Rick's FACE -> use a topper that has a face (angel with ginger hair), so the head
    # region is a face both up close and from far away; smaller sigma keeps more facial structure
    ANGEL="a photo of a Christmas tree topped with an angel figurine with ginger hair, warm fairy lights"
    STAR="a photo of a Christmas tree with a big glowing copper-orange star on top and warm fairy lights"
    for s in 2.5 2.0; do
      $PY scripts/generate.py --decomp hybrid_luma --sigma $s --ref data/rick_ref.png --ref-component 0 \
        --prompts "" "$ANGEL" "$ANGEL" --seeds 0 1 2 3 --tag if_rickroll_luma_angel_s$s
    done
    $PY scripts/generate.py --decomp hybrid_luma --sigma 2.0 --ref data/rick_ref.png --ref-component 0 \
      --prompts "" "$STAR" "$STAR" --seeds 0 1 2 3 --tag if_rickroll_luma_star_s2.0 ;;
esac
echo DONE
