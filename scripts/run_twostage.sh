#!/usr/bin/env bash
# "Generate, then hide": the Rick Roll recipe applied to text-only hybrids.
#   Stage A: generate the FAR subject normally (same prompt on both components = plain sampling).
#   Stage B: pin that image's low frequencies (inverse problem, paper Eq. 20) and generate the
#            NEAR prompt on top -- the far subject can no longer be pulled apart by the near prompt.
#   bash scripts/run_twostage.sh ref     # stage A
#   bash scripts/run_twostage.sh hide    # stage B (needs data/gen_*.png picked from stage A)
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
G="$PY scripts/generate.py"
case "${1:-ref}" in
  ref)
    for s in tiger owl cat; do
      case $s in tiger) P="a photo of a tiger's face";; owl) P="a photo of an owl's face";; cat) P="a photo of a cat's face";; esac
      $G --decomp hybrid --sigma 2 --prompts "$P" "$P" --seeds 0 1 2 3 --tag gen_$s
    done ;;
  hide)
    # same NEAR prompts as the one-stage runs in run_all.sh -> a fair comparison
    # colour: pin full low-pass colour; luma: pin only low-pass luminance (near prompt picks the colours)
    for pair in "tiger|a photo of houseplants" "owl|a photo of a pine forest" "cat|a photo of a night market in taiwan"; do
      s=${pair%%|*}; P=${pair#*|}
      $G --decomp hybrid      --sigma 2 --ref data/gen_$s.png --prompts "" "$P" --seeds 0 1 2 3 --tag two_${s}_color
      $G --decomp hybrid_luma --sigma 2 --ref data/gen_$s.png --prompts "" "$P" "$P" --seeds 0 1 2 3 --tag two_${s}_luma
    done ;;
  ref2)
    # v2 references, like the Rick Roll photo: one subject, centred, on a PLAIN WHITE backdrop, so a
    # silhouette mask can pin only the subject and leave the background free
    W="centered, isolated on a plain white background, studio photo"
    for pair in "owl|a photo of an owl's face, front view" "panda|a photo of a giant panda's face, front view" \
                "cat|a photo of a cat sitting, front view, full body" "skull|a photo of a human skull, front view" \
                "rabbit|a photo of a rabbit sitting upright with tall ears, front view, full body"; do
      s=${pair%%|*}; P=${pair#*|}
      $G --decomp hybrid --sigma 2 --prompts "$P, $W" "$P, $W" --seeds 0 1 2 3 --tag gen2_$s
    done ;;
  hide2)
    # v2 = the full Rick Roll recipe: pin the low-pass LUMINANCE only inside the subject's silhouette
    # (scripts/make_subject_mask.py), keep only a coarse brightness pin (sigma 6) on the backdrop, and
    # pick near prompts whose own shapes match. 8 seeds each.
    for s in panda cat skull rabbit; do
      [ -f data/gen2_${s}_mask.png ] || $PY scripts/make_subject_mask.py data/gen2_$s.png data/gen2_${s}_mask.png
    done
    while IFS='|' read -r s tag P; do
      [ -z "$s" ] && continue
      $G --decomp hybrid_region --sigma 2 --ref data/gen2_$s.png --mask-luma data/gen2_${s}_mask.png --sigma-bg 6 \
         --prompts "" "$P" --seeds 0 1 2 3 4 5 6 7 --tag v2_${s}_$tag
    done <<'PAIRS'
panda|lakes|aerial photo of a snowy valley with two dark round lakes in the middle, dark pine forests on the hills at the top corners, a small dark rock below the lakes
panda|caves|a photo of a snowy hillside with two dark cave openings side by side, dark boulders, overcast white sky
cat|peaks|a photo of a lone dark mountain with two sharp pointed peaks at the summit, a snowy slope down the middle, snowy ground, bright hazy sky
cat|church|a photo of a gothic stone church with two pointed spires, a white facade in the middle, snowy square, bright cloudy sky
skull|cliff|a photo of a white limestone sea cliff with two dark round cave openings and a smaller dark cave below them, rocks at the bottom
skull|house|a photo of an old white stone house with two dark round windows and a dark doorway, a row of white steps below
rabbit|cypress|a photo of two tall slender cypress trees on top of a round grassy hill, snowy ground, bright sky
rabbit|castle|a photo of a sandstone castle with two tall narrow towers on a round hill, snowy ground, bright sky
PAIRS
    ;;
  soft)
    # v3: same as hide2 but with the reference contrast lowered to 60% (scripts/soften_ref.py) --
    # high-contrast subjects (panda patches, skull sockets) otherwise show through at close range
    for s in panda cat skull rabbit; do
      [ -f data/gen2_${s}_c60.png ] || $PY scripts/soften_ref.py data/gen2_$s.png data/gen2_${s}_c60.png --k 0.6
    done
    while IFS='|' read -r s tag P; do
      [ -z "$s" ] && continue
      $G --decomp hybrid_region --sigma 2 --ref data/gen2_${s}_c60.png --mask-luma data/gen2_${s}_mask.png --sigma-bg 6 \
         --prompts "" "$P" --seeds 0 1 2 3 4 5 6 7 --tag v3_${s}_$tag
    done <<'PAIRS'
panda|caves|a photo of a snowy hillside with two dark cave openings side by side, dark boulders, overcast white sky
panda|lakes|aerial photo of a snowy valley with two dark round lakes in the middle, dark pine forests on the hills at the top corners, a small dark rock below the lakes
cat|church|a photo of a gothic stone church with two pointed spires, a white facade in the middle, snowy square, bright cloudy sky
skull|cliff|a photo of a white limestone sea cliff with two dark round cave openings and a smaller dark cave below them, rocks at the bottom
rabbit|castle|a photo of a sandstone castle with two tall narrow towers on a round hill, snowy ground, bright sky
PAIRS
    ;;
  ref4)
    # v4 references: subjects with strong inner features but NOT filling the frame (lesson from panda/owl)
    for pair in "oldman|a portrait photo of an old man with long white hair and a long white beard, head and shoulders, dark coat" \
                "owlbody|a photo of an owl perched, front view, full body, small in the frame" \
                "catface|a photo of a cat's head, front view, small in the frame"; do
      s=${pair%%|*}; P=${pair#*|}
      P="$P, centered, isolated on a plain gray background, studio photo"
      $G --decomp hybrid --sigma 2 --prompts "$P" "$P" --seeds 0 1 2 3 --tag gen4_$s
    done ;;
  hide4)
    while IFS='|' read -r s tag P; do
      [ -z "$s" ] && continue
      $G --decomp hybrid_region --sigma 2 --ref data/gen4_$s.png --mask-luma data/gen4_${s}_mask.png --sigma-bg 6 \
         --prompts "" "$P" --seeds 0 1 2 3 4 5 6 7 --tag v4_${s}_$tag
    done <<'PAIRS'
oldman|falls|a photo of a tall white waterfall pouring down between dark cliffs, white mist at the top, dark forest below, overcast sky
oldman|mountain|a photo of a dark mountain with a snowy summit and a wide white glacier flowing down the middle, dark forest at the bottom, gray sky
owlbody|tower|a photo of a tall old stone tower with two round yellow lit windows near the top and a pointed roof, at dusk, gray sky
owlbody|lighthouse|a photo of an old lighthouse with two round glowing windows at the top, rocky shore, at dusk, gray sky
catface|gables|a photo of an old stone house with two steep pointed gables on its roof and two round glowing windows, at dusk, gray sky
catface|chalet|a photo of a snowy alpine chalet with two pointed roof peaks and two round lit windows, at night
PAIRS
    ;;
  ref5)
    # v5 tiger references (round 3): the face-filling close-up of round 1 never hid -- try the
    # Rick Roll layout instead (subject smaller than the frame, plain backdrop)
    for pair in "tigerface|a photo of a tiger's head, front view, small in the frame" \
                "tigersit|a photo of a tiger sitting, front view, full body, small in the frame" \
                "tigerlie|a photo of a tiger lying down, side view, full body"; do
      s=${pair%%|*}; P=${pair#*|}
      P="$P, centered, isolated on a plain gray background, studio photo"
      $G --decomp hybrid --sigma 2 --prompts "$P" "$P" --seeds 0 1 2 3 --tag gen5_$s
    done ;;
  hide5)
    # tiger, round 3. A tiger is told apart mostly by COLOUR (orange / white / black), and its
    # stripes are too fine to survive the low-pass -- so besides the luma-only pin (luma) we also
    # pin coarse colour inside the silhouette (color: --mask, sigma_in 2.5).
    # data/gen5_tigersit_mask.png was made with --thr 0.3 (0.2 swallowed the floor)
    while IFS='|' read -r mode s tag P; do
      [ -z "$s" ] && continue
      M=data/gen5_${s}_mask.png
      if [ "$mode" = color ]; then X="--mask $M --sigma2 2.5"; else X=""; fi
      $G --decomp hybrid_region --sigma 2 --ref data/gen5_$s.png --mask-luma $M --sigma-bg 6 $X \
         --prompts "" "$P" --seeds 0 1 2 3 4 5 6 7 --tag v5_${s}_${tag}_$mode
    done <<'PAIRS'
luma|tigerface|temple|a photo of an old orange stone temple with two small pointed roof corners on top, two round dark windows, white marble walls on both sides, a white staircase at the bottom, gray sky
luma|tigerface|hill|a photo of a round autumn hill covered with orange maple trees, two dark caves in the middle, two small rocky peaks on top, white snow on both sides at the bottom, gray foggy sky
luma|tigersit|mountain|a photo of an orange sandstone mountain with two small pointed rocks on its summit, a white waterfall down the middle, white snow at its foot, gray sky
luma|tigersit|temple|a photo of an old orange temple on a hill with a small tower on top with two pointed eaves, white walls, white steps at the bottom, gray sky
luma|tigerlie|mesa|a photo of a long orange sandstone mesa in the desert, a taller white rock at its left end with two dark caves, gray overcast sky, pale sand in front
color|tigerface|temple|a photo of an old orange stone temple with two small pointed roof corners on top, two round dark windows, white marble walls on both sides, a white staircase at the bottom, gray sky
color|tigerface|hill|a photo of a round autumn hill covered with orange maple trees, two dark caves in the middle, two small rocky peaks on top, white snow on both sides at the bottom, gray foggy sky
color|tigerface|pumpkin|a photo of a big carved orange pumpkin with two dark eye holes and a small nose hole, white candle wax dripping down its sides, gray background
color|tigersit|mountain|a photo of an orange sandstone mountain with two small pointed rocks on its summit, a white waterfall down the middle, white snow at its foot, gray sky
color|tigerlie|mesa|a photo of a long orange sandstone mesa in the desert, a taller white rock at its left end with two dark caves, gray overcast sky, pale sand in front
PAIRS
    ;;
  hide5b)
    # tiger, round 4: colour pin only (round 3 showed luma-only loses the tiger); sigma_in per line
    while IFS='|' read -r sin s tag P; do
      [ -z "$s" ] && continue
      M=data/gen5_${s}_mask.png
      $G --decomp hybrid_region --sigma 2 --ref data/gen5_$s.png --mask $M --sigma2 $sin --mask-luma $M --sigma-bg 6 \
         --prompts "" "$P" --seeds 0 1 2 3 4 5 6 7 --tag v5b_${s}_${tag}
    done <<'PAIRS'
2.5|tigerface|tree|a photo of a big round autumn tree with orange leaves, white birch branches, a dark hollow in the trunk, gray foggy sky, snowy ground
2.5|tigerface|lantern|a photo of a big round orange paper lantern painted with white and black patterns, hanging in front of a gray wall
2.5|tigerlie|train|a photo of an old orange steam locomotive with a white front, side view, gray sky, snowy ground
2.5|tigersit|temple|a photo of an old orange temple on a hill with a small tower on top with two pointed eaves, white walls, white steps at the bottom, gray sky
3|tigerlie|mesa3|a photo of a long orange sandstone mesa in the desert, a taller white rock at its left end with two dark caves, gray overcast sky, pale sand in front
PAIRS
    ;;
  match)
    # round 2 (the Rick Roll lesson): pick a NEAR prompt whose own low frequencies already look like
    # the far subject, so the two components stop fighting
    OWL="a photo of an old stone bridge with two round arches over a calm river at sunset, the arches and their reflections form two dark circles, golden light"
    CAT="a photo of a snowy mountain with two sharp pointed peaks above a wide frozen valley at dusk, dark red sky"
    TIGER="a photo of an autumn canyon with layered orange rock walls and dark vertical crevices, white mist in the middle"
    for pair in "owl|$OWL" "cat|$CAT" "tiger|$TIGER"; do
      s=${pair%%|*}; P=${pair#*|}
      $G --decomp hybrid      --sigma 2 --ref data/gen_$s.png --prompts "" "$P" --seeds 0 1 2 3 --tag match_${s}_color
      $G --decomp hybrid_luma --sigma 2 --ref data/gen_$s.png --prompts "" "$P" "$P" --seeds 0 1 2 3 --tag match_${s}_luma
    done ;;
  hide6)
    # more picks for the deck (teammate: cat-house ears stick out, owl-in-forest is just "owl in the
    # background"). Colour pin inside the silhouette (the tiger lesson), near subjects whose own
    # features land on the far subject's features and whose colours match the reference.
    while IFS='|' read -r ref s tag P; do
      [ -z "$s" ] && continue
      M=data/${ref}_${s}_mask.png
      $G --decomp hybrid_region --sigma 2 --ref data/${ref}_$s.png --mask $M --sigma2 2.5 --mask-luma $M --sigma-bg 6 \
         --prompts "" "$P" --seeds 0 1 2 3 4 5 6 7 --tag v6_${s}_${tag}
    done <<'PAIRS'
gen2|skull|cliff|a photo of a pale limestone cliff with two large dark round caves side by side and a small dark cave below them, a row of white boulders at the bottom, gray sky
gen2|skull|mansion|a photo of an old white stone mansion at night with two large dark round windows on the upper floor, a dark doorway below, white columns along the bottom, gray sky
gen2|skull|igloo|a photo of a big snow igloo with two dark round holes and a small dark entrance, a row of ice blocks at the bottom, gray winter sky
gen4|owlbody|church|a photo of a brown stone church tower with two round yellow stained glass windows near the top and a pointed roof, at dusk, gray sky
gen4|owlbody|stump|a photo of a huge old brown tree stump in a misty field with two round yellow mushrooms growing on it near the top, gray sky
gen4|catface|peaks|a photo of two pointed gray rocky mountain peaks with two round green lakes below them, a white snowfield and a small brown hut in the middle, gray sky
gen4|catface|fortress|a photo of a gray stone fortress with two pointed towers and two round green windows, a white wall below, gray sky
gen2|cat|church|a photo of a small gray stone chapel with two pointed spires on the roof and a white front door, gray stone path, gray sky
gen2|rabbit|rocks|a photo of a brown sandstone rock formation in the desert with two tall thin pinnacles on top, pale sand in front, gray sky
gen2|rabbit|castle|a photo of a brown sandstone castle with two tall thin towers on top, white steps in front, gray sky
gen2|panda|hill|a photo of a white snowy hill with two black round boulders on top, two dark caves in the middle and a dark rock below them, gray sky
gen4|oldman|falls|a photo of a tall white waterfall pouring down between dark cliffs, white mist at the top, dark forest below, overcast sky
PAIRS
    ;;
  repro6)
    # one-stage, text-only hybrids (the paper's setting) for the reproduction slide
    while IFS='|' read -r tag F N; do
      [ -z "$tag" ] && continue
      $G --decomp hybrid --sigma 2 --prompts "$F" "$N" --seeds 0 1 2 3 --tag r6_$tag
    done <<'PAIRS'
skull_flowers|an oil painting of a skull|an oil painting of a vase of flowers
dog_village|a photo of a dog|a photo of a snowy mountain village
owl_falls|a photo of an owl|a photo of a waterfall
man_canyon|a lithograph of an old man's face|a lithograph of a canyon
cat_cliff|a photo of a cat's face|a photo of a rocky cliff
PAIRS
    ;;
  ref7)
    # new far subjects that are not in the deck yet; same plain-backdrop references as ref2
    W="centered, isolated on a plain white background, studio photo"
    while IFS='|' read -r s P; do
      [ -z "$s" ] && continue
      $G --decomp hybrid --sigma 2 --prompts "$P, $W" "$P, $W" --seeds 0 1 2 3 --tag gen7_$s
    done <<'PAIRS'
elephant|a photo of an elephant's head, front view, big ears spread out, trunk hanging down
butterfly|a photo of an orange monarch butterfly with wings spread open, top view
penguin|a photo of an emperor penguin standing, front view, full body
monalisa|the Mona Lisa painting, a portrait of a woman with long dark hair and folded hands
shiba|a photo of a shiba inu dog's face, front view
trex|a photo of a tyrannosaurus rex toy, side view, full body
liberty|a photo of the Statue of Liberty, green copper statue, front view, full body
dolphin|a photo of a dolphin jumping in an arc, side view
PAIRS
    ;;
  hide7)
    # new subjects (ref7): colour pin inside the silhouette; near subjects picked so the user can tell
    # what they are up close (the plant/tiger cover was dropped because up close it looked like nothing)
    while IFS='|' read -r s tag P; do
      [ -z "$s" ] && continue
      M=data/gen7_${s}_mask.png
      $G --decomp hybrid_region --sigma 2 --ref data/gen7_$s.png --mask $M --sigma2 2.5 --mask-luma $M --sigma-bg 6 \
         --prompts "" "$P" --seeds 0 1 2 3 4 5 6 7 --tag v7_${s}_${tag}
    done <<'PAIRS'
elephant|canyon|a photo of a gray rock canyon with two wide cliffs on the sides and a tall narrow gray waterfall pouring down the middle, two white curved rocks at the bottom, white sky
elephant|castle|a photo of an old gray stone castle with two wide wings and a tall narrow tower in the middle, two white curved bridges at the bottom, white sky
butterfly|glass|a photo of a symmetrical orange stained glass window with black lead lines and small white dots, in a gray stone wall
butterfly|maples|a photo of two orange autumn maple trees with black branches leaning apart, a thin dark trunk between them, gray foggy sky
penguin|mountain|a photo of a tall dark mountain with a wide white snowfield on its face and a yellow sunrise glow near the summit, blue sky
penguin|lighthouse|a photo of a tall black and white lighthouse with a yellow lamp near the top, blue sky
monalisa|arch|a photo of a dark stone archway in a hillside opening onto a pale sunlit valley, dark trees on both sides, a dark path at the bottom
monalisa|cave|a photo looking out of a dark cave at a pale sandy desert through a rounded opening, dark rocks around it
shiba|peaks|a photo of an orange rocky mountain with two pointed peaks, white snow on the lower slopes, a small dark cave in the middle, white sky
shiba|autumn|a photo of an orange autumn hillside with two pointed orange trees at the top, a white snowy meadow below, a small dark pond in the middle, white sky
trex|ridge|a photo of a long green mossy rock ridge with a large boulder at the left end and trees growing on it, white foggy sky
trex|log|a photo of a long green mossy fallen tree trunk with big roots at the left end and broken branches below it, white foggy sky
liberty|cypress|a photo of a tall green cypress tree with one thin branch raised at the top, on a stone base, at night, dark blue sky
liberty|spire|a photo of a tall green copper church spire on a stone tower, at night, dark blue sky
dolphin|arch|a photo of a gray curved rock arch over the blue sea, white foam, blue sky
dolphin|wave|a photo of a gray curved ocean wave breaking with white foam, blue sea
PAIRS
    ;;
  ref8)
    # round 8: subjects whose own colours already look like landscape (the elephant/canyon lesson:
    # a colour pin that has to paint penguin-blue or T-rex-green onto the near scene looks fake)
    W="centered, isolated on a plain white background, studio photo"
    while IFS='|' read -r s P; do
      [ -z "$s" ] && continue
      $G --decomp hybrid --sigma 2 --prompts "$P, $W" "$P, $W" --seeds 0 1 2 3 --tag gen8_$s
    done <<'PAIRS'
camel|a photo of a camel standing, side view, full body, two humps
stag|a photo of a red deer stag's head with large branching antlers, front view
eagle|a photo of a bald eagle with wings spread wide, front view
bear|a photo of a brown bear standing upright, front view, full body
gorilla|a photo of a gorilla's face, front view
swan|a photo of a white swan with a curved neck, side view
PAIRS
    ;;
  hide8)
    # round 8: loose, generic near prompts (round 7 T-rex/penguin looked staged and painted)
    while IFS='|' read -r s tag P; do
      [ -z "$s" ] && continue
      M=data/gen8_${s}_mask.png
      $G --decomp hybrid_region --sigma 2 --ref data/gen8_$s.png --mask $M --sigma2 2.5 --mask-luma $M --sigma-bg 6 \
         --prompts "" "$P" --seeds 0 1 2 3 4 5 6 7 --tag v8_${s}_${tag}
    done <<'PAIRS'
camel|dunes|a photo of sand dunes in the desert under a pale sky
camel|hills|a photo of brown rocky hills in the desert, pale sky
stag|tree|a photo of a bare winter tree in a snowy field
stag|oak|a photo of an old brown tree with bare branches against a white foggy sky
eagle|peak|a photo of a snowy mountain peak with dark rocky ridges, gray sky
eagle|range|a photo of a dark rocky mountain range with snow, gray sky
bear|hill|a photo of a brown rocky hill covered with dry grass, white foggy sky
bear|haystack|a photo of a big haystack in a field, white foggy sky
gorilla|cliff|a photo of a dark gray rocky cliff with caves
gorilla|lava|a photo of dark volcanic rocks in the gray mist
swan|falls|a photo of a white waterfall at dusk, blue sky
swan|beach|an aerial photo of a white sand beach along a blue sea
PAIRS
    ;;
esac
