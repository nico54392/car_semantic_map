# Block map (branch `block-map`)

A Minecraft-style version of the live semantic map: the world is a fixed grid of cubes (side = `voxel`), each cube
holds the fused PE-B embedding of everything the camera saw inside it, and every cube gets a class from a cosine
matrix (cubes x class texts). Same mapper, same topics; what changes is how the map is drawn and labelled.

## What's different from `clip-openscene`
- **Cubes on the grid.** Before, each voxel was drawn at the average position of its points, so boxes drifted off the
  grid and overlapped. Now (`render:=blocks`, default here) every cloud is published at the cell centres
  `(i + 0.5) * voxel`: no overlap, no gaps between neighbours. (The data was always one entry per cell.)
- **Cosine-matrix classes.** `S = F @ Q.T`: F = block embeddings (unit length), Q = text embeddings of the class
  prompts. A class's score is its best prompt; the block takes the argmax, with confidence = softmax probability and
  margin = cosine gap to the runner-up. `/semantic_map/blocks` is coloured by class, `/semantic_map/legend` (JSON)
  says which colour is which and how many blocks each.
- **Your own class list, live.** Any words, comma-separated. Ontology names (grass, tree, puddle...) use their
  ontology prompts; anything else is used as is.

## Use
```bash
# mapper as usual (Unity or D435i); optionally start with classes
python tools/semantic_mapper.py --ros-args ... -p voxel:=0.04 -p classes:="floor, wall, table, chair, monitor, mug, phone"
# D435i launch: classes:="floor, wall, table, chair, monitor, mug, phone"

python3 tools/prompt_console.py
prompt> classes floor, wall, ceiling, table, chair, monitor, mug, phone, person
prompt> legend            # colour swatches + block counts
prompt> conf 0.5          # unsure blocks go grey
prompt> mug               # prompt heatmap as before (tick "map: prompt score" in RViz)
```
RViz: "blocks: class colours" is on by default. Set its **Size (m)** to the map's `voxel` so the cubes touch.

## Next ideas
- Free space: cast rays to mark empty cubes (needed for planning through the block map)
- Per-block class histogram over time instead of one fused embedding (robust to one bad view)
- Export the block grid (ijk, class, confidence) to the control grid / Nav2

## Removing things that left (free-space carving)

People who walked by, a chair that got moved, a ghost wall in front of the real one: each block counts the
keyframes that saw a surface in it (hits) and the keyframes whose depth landed clearly *behind* it (misses: the
camera saw through it, so whatever was there is gone). A block with at least `carve_min` misses and more misses
than `carve_ratio` x hits is deleted. "Clearly behind" = more than `carve_margin` + 2 % of the range; the nearest
depth in a 3x3 neighbourhood is used so object edges never carve, and blocks hidden behind something closer are
never touched (no information there). On by default in the mapper (`-p carve:=false` turns it off); the keyframe
log shows `-N carved`.

| param | default | meaning |
|---|---|---|
| `carve` | true | on/off |
| `carve_margin` | 0.10 | m (+2 % of range) the depth must land behind a block to count as seen-through |
| `carve_min` | 2 | see-through views before a block can go |
| `carve_ratio` | 1.0 | and more see-through views than ratio x views that saw it |

It removes ghosts *in front of* the real surface. A ghost *behind* a real wall is never seen through (the wall
hides it); re-fusing with RTAB-Map's loop-closure-corrected poses is the fix for those.
