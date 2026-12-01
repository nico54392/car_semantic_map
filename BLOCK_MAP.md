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

## Removing things that left

Two mechanisms, both on by default in the mapper:

**Transient classes (`transient`, default `person`)**: every image patch is classified against the block classes
(or the ontology) with the PE features the mapper computes anyway. People ARE mapped, but a block that was mostly
`person` in the views that saw it is transient: it expires when no keyframe has seen it for `transient_ttl`
keyframes, and a single see-through view deletes it. Someone standing in view stays; when they walk off, one look
at the empty spot clears them (their new position appears as they move). The keyframe log shows
`-N expired (person)`. Looking away for `transient_ttl` keyframes also clears them (a person you no longer see is
not trusted to still be there).

**Exclude (`exclude`, default off)**: the hard version, those classes never enter the map at all.
`-p exclude:="person"`. Log: `N% of pixels excluded`.

**Free-space carving (`carve`)**: for everything else that moves (chairs, doors, a ghost wall in front of the real
one). A block whose depth lands clearly *behind* it (the camera sees through it: whatever was there is gone) in
`carve_min` views in a row, with no view seeing it as a surface in between, is deleted. "Clearly behind" = more
than `carve_margin` + 2 % of the range, including background beyond `max_depth`; the nearest depth in a 3x3
neighbourhood is used so object edges never carve; blocks hidden behind something closer are never touched. The
keyframe log shows `-N carved`.

| param | default | meaning |
|---|---|---|
| `transient` | person | classes mapped only while seen (expire, carve on one see-through), "" = off |
| `transient_ttl` | 10 | keyframes without a view before a transient block expires |
| `exclude` | "" | classes never mapped at all |
| `exclude_margin` | 0.0 | cosine lead a transient/excluded class needs over the runner-up |
| `carve` | true | free-space carving on/off |
| `carve_margin` | 0.10 | m (+2 % of range) the depth must land behind a block to count as seen-through |
| `carve_min` | 3 | see-through views in a row before a block goes |

Carving removes ghosts *in front of* a real surface. A ghost *behind* a real wall is never seen through (the wall
hides it); re-fusing with RTAB-Map's loop-closure-corrected poses is the fix for those.
