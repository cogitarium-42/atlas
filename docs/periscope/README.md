# Periscope tile renderer

Atlas renders Periscope's level-0 raster chunks: an orthographic top-down view of a pack, lit by
Periscope's rig, every chunk and layer from one pack load. It replaces the Blender renderer in
periscope `tool/raster_maps/`. The code is `viewer/src/ortho.rs`, on branch `periscope-render`.
Do not push to `upstream`.

- [ortho-capture.md](ortho-capture.md): how to run it, the contract it reproduces, traps.
- [findings.md](findings.md): why it exists, what was measured and ruled out.

## Status, 2026-12-07

**Done:**
- frame and instance selection, verified against Periscope's importer;
- the light rig;
- scalar cuts (`minY`, `cutY`) and the per-pixel cut field;
- puddle and water opacity;
- Blender's AgX Base view transform;
- transparent layers;
- offscreen target;
- batch mode.

**Missing before it can replace Blender:**

1. **Moss over water.** In Factory's collector tunnel a moss cutout (`city_moss_atlas`) draws
   above the water in Atlas; in Blender the water covers it, which tints the moss teal. Even with
   opaque water the moss stays on top. Blender lifts water 6 mm; Atlas's water depth push comes
   to about 9 cm under this camera, so the cause is not yet known. Translucent water there is
   also about 25% darker than Blender's.
2. **Remaining colour gap.** Average brightness on Factory is now 50 against Blender's 53 on the
   ground floor and 55 against 63 in the basement. Atlas is darker in the darkest tones (dirt and
   rubble decals) and slightly less blue in the basement.
3. **Run-to-run differences.** 0.0012% of pixels differ between runs (see
   [findings](findings.md#determinism)).

**Later:**
- **Anti-aliasing.** Deferred by choice; do it only for a real reason. Blender averages 16
  samples per pixel and Atlas takes one, so at full zoom grating, fences, cables and diagonal
  edges look grainy and stair-stepped, and upper floors lose 10–13% coverage. A test render at
  4× box-filtered down matched Blender (Second Floor IoU 0.87 → 0.94). Shrinking on the GPU
  before the PNG keeps it cheap; done offline it cost 4 s per tile.
- **Dirty chunks only.** Periscope's pipeline should batch only the chunks whose inputs changed.
  That also keeps unchanged tiles byte-stable despite the run-to-run differences.
- **Load one chunk only.** A one-job batch could load just that chunk's geometry, as a single
  tile does, cutting a Customs preview from about 7 s to a few seconds.

## Results

| | Atlas | Blender |
|---|---|---|
| Factory, all layers | 7.4 s, 64 tiles | 6.5–9 min, 16 chunks |
| Customs, level 0 | 21.8 s, 98 tiles, one layer | 29 min, 98 chunks, five layers |

- **Cost.** About 2.7 s (Factory) or 7 s (Customs) once per process, then 50–250 ms per
  tile. Peak 2.0 GiB of RAM and 3.0 GiB of VRAM on Customs. Breakdown in
  [findings](findings.md#cost).
- **Not like for like.** Blender's figures include the cut field.

## Conclusions

- **The renderer works for this.** The GPU-driven path renders our packs. The "blank Factory"
  was a capture racing a pipeline compile and is fixed.
- **No cull rework for orthographic views.** Disable the screen-size cull and Hi-Z.
- **The pack's lighting is irrelevant.** The contract replaces it, and top-down the rig is
  mostly an exposure knob.
- **One whole-map blob serves every chunk.** The per-chunk box test changes nothing the camera
  does not.
- **Viewer effects break tiles.** The clock, sky, vignette, auto-exposure and distance LOD each
  broke them, so check any new display effect the same way.
