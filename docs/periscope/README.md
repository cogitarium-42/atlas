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
- scalar cuts (`minY`, `cutY`);
- transparent layers;
- offscreen target;
- batch mode.

**Missing before it can replace Blender:**

1. **The per-pixel cut field.** Periscope's production tiles come from
   `render_cut_chunks.py` → `blender/render_cut_field.py`. That renderer:
   - discards fragments above the field's cut, below its floor, or where coverage is under 0.5;
   - samples at world `(x, z)` with linear interpolation;
   - renders ground opaque and other layers transparent.

   Atlas only cuts at a scalar height, which matches the older `render_floor_chunk.py`.
2. **Water opacity.** `render.puddleOpacity` and `render.waterOpacity` are not applied.
3. **The look.** Atlas's grade has not been reviewed against Blender's "Medium High Contrast"
   view transform. Preset luma figures from before the sky and vignette were removed are void.
4. **Run-to-run differences.** 0.0012% of pixels differ between runs (see
   [findings](findings.md#determinism)).

**Later:**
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
- **Viewer effects break tiles.** The clock, sky, vignette and auto-exposure each broke them, so
  check any new display effect the same way.
