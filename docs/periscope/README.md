# Periscope tile renderer

Atlas renders Periscope's level-0 raster chunks: an orthographic top-down view of a pack, lit by
Periscope's rig, every chunk and layer from one pack load. It replaces the Blender renderer in
periscope `tool/raster_maps/`. The code is `viewer/src/ortho.rs`, on branch `wip/periscope-render`.
Do not push to `upstream`.

- [ortho-capture.md](ortho-capture.md): how to run it, the contract it reproduces, traps.
- [findings.md](findings.md): why it exists, what was measured and ruled out.

## Building

- `cargo build --release` for production: Periscope renders with `target/release/atlas.exe` and
  hashes it. The exe holds no commit id and no link time, so equal sources in one checkout
  give equal bytes. Only `scripts/build-clean.ps1` embeds a commit, for the update check of a
  published build.
- `cargo iterate` while changing Atlas: an edit takes 7–15 s instead of about a minute, into
  `target/iterate/atlas.exe` (four minutes the first time). Heights are identical and colours
  within the run-to-run difference; loading a pack takes about 1 s longer.

## Coverage probe

`atlas bake-coverage <pack> --surfaces <npz> --output <coverage.npz>` replaces Periscope's
Blender coverage probe: one ray straight up from 1.8 m above every retained nav surface, against
LOD-0 render geometry with no textures, so cutout foliage and glass are solid
(`viewer/src/render_bvh.rs`). Instances are placed by their exact affine, as `ortho.rs` places
them; Blender's importer dropped their shear and lifted decals and water 6 mm. Customs takes 20 s
against Blender's 10.7 min. Parity and the remaining open questions are in Periscope's
`docs/raster-pipeline-performance.md`, item 1.

## Geometry probe

`atlas probe-geometry <pack> --points <json> --output <json> [--exclude <prefix>]...` replaces
Periscope's Blender `probe_geometry.py`: every render surface along vertical lines through a few
game-space points, with object, root, material and height (`viewer/src/probe_geometry.rs`). It
builds the coverage scene and adds the tile renderer's texture exclusion and dedupe, but places
only the instances whose world AABB contains a point, so it costs the pack load: 0.1 s on Factory,
0.3 s on Customs, 1.4 s on Woods.

## Status, 2026-12-07

**Done:**
- frame and instance selection, verified against Periscope's importer;
- the light rig;
- scalar cuts (`minY`, `cutY`) and the per-pixel cut field;
- cutout coverage (grating, foliage) as Blender's 16 samples see it;
- puddle and water opacity;
- Blender's AgX Base view transform and its sun specular;
- transparent layers;
- offscreen target;
- batch mode;
- per-tile heights from the depth buffer;
- region batches: a few tiles of one place load only what they show (ortho-capture
  *Selection*);
- no loot overlay: a capture starts with it off, so container glow and marker boxes stay out.

**Missing before it can replace Blender:**

1. **Basement darks and water.** Colours match Blender within 1–3% on every layer of both maps
   except Factory's basement, whose translucent water is about 25% darker than Blender's
   (layer luma 59.1 against 63.2).
2. **Run-to-run differences.** 0.0012% of pixels differ between runs (see
   [findings](findings.md#determinism)).

**Later:**
- **Heights cost (measure first).** A capture with `heights` waits for the depth readback of
  each tile. Customs took 55 s with heights against 43–45 s recorded before, from runs that
  may not compare. Time one batch with and without `heights` paths; if the wait is the cost,
  map the readback a frame later instead of blocking.
- **Moss over water (polish, maybe never).** In Factory's collector tunnel the `city_moss_atlas`
  cutout draws above the water in Atlas and below it in Blender. The game is believed to draw it
  on top, so Blender may be the one that is wrong.
- **Anti-aliasing.** Deferred by choice; do it only for a real reason. Blender averages 16
  samples per pixel and Atlas takes one, so at full zoom fences, cables and diagonal edges look
  stair-stepped and upper floors lose 2–8% coverage. Most of the gap once blamed on this was
  cutout grating, now fixed (see ortho-capture *Cut field*). Supersampling cannot be done by
  rendering bigger: Customs at 4× (8608 px) lost the 8 GiB device. Shrinking on the GPU per
  sub-tile would be needed.
- **Mud decals (decide in game).** Customs' `Ground_MudWashed_decal_d` projected decals have no
  mask: the texture is opaque and vertex alpha only fades by surface angle, so Atlas paints each
  box as a solid mud rectangle. Blender draws them almost black, likely from reading their
  AG-packed normal map as RGB. Check the spots in game (e.g. world x 60.1, z 22.3); if the game
  shows no rectangle, exclude the texture as Factory excludes `Ground_SoilMuddy_decal_d`.
- **Dirty chunks only.** Periscope's pipeline should batch only the chunks whose inputs changed.
  That also keeps unchanged tiles byte-stable despite the run-to-run differences.

## Results

| | Atlas | Blender |
|---|---|---|
| Factory, all layers | 7.4 s, 64 tiles | 6.5–9 min, 16 chunks |
| Customs, level 0 | 43 s, 490 tiles, five layers | 29 min, 98 chunks, five layers |

- **Cost.** About 2.7 s (Factory) or 7 s (Customs) once per process, then 50–250 ms per
  tile. Peak 2.0 GiB of RAM and 3.0 GiB of VRAM on Customs. Breakdown in
  [findings](findings.md#cost).
- **Like for like.** Both now include the cut field and every layer. Factory's run is 6.1 s.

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
