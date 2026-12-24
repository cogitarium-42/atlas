# Orthographic tile capture

Renders Periscope raster chunks from a pack: an orthographic top-down frame, Periscope's instance
selection and Periscope's light rig. Every quantity comes from periscope
`tool/raster_maps/blender/render_chunk.py` and the scripts around it; the function each one
comes from is named here, so drift on either side can be traced.

## Invoking it

| variable | `render_chunk.py` | meaning |
|---|---|---|
| `EFT_ORTHO="cx,cz,span[,rx,rz,dx,dz]"` | `--center-x --center-z --span --right --down` | square centre and side in metres, raster right/down vectors. **Game XZ.** |
| `EFT_ORTHO_PIXELS` | `--resolution` | square output size, physical pixels |
| `EFT_ORTHO_CUT_Y` / `EFT_ORTHO_MIN_Y` | `--cut-height` / `--minimum-height` | hide geometry above / below this world Y |
| `EFT_ORTHO_EXCLUDE` | `render.excludeTextures` | comma-separated albedo filename prefixes to drop |
| `EFT_ORTHO_LIGHT` | — | rig preset: `contract` (default), `bright`, `flat`, `pack` (Atlas's own lighting) |
| `EFT_ORTHO_SUN="x,y,z,energy"`, `EFT_ORTHO_ENV="r,g,b"` | — | override the preset's sun (pack space, toward the sun) and ambient radiance |
| `EFT_ORTHO_BATCH=<file.json>` | the `render_map.py` loop | many tiles from one pack load |
| `EFT_ORTHO_RELIEF="contact,edge[,radius]"` | — | optional batch shading before grading. Strengths 0–1, contact radius 0.05–1.5 m (default 0.8 m). Off when unset |
| `EFT_ORTHO_OFFSCREEN=0` | — | A/B only: render a single tile to the window |

Also required: `EFT_CULL_PX=0,0` and `EFT_HIZ=0` (see *Culling*). Leave `EFT_TAA` off. Malformed
input is refused rather than approximated: a wrong frame would be compared as if it were valid.

For a scratch comparison, set `EFT_ORTHO_RELIEF=0.45,0.5,0.8` on the batch
process only. Keep 2 m of overscan. The pass darkens the foot of tall
objects and outlines the upper lip of drops in the visible depth buffer.
It leaves heights and alpha alone. Tree crowns and furniture can also
receive shading. Periscope's chunk cache does not track this variable.

## Batch mode

```json
{
  "pixels": 2256,
  "jobs": [
    { "out": "out/Ground_Floor/chunk-1-1.png", "center": [17.923077, 8.323077],
      "span": 43.384615, "right": [0.0, -1.0], "down": [-1.0, 0.0], "cutY": 2.048 },
    { "out": "out/Second_Floor/chunk-1-1.png", "center": [17.923077, 8.323077],
      "span": 43.384615, "right": [0.0, -1.0], "down": [-1.0, 0.0],
      "minY": 3.675, "cutY": 5.975, "transparent": true }
  ]
}
```

- `pixels` is `renderPixels`, shared by every job (one render target).
- Per job the fields mirror the single-tile variables. `right`/`down` default to identity and
  come together or not at all.
- `transparent` is `--transparent`: clear to nothing, write RGBA. Periscope passes it for every
  layer except the ground floor.
- `field` is the job's per-pixel cut field, replacing `minY`/`cutY`. See *Cut field*.
- `heights` (optional) is a PNG path for the tile's heights. See *Heights*.
- `puddleOpacity` and `waterOpacity` (top level, default 1) are `render.puddleOpacity` and
  `render.waterOpacity`. Untextured water joins the blend pass as the importer's `deep` colour at
  that opacity.
- `region` (top level, default false) loads only what the jobs' squares can show, as a single
  tile does: the instances the box test keeps, against the squares joined, their materials'
  textures and the grass clumps that reach the box. See *Selection*.
- One malformed job refuses the whole file, so no tile is silently skipped.
- Each frame draws one tile. Its pixels are copied back while the next is drawn, two at most
  (`MAX_READBACKS`; see [findings](findings.md#determinism)), and encoded on all threads, with
  a cap on tiles not yet written. A tile that cannot be read back or written ends the batch with
  an error.
- Compositing stays in Periscope.
- A batch forces `EFT_UNCAPPED`. A hidden window is never focused, so the unfocused redraw clock
  would run at 2 fps.

## Coordinates

- **Game space** is what a map definition's `frame` uses.
- **Pack space** is also Atlas world space, because nothing flips on load. It negates X:
  `(-pack_x, pack_z)` is periscope `detect_floors.py::pack_to_game_xz`. `OrthoCapture::camera`
  converts once.
- **Determinant.** The input frame's determinant is −1 (top-left image); in pack space it is +1.
  The camera basis `[right, -down, right × down]` is a proper rotation either way.
- **Blender space** is pack `(x, y, z) → (x, -z, y)` (`YUP_TO_ZUP` in
  `tools/blender/import_eftpack.py`). It matters only for values lifted from the Blender
  scripts, such as the sun direction.

## Selection

- **Single tile.** `capture_select` mirrors periscope `atlas_import.py::select_bounded` in order:
  1. World AABB against the chunk clip box, each cut face relaxed by 0.1 m. The AABB is exact,
     from every vertex (`Pack::mesh_local_aabbs`): strided samples alias on terrain grids and
     delete ground.
  2. Exclude by albedo filename prefix.
  3. Dedupe on `(meshId, affine rounded to 1e-3)`.
- **Batch.** Skips the box test and keeps the whole map resident. The box test is
  pixel-redundant with the camera:
  - its XZ extent is the frustum's square, or that square's axis-aligned bound on a rotated
    frame;
  - its Y range strictly contains the clip range (0.1 m relaxation against `_camera`'s 0.05 m).

  Measured: 7 of 5.1M pixels differ, by at most 3 levels.
- **Region batch.** `"region": true` applies the box test to the jobs' squares joined, and then
  loads only the kept instances' textures and the grass whose bounding sphere reaches the box.
  For a few tiles of one place, such as Periscope's cut preview, a pack loads in seconds
  however large the map: a 40 m preview of every layer took Factory 2.3 s, Customs 2.5 s and
  Woods 1.8 s, against 2.8, 6.8–10.9 and 12.2 s whole-map. Tiles are identical to
  whole-map ones.
- **No loot overlay.** A capture starts with the loot layer off (`ui.rs` `LayerToggles`). The
  overlay tints each container's model orange; a whole-map batch matched all 553 of Customs'
  and drew one in a dorm preview (33 pixels) that Blender does not.
- **Selection cuts whole instances.** `minY`/`cutY` cut whole instances and the camera's clip
  planes. A `field` cuts per pixel.

## Cut field

A job's `field` is what `render_cut_chunks.py::chunk_fields` hands Blender for one layer.

- **File format.** `PCF1`, then width and height as little-endian u32, then three
  little-endian f32 planes: cut, floor, coverage. Rows run along `down`, columns along `right`.
  Texel centres sit at `(i + 0.5) / n` of the render square; Periscope uses 4 per metre.
- **Rule.** Both `gpu_draw.wgsl` and `gpu_prepass.wgsl` sample the field bilinearly, clamped at
  the edge. A fragment is discarded above the cut, below the floor or under 0.5 coverage, which
  is the node group `blender/render_cut_field.py` adds to every material.
- **Upload.** The batch reads the file when the job arms and uploads it to group(2)
  binding(6). A field that fails to read stops the batch. Header slot 12 tells the shaders the
  tile kind (1 opaque, 2 transparent) for the cutout test.
- **Cutouts.** Blender alpha-tests the unfiltered texture at each of its 16 samples, so a fine
  grating keeps its coverage (Customs' `Floor_metal_grate_rust` passes 75% of its texels at
  cutoff 0.8). A mip averages that below the cutoff, which emptied whole grating roofs. A
  capture tests the top mip at a 4×4 grid over the pixel: opaque tiles keep a pixel at half
  coverage, transparent tiles keep any and store the fraction as alpha. Cutout textures load at
  full resolution in a capture, whatever the viewer's texture quality.
- **Checked against the accepted tiles.** Shown-pixel IoU, Factory: Ground and Basement 0.997,
  Second 0.957, Third 0.970. Customs: Ground 0.996, Underground 0.999, Second 0.980, Third 0.921,
  Fourth 0.939. What remains is mostly edge anti-aliasing, a few hundred thousand pixels
  concentrated in the dorms' grating.

## Heights

A job with `heights` also writes the world height of each pixel's topmost opaque surface:
16-bit grayscale PNG at the tile's resolution, value `round((y + 200) * 100)` clamped to
1..65535, 0 where nothing was drawn (`ortho::HEIGHTS_OFFSET_M`).

- **Source.** The GPU-driven draw is a `Transparent3d` phase item, so it renders into the view's
  `ViewDepthTexture`: Bevy's opaque pass clears it to 0 (reverse-z far), the main pass writes it
  after the cut-field discard, and nothing later touches it. The normal prepass has a depth
  target of its own, active only with SSAO, which a capture does not use.
- **Readback.** `ortho_readback.rs`: once a frame is submitted, its colour and its depth go
  into one buffer. `shaders/ortho_heights.wgsl` resolves the depth first, keeping the nearest of
  the view's MSAA samples (Bevy's default 4x, which rules out a plain texture copy).
- **Depth to height.** Orthographic reverse-z is linear: depth 1 at `near`, 0 at `far`, so
  `y = eye_y - (far - d * (far - near))` with `OrthoCapture::clip`'s values.
- **Translucent surfaces write none.** Water, puddles and decal colour do not write depth, so a
  height under water is the floor beneath, and water over nothing the view keeps has colour but
  no height. Road decals' depth pass does write.
- **Checked.** Against Periscope's Probe (rays through the Blender import) on Factory and Customs:
  267 of 270 sampled flat pixels within 2 cm, all within 10 cm.

## Culling

- **Frustum.** Gribb-Hartmann extraction works on an orthographic matrix unchanged.
- **Screen-size cull.** It is perspective-only: it rejects when `radius < k · distance`. Disable
  it with `EFT_CULL_PX=0,0`.
- **Distance LOD.** On by default, and under an orthographic camera it drops instances. In
  Factory's collector tunnel it dropped whole pipes and a walkway. A capture forces it off, which
  leaves the finest shell, matching the importer's `lod=0`.
- **Hi-Z.** It is temporal, so it costs determinism. `EFT_HIZ=0`.

## Lighting

- **The rig.** `render_chunk.py` clears the scene and builds:
  - one sun, energy 2.0, `use_shadow = False`;
  - a world background `(0.025, 0.03, 0.035)` at strength 0.35, which is both the ambient and
    the film backdrop.

  It never reads the pack's lights or SH volume, so reproducing the rig is the contract and the
  pack's bake is irrelevant.
- **Radiance.** Sun irradiance `E` gives `albedo · E · cos / π`; uniform ambient `L` gives
  `albedo · L`.
- **Specular.** The viewer's GGX lobe and environment reflection are aimed by the SH volume's
  dominant light, so a capture drops them. It adds the rig sun's GGX lobe instead, as Blender's
  Principled BSDF reflects it: dielectric F0 0.04 at the material's roughness. Even rough
  surfaces return about 0.008 of the sun straight up. Without it every surface was darker by
  that constant, which nearly halved the darkest tones.
- **View direction.** A capture uses the camera's axis as the view direction everywhere, as
  Blender's orthographic camera does. A direction from the camera position would shift
  reflections across a tile.
- **View transform.** The accepted tiles use AgX Base, display sRGB, no look, exposure 0.
  `render_chunk.py` asks for the look "Medium High Contrast", but Blender 5.2 names it
  "AgX - Medium High Contrast", and the script's `try/except TypeError` swallows the rejection.
  A capture on the contract rig grades with that exact transform: `tools/blender/bake_agx_lut.py`
  evaluates it through Blender's own OpenColorIO into `packs/shared/agx_base_srgb.bin` (override
  with `EFT_ORTHO_LUT`), and the grade pass reads it through a log2 shaper at exposure 1. A
  missing LUT stops the capture. `EFT_ORTHO_LIGHT=pack` keeps the game grade.
- **Why `flat` ≈ `contract`.** Top-down, almost every visible surface faces up, so the sun's
  `N·L` barely varies and the rig is mostly an exposure knob. Tile contrast is albedo.

## What a capture changes in the viewer

Each item is right for the viewer and wrong for a tile:

| effect | why it breaks a tile | capture does |
|---|---|---|
| animation clock (`gfx.w`, grass sway, water shimmer) | identical jobs drifted up to 17k px apart | freezes it (`ortho::capturing`) |
| procedural skybox | filled ~90% of an upper-floor tile (luma 143 vs 15) | clears to the rig's `env`; kept for `pack` |
| vignette | darkens each tile's own edges, so the chunk grid shows in a mosaic | off |
| auto-exposure | neighbouring tiles disagree on the same ground | off |
| distance LOD | drops instances under an orthographic camera | off |
| gizmo overlays (zone outlines, routes) | drawn past the cut field into every layer | off |
| road-decal order (SoftCutout) | composited by mesh index, so a lower road paints over a higher one: Customs' gravel tracks vanished under slab and asphalt | road depth first (coverage ≥ 0.5), then colour against it: the highest road wins |
| game grade LUT, exposure 1.35 | not Blender's view transform | AgX Base LUT, exposure 1 |
| egui side panel | drawn into the tile and lens-shifts the camera half its width | withheld, `EFT_CLEAN` |
| window target | logical-pixel size rescales on scaled desktops; UI lands in the swapchain | offscreen image, 0.006/255 mean diff vs window |

Transparent tiles carry scene alpha out through the grade pass's alpha lane.

## Traps

- **`EFT_CULL_PX` needs two values.** A single value silently falls back to `(1.5, 4.0)`.
- **`EFT_PACK` is a path, not a name.** Given a name, the app drops to the start menu and still
  exits 0 with no screenshot.
- **Assets resolve against the exe.** Without `ATLAS_ASSETS_DIR`, a release build finds no
  shaders, renders nothing, writes a screenshot and exits 0.
- **`EFT_WIN` is logical pixels.** At 125% scaling, 2256 returns 2820.
- **`vtxOffset` is bytes, `vtxCount` is vertices.** Mixing them gives absurd bounds, no error.
- **The screenshot must target what the camera draws into.** An offscreen camera with
  `Screenshot::primary_window()` writes a valid, all-black PNG.
- **`reset_map_view` re-adds the skybox** after `setup` removed it. Remove it in both places.
- **A frame-counted settle cannot see a pipeline compile.** A still-compiling specialization
  draws nothing, without error. Captures wait on `DRAW_PIPELINES_READY`. The race appears only
  on the first run after a shader change.
- **Periscope's `review/map-*.png` are padded overviews.** Do not test framing against them;
  check a chunk lands where `render_map.chunk_center` predicts.
- **Brightness comparison against accepted tiles says nothing about framing.** Lighting differs
  enough to give spurious correlation peaks. Compare geometry with geometry.
