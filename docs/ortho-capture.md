# Orthographic tile capture

Rendering a Periscope raster-map chunk from a pack: a deterministic top-down orthographic frame,
the Blender renderer's own instance selection, and a light rig that replaces the pack's baked
lighting instead of using it.

The accepted tiles are the contract. Every quantity here is taken from periscope
`tool/raster_maps/blender/render_chunk.py` and the scripts around it, not chosen, and the sections
below say which function each one comes from so a drift in either is findable.

## Invoking it

| variable | `render_chunk.py` equivalent | meaning |
|---|---|---|
| `EFT_ORTHO="cx,cz,span"` or `"cx,cz,span,rx,rz,dx,dz"` | `--center-x --center-z --span --right --down` | square centre and side in metres, plus the raster's right/down vectors. **GAME XZ.** |
| `EFT_ORTHO_PIXELS` | `--resolution` | square output size in physical pixels |
| `EFT_ORTHO_CUT_Y` | `--cut-height` | hide geometry above this world Y |
| `EFT_ORTHO_MIN_Y` | `--minimum-height` | hide geometry below this world Y |
| `EFT_ORTHO_EXCLUDE` | `render.excludeTextures` | comma-separated albedo filename prefixes to drop |
| `EFT_ORTHO_LIGHT` | — | light rig preset: `contract` (default), `bright`, `flat`, `pack` |
| `EFT_ORTHO_SUN="x,y,z,energy"` | — | override the preset's sun; direction is pack space, toward the sun |
| `EFT_ORTHO_ENV="r,g,b"` | — | override the preset's ambient, as already-multiplied radiance |
| `EFT_ORTHO_BATCH` | the whole `render_map.py` loop | a JSON file of tiles, all from ONE pack load (see *Batch mode*) |
| `EFT_ORTHO_OFFSCREEN=0` | — | A/B only: send a single tile to the window instead of an image |

Also needed, and not defaults: `EFT_CULL_PX=0,0` and `EFT_HIZ=0` (see *Culling* below). Leave
`EFT_TAA` off; temporal accumulation would make a tile depend on the frames before it.

Malformed input is refused rather than approximated. A capture that quietly framed the wrong
square, or silently skipped its selection, would be compared against the accepted tiles as if it
were valid.

## Batch mode

`EFT_ORTHO_BATCH=<file.json>` renders every chunk of every layer from one pack load and exits.
It is the whole point of the renderer: the pack load, the geometry upload and the pipeline
compiles are paid once, and a tile then costs a camera move, a frame and a PNG.

```json
{
  "pixels": 2256,
  "jobs": [
    { "out": "out/level-0/Ground_Floor/chunk-1-1.png",
      "center": [17.923077, 8.323077], "span": 43.384615,
      "right": [0.0, -1.0], "down": [-1.0, 0.0],
      "cutY": 2.048 },
    { "out": "out/level-0/Second_Floor/chunk-1-1.png",
      "center": [17.923077, 8.323077], "span": 43.384615,
      "right": [0.0, -1.0], "down": [-1.0, 0.0],
      "minY": 3.675, "cutY": 5.975, "transparent": true }
  ]
}
```

`pixels` is `renderPixels`, shared by every tile (one render target serves them all). Per job,
`center`/`span`/`right`/`down`/`minY`/`cutY` are the single-tile variables above, and
`transparent` is `render_chunk.py --transparent` — which `render_floor_chunk.py` passes for
every layer except the ground floor, so the tile comes out RGBA with the backdrop absent rather
than dark. `right`/`down` default to the identity frame and must be given together or not at all.
A malformed job refuses the whole file; a batch that silently skipped a tile would leave a hole
for the compositor to find.

Composition stays on the Periscope side: a batch renders cut variants, it does not mask or
alpha-composite them into a layer.

The batch forces `EFT_UNCAPPED` — a hidden window is never focused, and the unfocused redraw
clock would otherwise run the whole run at 2 fps.

### Measured, Factory, RTX 3060 Ti, 2256 px tiles

| | |
|---|---|
| 16 ground-floor tiles | 1.6 s of tiles, 4.5 s of process |
| 64 tiles, 4 layers | 4.4 s of tiles, 7.6 s of process |
| per tile | 50-130 ms |
| one-time load + upload + compile | ~2.9 s |
| one tile per process, for comparison | 3.6 s each |

PNG encoding runs on the IO pool so it overlaps the next tile's render instead of stalling it.

## Offscreen target

With a pixel size known, the camera draws into an image of exactly that size and the screenshot
reads back from it; the window is left holding nothing. The window's size is in LOGICAL pixels,
so a scaled desktop silently rescaled the tile, and its swapchain carried whatever UI was drawn
over it — an offscreen target has neither problem, and a batch needs no window at all.

Measured against the window path on the same build (`EFT_ORTHO_OFFSCREEN=0`), Factory chunk 1,1:
mean absolute difference 0.006 of 255, 0.19% of pixels differing by more than one level.

## Reproducibility

The same square rendered twice must come out the same, or a tile cannot be compared with an
accepted one. Two things were in the way, and the first was most of it:

- **The animation clock.** `gfx.w` carries app time, the phase behind the grass sway and the
  water shimmer, and Blender renders a still scene. Left running, six IDENTICAL jobs in one batch
  drifted apart by up to 17k pixels, growing with job index. A capture now freezes it
  (`ortho::capturing`), after which those six came back byte-identical bar two pixels.
- **What is left** is 0.0012% of pixels across 64 tiles (3,797 of 326M, 389 of them by more than
  8 levels), concentrated in thin seams where two coplanar surfaces meet. That is the signature
  of a draw order that is not stable run to run — the cull appends visible instances through an
  atomic — and it is not fixed.

Two whole batch processes agree byte-for-byte on 44 of 64 tiles and within those bounds on the
rest.

## Background

`render_chunk.py` sets ONE world background colour and reads it as both the uniform environment
and the film's backdrop. A capture does the same: the clear colour is the light rig's own `env`,
so the two stay in step across the presets, and **the procedural skybox is removed** — on an
upper-floor slab, which is mostly empty, Atlas's sky gradient was most of the tile (mean luma
143 against 15 once removed). `EFT_ORTHO_LIGHT=pack` asks for Atlas's own look and keeps the sky.

A `transparent` tile clears to nothing instead, and the grade pass carries scene alpha out
(the same lane a transparent-window launch uses).

## What else a capture turns off

Both are frame-relative effects, and a tile's frame is an arbitrary cut through the map:

- **The vignette** (`GfxSettings::vignette`, on by default) darkens the edges of the frame, so
  it prints the chunk grid into the mosaic. Plainly visible across Customs' flat ground, and
  gone once disabled.
- **Auto-exposure** would adapt to whatever one tile happens to contain, leaving neighbouring
  tiles disagreeing about how bright the same ground is. Off by default; forced off here.

`sharpen` is 0 by default and `EFT_SSAO`/`EFT_SSR`/`EFT_TAA` are opt-in, so none of them is on
unless asked for; none belongs in a tile.

## Coordinates

A map definition's `frame` is written in GAME space. Pack space — which is also Atlas world space,
since nothing flips on load — negates X: periscope `detect_floors.py::pack_to_game_xz` is
`(-pack_x, pack_z)`. `OrthoCapture::camera` converts once, so no caller carries the sign.

Negating one axis flips handedness, so the determinant `render_chunk.py` validates on the input
(-1, a top-left image frame) is +1 in pack space. The camera basis `[right, -down, right × down]`
is a proper rotation either way.

Blender space is a third frame: pack `(x, y, z) -> (x, -z, y)` (`YUP_TO_ZUP` in
`tools/blender/import_eftpack.py`). It only matters for quantities lifted out of the Blender
scripts, such as the sun direction.

## Selection is the cut, except in a batch

`capture_select` mirrors periscope `tool/raster_maps/atlas_import.py::select_bounded` step for
step: world-AABB against the chunk clip box with each cut face relaxed 0.1 m, then an albedo
filename-prefix exclusion, then a dedupe on `(meshId, affine rounded to 1e-3)`.

**The cut selects whole instances and never slices geometry.** An instance straddling the cut
plane is kept entire. So no fragment discard is needed in the colour pass or the depth prepass,
and `cut-field.npz` is never uploaded to anything — it is detection input that produces the
scalar `cutHeightMetres` per region in `build_cut_plan.py`.

The AABB is exact, from every vertex (`Pack::mesh_local_aabbs`). A strided sample aliases on a
terrain grid badly enough to move a slice's centre tens of metres, which deletes ground.

**A batch skips the box test and keeps the whole map**, because the box test is PIXEL-REDUNDANT
with the capture camera: its XZ extent is the ortho frustum's own square (wider still on a
rotated frame, where it is that square's axis-aligned bound), and its Y range strictly contains
the camera's clip range — the box relaxes the cut by 0.1 m, `_camera` by 0.05. Anything it drops
is already outside the frustum or behind a clip plane. That is what lets one resident blob serve
every tile, so a tile costs a frame rather than a pack load.

Measured: the same chunk rendered from a whole-map blob and from a box-selected one differs in 7
pixels of 5.1M, by at most 3 levels. A single tile keeps the box test anyway — there it is a
large, free saving in blob size and build time, and it is the form verified instance-for-instance
against the Blender importer.

## Culling

No cull change is needed for an orthographic view, but two defaults must be turned off:

- **Frustum.** Gribb-Hartmann plane extraction works on any projection matrix, ortho included.
  Nothing to do.
- **Screen-size cull.** The only perspective-dependent test: it rejects when
  `sphere.radius < k * distance`, and under ortho projected size does not vary with distance.
  `EFT_CULL_PX=0,0` disables it outright.
- **Distance LOD.** Mode 0 (the default) already draws the finest present shell only, which is
  what the Blender importer's `lod=0` selects.
- **Hi-Z.** Temporal, so it costs determinism. `EFT_HIZ=0`.

## Lighting

`render_chunk.py` calls `_clear_scene()` and then builds its own rig: one SUN at energy 2.0 with
`use_shadow = False`, plus a world background `(0.025, 0.03, 0.035)` at strength 0.35. It never
reads the pack's lights or its SH irradiance volume. **Reproducing that rig is the contract;
reproducing the pack's own baked lighting is the wrong target** — which is why Factory's very dark
bake does not matter here.

Lambert: a sun of irradiance `E` gives outgoing radiance `albedo * E * cos / pi`, and a uniform
environment of radiance `L` gives `albedo * L`.

The GGX lobe and the environment reflection are both aimed by the SH volume's dominant light. The
capture rig has no such light, so both are dropped while capturing.

Top-down, nearly every visible surface is a floor facing up, so the sun's `N.L` barely varies and
the rig acts mostly as a single exposure knob. The contrast in these tiles is albedo, not shading.
That is why the `flat` preset, built to sit at the contract's exposure with the modelling removed,
looks almost identical to `contract`.

## Traps

Known, reproduced, and not worth a fix — but each one costs an afternoon if rediscovered.

- **`EFT_CULL_PX` needs exactly two comma-separated values.** The parser requires `v.len() == 2`
  and otherwise falls back to `(1.5, 4.0)` in silence. `EFT_CULL_PX=0` therefore does nothing at
  all and looks like it disabled the cull; the A/B against it is really two identical baselines.

- **`EFT_PACK` is a path, not a pack name.** `EFT_PACK=factory_rework` logs
  `pack dir does not exist` once, drops to the start menu, and the process then sits there and
  **still exits 0** with no screenshot written. Looks exactly like a hang.

- **Assets resolve against the exe, not the cwd.** A release build launched from the workspace
  root finds no shaders, renders nothing, and still exits 0 having written a screenshot. Set
  `ATLAS_ASSETS_DIR` for any headless run.

- **`EFT_WIN` is in logical pixels.** On a 125%-scaled desktop `EFT_WIN=2256x2256` returns a
  2820 px image. Captures use `EFT_ORTHO_PIXELS`, which pins the window scale factor to 1; benches
  using `EFT_WIN` still have this behaviour.

- **`manifest.meshes[].vtxOffset` is a BYTE offset; `vtxCount` is a count of vertices.** Mixing
  them reads past the vertex region into the index data, where the symptom is empty or absurd
  mesh bounds rather than an error.

- **Periscope's `review/map-*.png` are padded overviews, not frame-exact renders.** Their aspect
  does not match `frame.widthMetres / heightMetres`. Do not use them to test framing; render the
  whole frame and one chunk from the same build and check the chunk lands where
  `render_map.chunk_center` predicts.

- **Comparing a capture against an accepted tile by brightness tells you nothing about framing.**
  The two are lit differently enough that edge and coverage cross-correlation finds spurious
  peaks. Compare geometry against geometry.

- **A capture's screenshot must name the same target the camera drew into.** Pointing the camera
  at an offscreen image while still shooting `Screenshot::primary_window()` writes a perfectly
  valid, entirely black PNG: the window has no camera, so nothing ever clears it.

- **`reset_map_view` rebuilds the skybox after `setup` decided not to.** Removing it in one place
  only is silent — the tile looks lit and framed, with a sky gradient where the slab is empty.

- **A frame-counted settle cannot see a pipeline compile.** This one *was* fixed — see
  `DRAW_PIPELINES_READY` — but the failure mode is worth knowing: a specialization still compiling
  draws nothing, with no error and no missing resource, and the frame presents normally. Captured
  early, the result is a sky-only image that looks like a real render. It reproduced only on the
  first run after the shader source changed, so repeated warm runs said nothing about it.
