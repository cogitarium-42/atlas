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

Also needed, and not defaults: `EFT_CULL_PX=0,0` and `EFT_HIZ=0` (see *Culling* below).

Malformed input is refused rather than approximated. A capture that quietly framed the wrong
square, or silently skipped its selection, would be compared against the accepted tiles as if it
were valid.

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

## Selection is the cut

`capture_select` mirrors periscope `tool/raster_maps/atlas_import.py::select_bounded` step for
step: world-AABB against the chunk clip box with each cut face relaxed 0.1 m, then an albedo
filename-prefix exclusion, then a dedupe on `(meshId, affine rounded to 1e-3)`.

**The cut selects whole instances and never slices geometry.** An instance straddling the cut
plane is kept entire. So no fragment discard is needed in the colour pass or the depth prepass,
and `cut-field.npz` is never uploaded to anything — it is detection input that produces the
scalar `cutHeightMetres` per region in `build_cut_plan.py`.

The AABB is exact, from every vertex (`Pack::mesh_local_aabbs`). A strided sample aliases on a
terrain grid badly enough to move a slice's centre tens of metres, which deletes ground.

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

- **A frame-counted settle cannot see a pipeline compile.** This one *was* fixed — see
  `DRAW_PIPELINES_READY` — but the failure mode is worth knowing: a specialization still compiling
  draws nothing, with no error and no missing resource, and the frame presents normally. Captured
  early, the result is a sky-only image that looks like a real render. It reproduced only on the
  first run after the shader source changed, so repeated warm runs said nothing about it.
