# Findings

Research behind the tile renderer that is still true and not obvious from the code. Measured on
an RTX 3060 Ti, December 2026.

## Why a GPU-resident renderer

Blender, measured by Periscope on Factory chunk (1, 1), 10,700 objects, 2026-12-05:

- **Scene preparation.** About 5 s per render before the first sample, even for an identical
  repeat. It scales with geometry shown, not with resolution, samples or EEVEE settings.
  Drawing 16 samples takes about 1 s.
- **Scene count.** Background renders rebuild the scene every time, so batching saves nothing:
  - a 2×2 block in one import: 204 s, against 201 s as four chunks;
  - a whole-map import: 43 s per render and 18.6 GB;
  - joined meshes: slower.
- **Overscan is the only lever.** 8 m doubled the geometry; 2 m costs two thirds of that.
- **Customs.** 13.4 s per chunk plus 4.4 ms per object; 98 chunks with five layers took 29 min.
  Three quarters of that is fixed cost.

Atlas keeps the whole map on the GPU and already reproduces the game's materials and terrain,
which are the larger part of a renderer. Upstream has been inactive since 2026-08-10, so this
extends the fork.

## Cost

Medians of six batch runs each, 2026-12-07. The spread is warm runs; the first run after a
reboot or another pack is slower.

| phase | Factory, 64 tiles at 2256 px | Customs, 98 tiles at 2152 px |
|---|---|---|
| process start | 0.22 s | 0.22 s |
| pack read and selection | 0.38 s | 0.65 s |
| GPU upload (textures, geometry, bind groups) | 1.73 s | 5.68 s |
| settle and pipeline compiles | 0.38 s | 0.50 s |
| tiles | 4.60 s | 14.40 s |
| PNG drain and exit | 0.12 s | 0.22 s |
| **total** | **7.44 s**, warm range 7.43–7.52 | **21.81 s**, warm range 21.54–22.04 |
| first run | 14.3 s | 27.7 s |
| per tile, median (p10–p90) | 52 ms (51–117) | 133 ms (66–191) |
| peak RAM, working set | 1.1 GiB | 2.0 GiB |
| peak VRAM, above idle | 1.6 GiB | 3.0 GiB |

- **Variation.** Per-tile time follows how much geometry a chunk holds. The total varies under
  1% between warm runs.
- **First runs.** The extra time is all in pack read and GPU upload. That fits a cold OS file
  cache; inferred, not tested.
- **Where Customs' time goes.** Tiles are two thirds of it and GPU upload a quarter. Those are
  the levers if it must get faster.
- **GPU contention.** With Escape from Tarkov holding 3.5 GiB of the 8 GiB card, Customs' upload
  took 16 s. The driver then lost the device and the process exited 0xC0000409 before the first
  tile, which is loud, not a bad tile. Close the game before a batch.

## GPU-driven path

- **It renders Factory and Customs correctly.** `EFT_RENDER=std` is a textured correctness
  reference.
- **The early "blank Factory" was the pipeline-compile race** (trap in
  [ortho-capture.md](ortho-capture.md)). Its signature is a byte-identical sky-only frame, which
  is deterministic and looks valid.
- **Ruled out** while chasing the blank: Hi-Z, screen-size cull, LOD, shadows, fog, u16/u32
  index width, camera pose, the extraction commit, instance bounds, BC3 alignment.
- **Instrumentation.** `EFT_CULL_DEBUG=1` (2b0a505, 3a97587) dumps the `mesh_meta` summary, the
  opaque indirect records after the cull, the draw's own fetch chain, and the share of prepass
  depth written. It is inert otherwise.
- **Latent BC3 bug.** `bc_wanted` and `prepare_tex_cpu` gate BC3 on size but not on
  `width % 4 == 0 && height % 4 == 0`; only `slice_mips` checks. This is upstream issue 19's
  crash. Our packs are not affected: 0 of 4,423 referenced textures are misaligned.
- **Factory looks dark in the viewer.** This is the pack, not the path:
  - it carries one light, an 8 m spot, because the `Day_Light` root's lights were not
    extracted;
  - its SH volume spans 145×31×174 m of a 357×92×585 m map.

  Irrelevant to tiles, which replace the pack's lighting.

## Orthographic anchors

- **No handedness flip on load.** `Instance::affine3a` uses the stored 3×4 directly, so viewer
  world space is pack space.
- **The main camera is reverse-z.** The shadow pass's `Mat4::orthographic_rh` is not.
- **Cut-field discard sites.** A per-pixel discard must go in both `gpu_draw.wgsl` and
  `gpu_prepass.wgsl`. A discard only in the colour pass leaves roofs in the depth prepass.

## Determinism

- **Measured.** Two processes write the same tiles byte for byte: every colour and heights file
  of whole-map batches on Customs (490 tiles) and Streets (528), and of region batches, which
  also match the whole-map ones. A difference between two renders of one pack is a change.
- **What it rests on.** The animation clock is frozen, the cull keeps each mesh's instances in
  pack order (`gpu_cull.wgsl` `cs_compact`), since surfaces of one mesh at equal depth show the
  last drawn, and glass walls are built in edge order. Hi-Z stays off: it reads the last frame.
- **A saturated GPU breaks it.** With three or more tiles waiting to be copied back, up to 60 of
  Customs' 490 tiles came out one level off in up to 160 pixels each (RTX 3060 Ti, driver
  616.92); with two, none in 17 whole-map runs. In those tiles the depth, the world position, the
  normal and the view vector are bit-identical but `dot(N, V)` is not, so the same shader ran in
  another compiled form; that the driver swaps it is an inference. Hence
  `ortho.rs` `MAX_READBACKS`.
