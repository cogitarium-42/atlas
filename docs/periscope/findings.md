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

- **Within a process.** After freezing the clock, identical jobs agree byte for byte bar two
  pixels.
- **Across processes.** 44 of 64 tiles are identical. The rest differ in 0.0012% of pixels
  (3,797 of 326M, 389 by more than 8 levels).
- **Where the residual sits.** In thin seams where coplanar surfaces meet. That is consistent
  with unstable draw order from the cull's atomic append; inferred, not proven.
