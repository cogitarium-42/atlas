# Projected decals

How `extract_decals.py`, `decal_project.py`, `atlas project-decals` and the viewer's shader turn
the game's `StaticDeferredDecal` projectors into geometry that looks as the game draws it.
Figures tagged **[unverified]** restate source comments and were not re-measured.

---

## 1. What a StaticDeferredDecal is

`StaticDeferredDecal` is a custom IL2CPP MonoBehaviour. It carries no mesh, no MeshFilter and no MeshRenderer. It is a **projector**: a GameObject whose world transform defines an oriented box, plus a rectangle into a texture atlas. At render time the engine's deferred pass rasterises the box, reads the depth buffer, reconstructs the world position of every covered pixel, transforms it into the box's local space, and - if it lands inside the box and the surface faces the projection axis - writes the atlas cell's texel over the G-buffer albedo.

Consequences for extraction:

- **A MeshRenderer walk cannot see it.** The component list on the projector GameObject contains a Transform and a MonoBehaviour, nothing renderable. Any extractor that enumerates `MeshRenderer` / `MeshFilter` / `SkinnedMeshRenderer` produces zero output for these objects. All spray paint, graffiti, painted road markings, blood/oil stains and tyre marks in the map are invisible to such a walk. On the reference map there are **1,737** of them across its level files (`extraction/intel/extract_decals.py:5`) **[unverified]** - note that `extraction/intel/extract_decals.py:79` gives **1,269** for the same map (quoted in §6). Both comments exist; the source reconciles them nowhere, so neither count should be relied on.
- **A name search cannot find them either.** Projector GameObject names are recycled from whatever was duplicated to make them. The projector that paints the writings atlas at the reference checkpoint is named `decal_carshadow (70)` (`extraction/intel/extract_decals.py:8`). Do not filter by name; filter by resolved script class.
- **The image is not on the receiving surface's material.** The receiving wall/plate/road has its own untouched material. Nothing about the receiver records that a decal is painted on it.

The extraction goal is to convert each projector into ordinary geometry: triangles that lie on the receiving surfaces, with UVs into the atlas cell, so a downstream importer needs no projector support at all.

## 2. Finding the projectors without typetrees

IL2CPP builds ship **no script typetrees for user MonoBehaviours**. The serialized object's type has only the base-class fields; the derived fields are an opaque byte tail. Two things follow.

**(a) Read the header with the assert disabled.**
`o.read_typetree(check_read=False)` (`extraction/intel/extract_decals.py:318`) parses only the base `MonoBehaviour` fields - `m_GameObject`, `m_Enabled`, `m_Script`, `m_Name` - and does **not** raise when the reader stops before end-of-stream. With the default `check_read=True` every one of these objects throws and the walk yields nothing.

**(b) Resolve the class name through MonoScript.**
`m_Script` is a `PPtr<MonoScript>` = `(m_FileID: i32, m_PathID: i64)`. The class name lives on the `MonoScript` object, whose `m_ClassName` string **is** typetree-readable (MonoScript is a builtin type).

Resolution rule (`extraction/intel/extract_decals.py:321-327`):

```
fid, spid = m_Script.m_FileID, m_Script.m_PathID
if fid == 0:                       # MonoScript is in THIS file
    cls = local_monoscripts[spid].m_ClassName
else:                              # one hop through the file's externals table
    fname = externals[fid - 1].name        # NOTE: 1-based index
    cls   = monoscripts_of(fname)[spid].m_ClassName
keep if cls == "StaticDeferredDecal"
```

The **externals table is 1-based**: `m_FileID == 0` means "this file", `m_FileID == n` means `externals[n-1]`. Off-by-one here resolves every class name to the wrong script and the walk silently returns zero projectors.

The externals table is fetched off the first sub-file that exposes one (`extraction/intel/extract_decals.py:228-234`); MonoScript maps per external file are cached by filename (`extraction/intel/extract_decals.py:113-128`).

## 3. The payload

After the 32-byte-plus-name MonoBehaviour header (`(12 + 4 + 12 + 4 + len(m_Name) + 3) & ~3`) come 72
bytes, little-endian, no alignment padding:

| offset | type | field |
|---|---|---|
| 0 | 4 × f32 | atlas rect x1, y1, x2, y2 in texture pixels, origin **bottom-left** |
| 16 | 2 × f32 | the texture size the rect was authored against |
| 24 | i32, i64 | material PPtr: file id, path id |
| 36 | i32 | draw order, ascending |
| 40 | f32 | normal clip, on the cosine between surface normal and box Y |
| 44 | f32 | normal fade |
| 48 | f32 | edge clip, in box units |
| 52 | f32 | edge fade |
| 56 | 4 × f32 | tint RGBA |

Read this way, 0.3% of the 37,494 projectors on the twelve maps are invisible head on; reading the
clip values without the shader's normalisation (§7) makes it 10.6%.

Rects carry small negative insets and can overrun the texture by a pixel: authored bleed. It wraps on
a repeating texture and is cut on a clamped one. Only external material pointers (file id > 0) are
accepted.

---

## 4. Material and texture

The material gives `_Color`, `_AlphaMultiplier`, `_MainTex` with its scale and offset, and
`_BumpMap`. Most textures resolve through **one hop**: the material file's own externals table names
the file that holds the Texture2D.

`col` is `_Color` × tint. Both are read as sRGB, Unity's convention for colour properties; the
bytecode does not prove it.

---

## 5. The projector transform

Build the world TRS by walking Transform parents, in **raw Unity space** (left-handed, Y-up, metres).

Quaternion `(x,y,z,w)` → 3×3 (`extraction/intel/extract_decals.py:97-103`):

```
R = [[1-2(y²+z²),   2(xy - zw),   2(xz + yw)],
     [  2(xy + zw), 1-2(x²+z²),   2(yz - xw)],
     [  2(xz - yw),   2(yz + xw), 1-2(x²+y²)]]
```

Parent composition (`extraction/intel/extract_decals.py:273-301`):

```
pos   = parent_pos + R(parent_rot) @ (local_pos * parent_scale)     # component-wise scale first
rot   = parent_rot ⊗ local_rot                                      # Hamilton product, parent on the left
scale = parent_scale * local_scale                                  # component-wise
```

Hamilton product as written:

```
x = w1x2 + x1w2 + y1z2 − z1y2
y = w1y2 − x1z2 + y1w2 + z1x2
z = w1z2 + x1y2 − y1x2 + z1w2
w = w1w2 − x1x2 − y1y2 − z1z2
```

Root case (`m_Father.m_PathID == 0`, or a father not present in the file): local TRS **is** world TRS.

This composition tracks scale component-wise and therefore does not model the shear a rotated non-uniform parent scale would introduce. Decal projectors sit in shallow, axis-aligned hierarchies where this holds; a receiver-geometry extractor must **not** use this shortcut (see the "never TRS-decompose" rule).

Final matrix emitted per decal (`extraction/intel/extract_decals.py:391-403`):

```
M3 = R(rot) @ diag(scale)
m  = row-major 4×4:  [M3[0,:], pos.x,
                      M3[1,:], pos.y,
                      M3[2,:], pos.z,
                      0,0,0,   1]
```

This is **RAW Unity space**, exactly like every other instance matrix in the scene. The global handedness conjugation is owned by the assembler; applying it here applies it twice.

**Active state.** A projector is live when every GameObject on its Transform parent chain has `m_IsActive == true` (walk capped at 64 levels, `extraction/intel/extract_decals.py:303-311`) **and** the MonoBehaviour's `m_Enabled` is set (`extraction/intel/extract_decals.py:387`). Inactive projectors are still emitted, tagged `drop: true`.

**What actually consumes `drop`.** The bake does not: `project_decals` iterates *every* decal, `drop: true` included, and writes baked OBJs for them (`extraction/intel/decal_project.py:167`). The assembler is what discards them, wholesale, at load: `_live = [d for d in _dec if not d.get('drop')]` (`eft_pipeline/assemble_bevy.py:702`). So a `drop: true` projector costs bake time and disk, and only a consumer that skips the assembler's filter can ever use one.

---

## 6. The projector box

The box spans **local X and local Z as the image plane** and projects along **local Y**. Across the
reference map's projectors the atlas cell's aspect ratio matches |X| / |Z| about three times better
than |X| / |Y| **[unverified]**.

- UV scale is rect size ÷ payload size, UV offset rect corner ÷ payload size, then `_MainTex_ST`. **V is not flipped**: the rect's origin and Unity's textures are both bottom-left.
- The pack's frame mirrors X, so U runs against the box's X: `u = 0.5 - x`, `v = 0.5 + z`, with x and z in box units (-0.5..0.5). Reading U directly mirrors every glyph while placement stays right.
- The bake hardcodes that mirror; the assembler reads `coordinates.global_matrix`. A config that changes it separates decals from geometry without an error.

---

## 7. What the game's shader does

`Decal/DeferredDecalDiffuseNormalsDynamicEditor` paints 37,461 of the 37,494 projectors. From its
bytecode, for a G-buffer pixel at box position p (-0.5..0.5 per axis) with normal n:

```
d     = n . boxY                         discard where d < normalClip
N     = sat(((d - normalClip) / (1 - normalClip))^2 * normalFade)
e     = min(0.5 - |p|) over the three axes
E     = e < edgeClip ? sat((e / edgeClip)^2 * edgeFade) : 1
rgb   = texture.rgb * _Color.rgb * tint.rgb
alpha = sat(texture.a * _Color.a * tint.a * _AlphaMultiplier * N * E)
```

blended SrcAlpha / OneMinusSrcAlpha over the G-buffer albedo. Without E a projector's box shows as a
rectangle; without the tint most dust and dirt is far too pale. The other 33 projectors (caustics and
an "Ultra Deferred" variant) use the same formula approximately.

The decal's own normal map is not applied.

---

## 8. The bake

`atlas project-decals` (`viewer/src/decal_project.rs`) clips each receiver's triangles to the box and
writes `meshes/decal_bake_<i>__gen.obj` with a `.vcol.npy` beside it, lifted 12 mm off the surface.
A tree over the receivers' boxes and one per mesh pick the triangles near the box, whose bounds need the
dual basis because a sheared projector's axes are not orthogonal; mesh bounds come from the `.msh`.
COLOR_0 carries what the shader needs per pixel: rgb = box position (0..1), a = the receiver's smooth
normal along box Y mapped to 0..1. `gpu_draw.wgsl` `projected_fade()` evaluates N and E from it with
the material's `decal` block (`normalClip`, `normalFade`, `edgeClip`, `edgeFade`, `alphaMultiplier`).

- **Receivers** are the instances the pack draws up close: the finest level of each LOD group, no far-only stand-ins, no glass or water, which the game draws after the G-buffer.
- **Budget.** A decal over 1,500 triangles keeps only receivers it paints at 0.01 m² per triangle or more, or at 0.002 where it paints over 5 m² of one. Floors and walls stay; small dense props lose their paint. The build prints the share of painted area left out.
- Draw order is the payload's order, then extraction order.
- A decal with no surface in its box ships nothing.

`EFT_DECAL_TRACE=<name>` follows one projector through the extractor; `EFT_DECAL_DEBUG=1` prints
rejects.

---

## 9. Not covered

Decals that are ordinary meshes (`Sand_decal_*`, puddle atlases) are not projectors and do not pass
through here. They can reach past the surface they lie on.
