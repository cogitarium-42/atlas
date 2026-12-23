"""Bake StaticDeferredDecal projectors onto the geometry inside their boxes.

The game projects them per pixel, from depth. A pack has no such pass, so each decal is clipped out
of its receivers once, by `atlas project-decals` (viewer/src/decal_project.rs), and drawn as geometry
that carries what the game's shader needs (see `extract_decals.py` for the material half).
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(_ROOT)
from eft_pipeline.tarkmap_core.culls import far_only_groups

# Drawn after the G-buffer the game's decals paint into, so nothing lands on them.
FORWARD_ROLES = {"glass", "water"}


def _atlas_exe():
    p = os.environ.get("EFT_ATLAS_EXE", "").strip()
    if p and os.path.isfile(p):
        return p
    p = os.path.join(_ROOT, "target", "release", "atlas.exe" if os.name == "nt" else "atlas")
    if not os.path.isfile(p):
        raise SystemExit("decals: no atlas binary to project with - `cargo build --release` or set EFT_ATLAS_EXE")
    return p


def receivers(instances):
    """The instances a decal can land on: placed, drawn into the G-buffer, and of each LOD group the
    finest level only. A coarser shell lies close to the finest, so paint on both would show twice.
    Far-only stand-ins are not in the pack."""
    far_only = far_only_groups(instances)
    placed = [it for it in instances if it.get("mesh") and it.get("m") and not it.get("drop")]
    finest = {}
    for it in placed:
        lod = it.get("lod")
        if lod:
            key = (it.get("lv"), lod["g"])
            finest[key] = min(finest.get(key, lod["i"]), lod["i"])
    out = []
    for it in placed:
        lod = it.get("lod")
        if lod and ((it.get("lv"), lod["g"]) in far_only or lod["i"] != finest[(it.get("lv"), lod["g"])]):
            continue
        roles = {s.get("role") for s in it.get("subs") or []}
        if roles and roles <= FORWARD_ROLES:
            continue
        out.append(it)
    return out


def project_decals(dataset, decals, log=print):
    """Bake every decal against the dataset's own geometry. Returns the surviving instances."""
    if not decals:
        return decals
    with open(os.path.join(dataset, "scene.json"), encoding="utf-8") as f:
        used = receivers(json.load(f).get("instances") or [])
    log("  [decals] projecting %d decal(s) against %d instance(s)" % (len(decals), len(used)))
    names = list(dict.fromkeys(it["mesh"] for it in used))
    mesh_ix = {n: i for i, n in enumerate(names)}
    with tempfile.TemporaryDirectory(prefix="decals_") as tmp:
        job, names_p, out_p = (os.path.join(tmp, n) for n in ("job.npz", "names.json", "result.json"))
        np.savez(job,
                 inst_mesh=np.asarray([mesh_ix[it["mesh"]] for it in used], np.int64),
                 inst_m=np.asarray([it["m"] for it in used], np.float64).reshape(len(used), 16),
                 dec_m=np.asarray([d["m"] for d in decals], np.float64).reshape(len(decals), 16),
                 dec_clip=np.asarray([d["subs"][0]["decal"]["normalClip"] for d in decals], np.float64))
        with open(names_p, "w", encoding="utf-8") as f:
            json.dump(names, f)
        if os.environ.get("PERF_DEC_JOB"):
            import shutil
            for f in (job, names_p):
                shutil.copy(f, os.environ["PERF_DEC_JOB"])
        proc = subprocess.run([_atlas_exe(), "project-decals", dataset, "--job", job, "--names", names_p,
                               "--output", out_p], capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
        for line in (proc.stderr or "").splitlines():
            log(line)
        if proc.returncode != 0:
            raise SystemExit("decals: atlas project-decals exited %d" % proc.returncode)
        with open(out_p, encoding="utf-8") as f:
            res = json.load(f)["results"]

    out = []
    counts = {None: 0, "empty": 0}
    tri_total, kept, painted, thinned = 0, 0.0, 0.0, 0
    for di, (dec, r) in enumerate(zip(decals, res, strict=True)):
        if not isinstance(r, list):
            counts[r] += 1
            continue
        faces, part, whole = r
        # The mesh carries WORLD positions and REAL uv coordinates, so the instance is identity
        # and the sub's tiling only has to remap the unit square onto the atlas cell.
        out.append(dict(dec, mesh="decal_bake_%05d__gen.obj" % di,
                        m=[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                        subs=[dict(dec["subs"][0], n=faces)]))
        tri_total += faces
        kept += part
        painted += whole
        thinned += part < whole
    log("  [decals] projected %d decal(s) onto %d triangle(s); %d had no geometry in range, %d a "
        "degenerate box; %d past the triangle budget left out props (%.2f%% of the painted area)"
        % (len(out), tri_total, counts["empty"], counts[None], thinned,
           100.0 * (1.0 - kept / painted) if painted else 0.0))
    return out
