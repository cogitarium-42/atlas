"""Bake Blender's AgX Base view transform into the 64^3 LUT the tile capture's grade pass reads.

Periscope's raster tiles are Blender renders through view "AgX" on display "sRGB" with no look
(render_chunk.py asks for "Medium High Contrast", a name Blender 5.2 does not have, and keeps
the default). This evaluates that exact transform with Blender's own OpenColorIO config, so the
capture reproduces it rather than an approximation.

    blender --background --factory-startup --python tools/blender/bake_agx_lut.py -- <out.bin>

Output: 64^3 RGBA float16 little-endian texels, R index fastest, then G, then B: the layout of
`GradeLutCpu::texels`. Texel i on an axis holds scene-linear Rec.709 input
2 ** (LOG2_MIN + i / 63 * (LOG2_MAX - LOG2_MIN)), and its value is the display output decoded
back to linear, since the capture target applies the sRGB encode. `viewer/src/render/grade.rs`
and `grade.wgsl` hold the same two constants.
"""

import os
import sys

import bpy
import numpy as np
import PyOpenColorIO as ocio

LOG2_MIN = -12.47393  # AgX's own lower bound: black below it
LOG2_MAX = 4.0        # 16x scene white; AgX output has saturated well before
SIZE = 64


def main():
    out = sys.argv[sys.argv.index("--") + 1]
    config_path = os.path.join(
        bpy.utils.resource_path("LOCAL"), "datafiles", "colormanagement", "config.ocio"
    )
    config = ocio.Config.CreateFromFile(config_path)
    transform = ocio.DisplayViewTransform(src="Linear Rec.709", display="sRGB", view="AgX")
    cpu = config.getProcessor(transform).getDefaultCPUProcessor()

    axis = 2.0 ** (LOG2_MIN + np.arange(SIZE) / (SIZE - 1) * (LOG2_MAX - LOG2_MIN))
    b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
    rgb = np.ascontiguousarray(np.stack([r, g, b], axis=-1).reshape(-1, 3), dtype=np.float32)
    cpu.applyRGB(rgb)
    display = np.clip(rgb, 0.0, 1.0)
    linear = np.where(display <= 0.04045, display / 12.92, ((display + 0.055) / 1.055) ** 2.4)
    rgba = np.concatenate([linear, np.ones((linear.shape[0], 1))], axis=1).astype("<f2")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    rgba.tofile(out)
    grey = 0.18
    probe = np.array([[grey, grey, grey]], dtype=np.float32)
    cpu.applyRGB(probe)
    print("[agx] wrote %s (%d bytes); 0.18 grey -> display %.4f" % (out, rgba.nbytes, probe[0, 0]))


main()
