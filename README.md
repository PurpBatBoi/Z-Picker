# Z-Picker

<img width="1364" height="876" alt="image" src="https://github.com/user-attachments/assets/276142b5-2b0b-4977-b31a-7d19009240b1" />


A colour picker docker for Krita that shows your colour on lit 3D shapes. Set up a sky, ground and
up to four lights, pick a time of day and a material, then click anywhere on the preview to pick the
lit colour.

- Shapes: triangle meshes (a sphere, a low-poly sphere and Suzanne, the Blender monkey),
  ray-traced on the GPU. They can be rotated and shown with flat faces.
- Materials: modelled on Blender's Principled BSDF. Metallic, surface and diffuse roughness, IOR,
  alpha, RGB subsurface radius/scale/anisotropy, GGX or Multiscatter GGX specular with anisotropy
  and rotation, transmission (with thin walls), coat, sheen, emission and thin film. Normal maps
  are omitted; anisotropy uses a generated tangent. Also toon shading, with its own shadow colour,
  bands, highlight and rim, and an albedo view. The shaders compile only the features a material
  uses.
- Lighting: four lights with colour, power, direction, softness and size; sky and ground colours;
  ambient occlusion; fog; HDRI environment images (Radiance `.hdr`).
- Render & world panel: exposure, three tone mappings (soft, AgX, ACES), anti-aliasing, the ground
  plane and the environment. Optional global illumination: progressive path tracing with denoising
  and depth of field.
- Colour sliders: HSB, RGB and other models, plus a time-of-day bar.

## Requirements

- Krita 5.x (its Python plugins use PyQt5).
- OpenGL 3.3 or newer. On Windows, Krita's renderer has to be OpenGL, not ANGLE/Direct3D
  (Settings > Configure Krita > Display). Without OpenGL 3.3 the docker shows an error instead of
  the preview.

There are no other dependencies: the plugin is plain Python and GLSL, so the same files work on
Linux, Windows and macOS.

## Install

1. Build the installable archive from the repository root:

   ```sh
   python3 tools/package.py
   ```

   Then choose `dist/z_picker.zip` in Krita. A GitHub release can also attach this archive for
   direct download.
2. In Krita: Tools > Scripts > Import Python Plugin from File..., then choose the zip.
3. Restart Krita, enable "Z-Picker" under Settings > Configure Krita > Python Plugin Manager, and
   restart again.
4. Show the docker: Settings > Dockers > Z-Picker.

For development, symlink `pykrita/z_picker` and `pykrita/z_picker.desktop` into Krita's `pykrita`
resource folder (on Linux `~/.local/share/krita/pykrita/`) instead.

## Project layout

- `pykrita/z_picker/`: the plugin.
  - `docker.py`: the user interface.
  - `scene.py`: parameters, their defaults and ranges, the light rig and the camera.
  - `gpu.py`: draws the scene with OpenGL.
  - `hdr.py`: reads `.hdr` files.
  - `colorspace.py`: the colour slider models.
  - `shaders/`: GLSL. `scene.glsl` holds the ray tracing of the meshes and the shading, `fast.frag`
    is the real-time renderer and `pathtrace.frag` the global illumination. The real-time renderer
    finds what the camera sees by rasterizing the meshes (`visibility.vert`, `visibility.frag`) and
    keeps the camera samples' shadow, ambient occlusion and subsurface rays (`rays.frag`) until the
    shape or the lights change, adding more of them while the preview is still, so a new colour or
    material traces only reflections and transmission.
  - `meshes/`: the shapes, prepared from `models/`.
- `tools/prep_mesh.py`: prepares a 3D model as a shape (see its docstring). To add a shape, prepare
  it into `meshes/<name>.npz` and add `<name>` to `SHAPES` in `scene.py`.
- `tools/package.py`: builds `dist/z_picker.zip`.
- `models/`: the source models of the shapes.

Python is formatted with [Black](https://github.com/psf/black): `uvx black .`

## Licence

Copyright (C) 2026 Purps

The Z-Picker code and shaders are free software: you can redistribute and/or modify them under the
terms of the GNU General Public License as published by the Free Software Foundation, either
version 3 of the License, or (at your option) any later version. See `LICENSE`. They are
distributed in the hope that they will be useful, but WITHOUT ANY WARRANTY.

The plugin code and shaders are licensed under GPL-3.0-or-later as stated above. The meshes in
`models/` are Blender built-in primitive meshes, including Suzanne. Blender's primitive mesh data
is part of `bmo_primitive.cc`, which Blender licenses under GPL-2.0-or-later; the included GPL-3.0
license is a later version permitted by those terms. Blender describes Suzanne as a gift from old
NaN to the community. The bundled `meshes/*.npz` files are prepared from these source meshes and
are covered by the same terms.

## Credits

The meshes are derived from Blender's built-in primitives (Blender Authors; Suzanne originated as a
gift from old NaN). See [Blender's primitive mesh source](https://projects.blender.org/blender/blender/src/branch/main/source/blender/bmesh/operators/bmo_primitive.cc)
and [Blender's license information](https://www.blender.org/about/license/).

The shaders use published formulas:

- the minimal AgX tone mapping by Benjamin Wrensch
- Stephen Hill's fit of the ACES RRT + ODT
- the improved Oren-Nayar diffuse model by Yasuhiro Fujii
- the "Charlie" sheen distribution by Estevez and Kulla, with Neubelt and Pettineo's visibility term
- thin-film interference from the Airy summation, as in Belcour and Barla, "A Practical Extension
  to Microfacet Theory for the Modeling of Varying Iridescence" (SIGGRAPH 2017)
- the subsurface single-scattering albedo fit from Chiang, Kutz and Burley, "Practical and
  Controllable Subsurface Scattering for Production Path Tracing" (SIGGRAPH 2016)
