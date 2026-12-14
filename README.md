# Z-Picker

A colour picker docker for Krita that shows your colour on lit 3D shapes. Set up a sky, ground and
up to four lights, pick a time of day and a material, then click anywhere on the preview to pick the
lit colour.

- Shapes: sphere, egg, cube, cylinder, torus, pyramid, and two sculpting references (planes of the
  head, wolf head). They can be rotated and shown with flat faces.
- Materials: roughness, metallic, glass (index of refraction, tint depth), subsurface scattering,
  emission, toon shading, and an albedo view.
- Lighting: four lights with colour, power, direction, softness and size; sky and ground colours;
  ambient occlusion; fog; HDRI environment images (Radiance `.hdr`).
- Global illumination: optional progressive path tracing with denoising, depth of field and three
  tone mappings (soft, AgX, ACES).
- Colour sliders: HSB, RGB and other models, plus a time-of-day bar.

## Requirements

- Krita 5.x (its Python plugins use PyQt5).
- OpenGL 3.3 or newer. On Windows, Krita's renderer has to be OpenGL, not ANGLE/Direct3D
  (Settings > Configure Krita > Display). Without OpenGL 3.3 the docker shows an error instead of
  the preview.

There are no other dependencies: the plugin is plain Python and GLSL, so the same files work on
Linux, Windows and macOS.

## Install

1. Download `z_picker.zip`, or build it (see below).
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
  - `shaders/`: GLSL. `scene.glsl` holds the shapes and the shading, `fast.frag` is the real-time
    renderer and `pathtrace.frag` the global illumination.
  - `meshes/`: the baked model shapes.
- `tools/bake_mesh_sdf.py`: bakes a 3D model into a mesh shape (see its docstring).
- `tools/package.py`: builds `dist/z_picker.zip`.
- `models/`: the source models of the mesh shapes.
- `reference/`: design references.

Python is formatted with [Black](https://github.com/psf/black): `uvx black .`

## Licence

Copyright (C) 2026 Purps

The Z-Picker code and shaders are free software: you can redistribute and/or modify them under the
terms of the GNU General Public License as published by the Free Software Foundation, either
version 3 of the License, or (at your option) any later version. See `LICENSE`. They are
distributed in the hope that they will be useful, but WITHOUT ANY WARRANTY.

The mesh shapes are adapted from Creative Commons models and keep their licences:

- "Planes Of The Head" by romegar, CC BY-SA 4.0
  (https://sketchfab.com/3d-models/planes-of-the-head-0cce6d4069404702bd85a25187955b4c)
- "Wolfsaro Head - Anthro Canine Head Reference" by mmdrawstuff, CC BY 4.0
  (https://sketchfab.com/3d-models/wolfsaro-head-anthro-canine-head-reference-03aadbab477747728acbce807ba467fb)

See `pykrita/z_picker/meshes/LICENSE.md` for the details. The same licences apply to the source
models in `models/`.

## Credits

The shaders use published formulas:

- the square pyramid distance function by Inigo Quilez (https://iquilezles.org/articles/distfunctions/)
- the minimal AgX tone mapping by Benjamin Wrensch
- Stephen Hill's fit of the ACES RRT + ODT
- the subsurface single-scattering albedo fit from Chiang, Kutz and Burley, "Practical and
  Controllable Subsurface Scattering for Production Path Tracing" (SIGGRAPH 2016)
