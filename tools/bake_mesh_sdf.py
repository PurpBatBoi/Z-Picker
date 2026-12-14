"""Bake a mesh (.glb/.gltf/.obj/...) into a signed distance grid that Z-Picker loads as a shape.

Runs outside Krita (it needs open3d and trimesh, which Krita's Python lacks):

    uvx --python 3.12 --with open3d --with trimesh python tools/bake_mesh_sdf.py \\
        model.glb pykrita/chroma_sphere/meshes/<name>.npz --yaw 180

The mesh is fitted like the built-in shapes: its longest side spans 2 units, centred on x/z, and
its lowest point at y = -1 (the ground). --yaw turns it about the vertical axis so its front faces
the camera (the camera looks along +z). Only geometry is used; textures and materials are ignored.

Output (.npz): "sdf" = float16 grid indexed [z, y, x] (the order a 3D texture upload expects),
"normals" = int8 grid [z, y, x, 3]: the normal of the nearest triangle (x127), turned outward, used
for flat (faceted) shading; "half" = half the edge of the cube the grids cover, centred on the
origin. Sample positions are the voxel centres, so texture coordinate = p / (2 * half) + 0.5 matches
them exactly.
"""

import argparse

import numpy as np
import open3d as o3d
import trimesh

MARGIN = 0.06  # empty space around the shape inside the grid, so the surface never touches its edge


def load_mesh(path, yaw):
    mesh = trimesh.load(
        path, force="scene"
    ).to_geometry()  # every part, transforms applied
    v = np.asarray(mesh.vertices, np.float64)
    lo, hi = v.min(0), v.max(0)
    v = (v - (lo + hi) / 2) * (2.0 / (hi - lo).max())
    a = np.radians(yaw)
    rot = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    v = v @ rot.T
    v[:, 1] -= v[:, 1].min() + 1.0  # rest on y = -1
    return v.astype(np.float32), np.asarray(mesh.faces, np.uint32)


def bake(verts, faces, n, samples):
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(verts), o3d.core.Tensor(faces))
    half = float(np.abs(verts).max()) + MARGIN
    axis = (-half + (np.arange(n) + 0.5) * (2 * half / n)).astype(
        np.float32
    )  # voxel centres
    y, x = np.meshgrid(axis, axis, indexing="ij")
    sdf = np.empty((n, n, n), np.float16)
    normals = np.empty((n, n, n, 3), np.int8)
    # One z-slice at a time keeps peak memory to a slice of query points, not the whole grid.
    for k, z in enumerate(axis):
        pts = np.stack([x, y, np.full_like(x, z)], -1).reshape(-1, 3)
        # Sign by majority vote of several rays per point: tolerates small holes and overlapping parts.
        d = scene.compute_signed_distance(
            o3d.core.Tensor(pts), nsamples=samples
        ).numpy()
        sdf[k] = d.reshape(n, n)
        near = scene.compute_closest_points(o3d.core.Tensor(pts))
        nrm = near["primitive_normals"].numpy()
        # Triangle winding may be inconsistent: turn each normal outward, i.e. along the direction
        # from the surface to the point outside it (away from it for points inside).
        out = (pts - near["points"].numpy()) * np.sign(d)[:, None]
        nrm *= np.where((nrm * out).sum(1) < 0, -1.0, 1.0)[:, None]
        normals[k] = np.round(nrm * 127).astype(np.int8).reshape(n, n, 3)
    return sdf, normals, half


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mesh")
    ap.add_argument("out")
    ap.add_argument(
        "--yaw", type=float, default=0.0, help="degrees about the vertical axis"
    )
    ap.add_argument("--res", type=int, default=160, help="grid cells per axis")
    ap.add_argument(
        "--samples",
        type=int,
        default=9,
        help="rays per point for the inside test (odd)",
    )
    args = ap.parse_args()
    verts, faces = load_mesh(
        args.mesh, args.yaw
    )  # the full trimesh scene is freed here
    sdf, normals, half = bake(verts, faces, args.res, args.samples)
    np.savez_compressed(args.out, sdf=sdf, normals=normals, half=np.float32(half))
    inside = (sdf < 0).mean() * 100
    print(
        "%s: %d triangles -> %d^3 grid, half %.3f, %.1f%% inside"
        % (args.out, len(faces), args.res, half, inside)
    )


if __name__ == "__main__":
    main()
