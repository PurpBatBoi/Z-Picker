"""Prepare a model (.obj/.glb/.gltf/...) as a Z-Picker shape: its triangles, smooth normals and a
bounding volume hierarchy (BVH), packed for the shaders to read with texelFetch. Also a simplified
copy for shadow, ambient occlusion and reflection rays.

Runs outside Krita (it needs trimesh, numpy, pillow and fast-simplification, which Krita's Python
lacks):

    uvx --python 3.12 --with trimesh --with pillow --with fast-simplification \\
        python tools/prep_mesh.py models/sphere.obj pykrita/z_picker/meshes/sphere.npz

The mesh is fitted the same way for every shape: its longest side spans 2 units, it is centred on
x/z, and its lowest point is at y = -1 (the ground). --yaw turns it about the vertical axis so its
front faces the camera (the camera looks along +z). Only geometry is used. Textures and materials are
ignored. Vertices are merged by position, so UV seams do not split the smooth normals.

Output (.npz), every array float32 with 4 values (one RGBA texel) per row:
  "tris"    3 rows per triangle: v0, v1 - v0, v2 - v0 (w = 0), in BVH order. The simplified copy's
            triangles follow the full mesh's.
  "normals" 3 rows per triangle, in the same order as "tris": the smooth (area-weighted) vertex
            normal at v0, v1, v2.
  "nodes"   4 rows per inner BVH node, describing its two children: (left min.xyz, ref),
            (left max.xyz, count), (right min.xyz, ref), (right max.xyz, count). A child with
            count > 0 is a leaf of `count` triangles from triangle `ref` on. A child with count = 0 is
            inner node `ref`. Node 0 is the root of the full mesh; the simplified copy's nodes follow,
            and its root is "proxy_root".
  "proxy_root" (one float) the simplified copy's root node; 0 if the mesh has at most PROXY_FACES
            triangles, which is then its own simplified copy.
Triangle winding is made consistent and outward, so cross(v1 - v0, v2 - v0) points out of the shape.
"""

import argparse

import numpy as np
import trimesh

LEAF_SIZE = 4  # most triangles in a BVH leaf
# The shader's traversal stack size: inner nodes may sit at most this many levels below the root,
# minus one. Near that limit the build splits in half, which caps a shape at LEAF_SIZE * 2^MAX_DEPTH
# triangles.
MAX_DEPTH = 16
BINS = 16  # candidate split planes per axis for the surface area heuristic
# Most triangles of the simplified copy that shadow and ambient occlusion rays use: their soft,
# low-frequency result does not show the difference, and they are most of the rays.
PROXY_FACES = 4096


def load_mesh(path, yaw):
    mesh = trimesh.load(path, force="mesh")
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(
        mesh
    )  # consistent winding, outward if the mesh is closed
    if not mesh.is_watertight:
        print("warning: %s is not closed; glass and subsurface may leak" % path)
    v = np.asarray(mesh.vertices, np.float64)
    lo, hi = v.min(0), v.max(0)
    v = (v - (lo + hi) / 2) * (2.0 / (hi - lo).max())
    a = np.radians(yaw)
    rot = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    v = v @ rot.T
    v[:, 1] -= v[:, 1].min() + 1.0  # rest on y = -1
    return v, np.asarray(mesh.faces, np.int64)


def smooth_normals(verts, faces):
    """Per-vertex normals: the sum of the adjacent face normals, weighted by face area."""
    tri = verts[faces]
    face_n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])  # length = 2 x area
    n = np.zeros_like(verts)
    for k in range(3):
        np.add.at(n, faces[:, k], face_n)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _area(lo, hi):
    """Half the surface area of boxes lo..hi (arrays of shape (..., 3)); empty boxes give 0."""
    d = np.maximum(hi - lo, 0.0)
    return d[..., 0] * d[..., 1] + d[..., 1] * d[..., 2] + d[..., 2] * d[..., 0]


def _sah_split(lo_t, hi_t, centre):
    """Best split of triangles (their boxes and centroids) by the surface area heuristic, binned:
    the mask of the left side, or None if no plane separates the centroids.
    """
    best = (np.inf, None)
    c_lo, c_hi = centre.min(0), centre.max(0)
    for axis in range(3):
        extent = c_hi[axis] - c_lo[axis]
        if extent <= 0.0:
            continue
        b = np.minimum(
            ((centre[:, axis] - c_lo[axis]) / extent * BINS).astype(int), BINS - 1
        )
        count = np.bincount(b, minlength=BINS)
        bin_lo = np.full((BINS, 3), np.inf)
        bin_hi = np.full((BINS, 3), -np.inf)
        np.minimum.at(bin_lo, b, lo_t)
        np.maximum.at(bin_hi, b, hi_t)
        # left side = bins 0..k, right side = bins k+1..BINS-1, for k = 0..BINS-2
        left_n = np.cumsum(count)[:-1]
        right_n = np.cumsum(count[::-1])[::-1][1:]
        left_a = _area(
            np.minimum.accumulate(bin_lo)[:-1], np.maximum.accumulate(bin_hi)[:-1]
        )
        right_a = _area(
            np.minimum.accumulate(bin_lo[::-1])[::-1][1:],
            np.maximum.accumulate(bin_hi[::-1])[::-1][1:],
        )
        cost = np.where(
            (left_n > 0) & (right_n > 0), left_n * left_a + right_n * right_a, np.inf
        )
        k = int(np.argmin(cost))
        if cost[k] < best[0]:
            best = (cost[k], b <= k)
    return best[1]


def build_bvh(tri):
    """BVH over triangles `tri` (T, 3, 3), split by the surface area heuristic. Returns (inner nodes as
    (left, right) child tuples (min, max, ref, count), triangle order). See the module docstring.
    """
    if not 2 <= len(tri) <= LEAF_SIZE << MAX_DEPTH:
        raise ValueError(
            "a shape needs 2 to %d triangles, not %d"
            % (LEAF_SIZE << MAX_DEPTH, len(tri))
        )
    lo_t, hi_t = tri.min(1), tri.max(1)
    centre = (lo_t + hi_t) / 2
    order = []
    nodes = []

    def child(idx, depth):
        """The child (min, max, ref, count) holding triangles idx; the root (depth 0) is always inner."""
        lo, hi = lo_t[idx].min(0), hi_t[idx].max(0)
        if len(idx) <= LEAF_SIZE and depth > 0:
            order.extend(idx.tolist())
            return (lo, hi, len(order) - len(idx), len(idx))
        # levels of inner nodes a balanced subtree of these triangles needs
        levels = (
            int(np.ceil(np.log2(len(idx) / LEAF_SIZE))) if len(idx) > LEAF_SIZE else 0
        )
        left = None
        if depth + levels < MAX_DEPTH:  # room for an uneven split
            left = _sah_split(lo_t[idx], hi_t[idx], centre[idx])
        if left is None:  # at the depth limit, or identical centroids: split in half
            c = centre[idx]
            axis = np.argmax(c.max(0) - c.min(0))
            left = np.zeros(len(idx), bool)
            left[np.argsort(c[:, axis], kind="stable")[: len(idx) // 2]] = True
        i = len(nodes)
        nodes.append(None)
        nodes[i] = (child(idx[left], depth + 1), child(idx[~left], depth + 1))
        return (lo, hi, i, 0)

    child(np.arange(len(tri)), 0)
    return nodes, np.array(order)


def _bvh_rows(verts, faces, tri_base, node_base):
    """(triangle rows, triangle order, node rows) of a mesh's BVH, its references offset to start at
    triangle tri_base and node node_base."""
    nodes, order = build_bvh(verts[faces])
    tri = verts[faces[order]]
    rows = np.zeros((len(tri), 3, 4), np.float32)
    rows[:, 0, :3] = tri[:, 0]
    rows[:, 1, :3] = tri[:, 1] - tri[:, 0]
    rows[:, 2, :3] = tri[:, 2] - tri[:, 0]
    node_rows = np.array(
        [
            [(*lo, ref + (tri_base if count else node_base)), (*hi, count)]
            for node in nodes
            for lo, hi, ref, count in node
        ],
        np.float32,
    )
    return rows.reshape(-1, 4), order, node_rows.reshape(-1, 4)


def pack(verts, faces):
    """The output arrays (see the module docstring) of a fitted mesh."""
    rows, order, node_rows = _bvh_rows(verts, faces, 0, 0)
    nrm = np.zeros((len(faces), 3, 4), np.float32)
    nrm[:, :, :3] = smooth_normals(verts, faces)[faces[order]]
    out = {"tris": rows, "normals": nrm.reshape(-1, 4), "nodes": node_rows}
    out["proxy_root"] = np.zeros(1, np.float32)
    if len(faces) > PROXY_FACES:
        proxy = trimesh.Trimesh(verts, faces).simplify_quadric_decimation(
            face_count=PROXY_FACES
        )
        trimesh.repair.fix_normals(proxy)
        if not proxy.is_watertight:
            print("warning: the simplified copy is not closed; shadows may leak")
        root = len(node_rows) // 4
        p_verts, p_faces = np.asarray(proxy.vertices), np.asarray(proxy.faces)
        p_rows, p_order, p_nodes = _bvh_rows(p_verts, p_faces, len(faces), root)
        p_nrm = np.zeros((len(p_faces), 3, 4), np.float32)
        p_nrm[:, :, :3] = smooth_normals(p_verts, p_faces)[p_faces[p_order]]
        out["tris"] = np.concatenate([rows, p_rows])
        out["normals"] = np.concatenate([out["normals"], p_nrm.reshape(-1, 4)])
        out["nodes"] = np.concatenate([node_rows, p_nodes])
        out["proxy_root"][0] = root
        print(
            "simplified copy for shadows, AO and reflections: %d triangles"
            % len(p_faces)
        )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mesh")
    ap.add_argument("out")
    ap.add_argument(
        "--yaw", type=float, default=0.0, help="degrees about the vertical axis"
    )
    args = ap.parse_args()
    verts, faces = load_mesh(args.mesh, args.yaw)
    out = pack(verts, faces)
    np.savez_compressed(args.out, **out)
    print(
        "%s: %d triangles, %d BVH nodes"
        % (args.out, len(faces), len(out["nodes"]) // 4)
    )


if __name__ == "__main__":
    main()
