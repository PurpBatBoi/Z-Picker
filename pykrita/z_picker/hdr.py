"""Read Radiance .hdr (RGBE) images, the usual format of HDRI environment maps. Pure Python.

Only the standard orientation (-Y h +X w, top row first) and the RGBE format are supported, which is
what HDRI libraries publish. This undoes the run-length encoding only: the GPU decodes the RGBE
values and shrinks the image (shaders/hdri.frag), which is fast where Python would be slow.
"""

# Wider images keep every n-th pixel and row: limits RAM and upload size.
MAX_WIDTH = 4096


def load_rgbe(path, max_width=MAX_WIDTH):
    """-> (width, height, bytearray of r, g, b, e bytes per pixel, top row first), at most
    max_width wide."""
    with open(path, "rb") as f:
        data = f.read()
    pos, fmt = 0, None
    magic, pos = _line(data, pos)
    if not magic.startswith(b"#?"):
        raise ValueError("not a Radiance .hdr file")
    while True:
        line, pos = _line(data, pos)
        if not line:
            break
        if line.startswith(b"FORMAT="):
            fmt = line[7:].strip()
    if fmt not in (None, b"32-bit_rle_rgbe"):
        raise ValueError(
            "unsupported .hdr format %r (only RGBE)" % fmt.decode(errors="replace")
        )
    size, pos = _line(data, pos)
    parts = size.split()
    if len(parts) != 4 or parts[0] != b"-Y" or parts[2] != b"+X":
        raise ValueError(
            "unsupported .hdr orientation %r" % size.decode(errors="replace")
        )
    height, width = int(parts[1]), int(parts[3])

    step = max(1, -(-width // max_width))
    out_w, out_h = width // step, height // step
    # centre pixel of each step x step block
    keep = slice(step // 2, out_w * step, step)
    out = bytearray(out_w * out_h * 4)
    for y in range(out_h * step):
        planes, pos = _scanline(data, pos, width)
        if y % step == step // 2:
            row = (y // step) * out_w * 4
            for ch, plane in enumerate(planes):
                out[row + ch : row + out_w * 4 : 4] = plane[keep]
    return out_w, out_h, out


def _line(data, pos):
    end = data.index(b"\n", pos)
    return data[pos:end].strip(), end + 1


def _scanline(data, pos, width):
    """One row -> ((r, g, b, shared exponent) byte planes of `width` each, position after the row)."""
    head = data[pos : pos + 4]
    if not (
        8 <= width < 32768
        and len(head) == 4
        and head[0] == 2
        and head[1] == 2
        and (head[2] << 8 | head[3]) == width
    ):
        # flat (uncompressed) row: r g b e per pixel
        row = data[pos : pos + width * 4]
        if len(row) != width * 4:
            raise ValueError("truncated .hdr file")
        return tuple(row[ch::4] for ch in range(4)), pos + width * 4
    pos += 4
    planes = []
    for _ in range(4):  # run-length encoded, one channel after another
        plane, x = bytearray(width), 0
        while x < width:
            count = data[pos]
            if count > 128:  # a run of one value
                count -= 128
                if x + count > width:
                    raise ValueError("corrupt .hdr scanline")
                plane[x : x + count] = data[pos + 1 : pos + 2] * count
                pos += 2
            else:  # literal bytes
                if count == 0 or x + count > width:
                    raise ValueError("corrupt .hdr scanline")
                plane[x : x + count] = data[pos + 1 : pos + 1 + count]
                pos += 1 + count
            x += count
        planes.append(plane)
    return planes, pos
