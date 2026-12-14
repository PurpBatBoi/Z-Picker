"""Read Radiance .hdr (RGBE) images, the usual format of HDRI environment maps. Pure numpy.

Only the standard orientation (-Y h +X w, top row first) and the RGBE format are supported, which is
what HDRI libraries publish. Images are shrunk while reading so only a small result stays in memory.
"""

import numpy as np

MAX_WIDTH = 1024  # environment lighting needs no more; keeps the texture and RAM small


def load_hdr(path, max_width=MAX_WIDTH):
    """-> float32 array [rows, cols, 3] of linear RGB, top row first, at most max_width wide."""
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

    step = max(
        1, -(-width // max_width)
    )  # shrink by an integer factor: average step x step blocks
    out = np.zeros((height // step, width // step, 3), np.float32)
    block = np.zeros((step, width, 3), np.float32)
    for y in range(height // step * step):
        rgbe, pos = _scanline(data, pos, width)
        block[y % step] = _rgbe_to_float(rgbe)
        if y % step == step - 1:
            cols = block[:, : width // step * step].reshape(
                step, width // step, step, 3
            )
            out[y // step] = cols.mean(axis=(0, 2))
    return out


def _line(data, pos):
    end = data.index(b"\n", pos)
    return data[pos:end].strip(), end + 1


def _scanline(data, pos, width):
    """One row -> uint8 array [width, 4] (r, g, b, shared exponent)."""
    head = data[pos : pos + 4]
    if not (
        8 <= width < 32768
        and head[0] == 2
        and head[1] == 2
        and (head[2] << 8 | head[3]) == width
    ):
        # flat (uncompressed) row
        row = np.frombuffer(data, np.uint8, width * 4, pos).reshape(width, 4)
        return row, pos + width * 4
    pos += 4
    row = np.empty((4, width), np.uint8)
    for ch in range(4):  # run-length encoded, one channel after another
        x = 0
        while x < width:
            count = data[pos]
            if count > 128:  # a run of one value
                count -= 128
                row[ch, x : x + count] = data[pos + 1]
                pos += 2
            else:  # literal bytes
                row[ch, x : x + count] = np.frombuffer(data, np.uint8, count, pos + 1)
                pos += 1 + count
            x += count
    return row.T, pos


def _rgbe_to_float(rgbe):
    e = rgbe[:, 3].astype(np.int32)
    scale = np.where(e > 0, np.ldexp(1.0, e - 136), 0.0).astype(
        np.float32
    )  # 2^(e-128) / 256
    return (rgbe[:, :3].astype(np.float32) + 0.5) * scale[:, None]
