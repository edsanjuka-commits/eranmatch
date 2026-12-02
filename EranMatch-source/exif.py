"""Copy EXIF (camera info, date, lens...) and ICC profile from the source JPEG into the exported JPEG,
without re-compressing the image. Orientation is reset to 1 because pixels are already rotated."""
import struct


def _segments(data):
    out = []
    if data[:2] != b"\xff\xd8":
        return out
    i = 2
    while i + 4 <= len(data) and data[i] == 0xFF:
        marker = data[i + 1]
        if marker in (0xDA, 0xD9):
            break
        ln = struct.unpack(">H", data[i + 2:i + 4])[0]
        out.append((marker, data[i:i + 2 + ln]))
        i += 2 + ln
    return out


def _fix_orientation(seg):
    b = bytearray(seg)
    t = 10  # FFE1 + len(2) + "Exif\0\0"(6) -> TIFF header starts here
    if len(b) < t + 8:
        return bytes(b)
    e = "<" if b[t:t + 2] == b"II" else ">"
    ifd = t + struct.unpack(e + "I", bytes(b[t + 4:t + 8]))[0]
    if ifd + 2 > len(b):
        return bytes(b)
    n = struct.unpack(e + "H", bytes(b[ifd:ifd + 2]))[0]
    for k in range(n):
        o = ifd + 2 + k * 12
        if o + 12 > len(b):
            break
        if struct.unpack(e + "H", bytes(b[o:o + 2]))[0] == 0x0112:
            b[o + 8:o + 10] = struct.pack(e + "H", 1)
    return bytes(b)


def copy_metadata(src_path, dst_path):
    """returns True when EXIF was copied"""
    try:
        if not (src_path.lower().endswith((".jpg", ".jpeg")) and dst_path.lower().endswith((".jpg", ".jpeg"))):
            return False
        src = open(src_path, "rb").read()
        keep = []
        for marker, seg in _segments(src):
            if marker == 0xE1 and seg[4:10] == b"Exif\x00\x00":
                keep.append(_fix_orientation(seg))
            elif marker == 0xE2 and seg[4:15] == b"ICC_PROFILE":
                keep.append(seg)
        if not keep:
            return False
        dst = open(dst_path, "rb").read()
        if dst[:2] != b"\xff\xd8":
            return False
        pos = 2
        if dst[2:4] == b"\xff\xe0":  # keep JFIF first
            pos = 4 + struct.unpack(">H", dst[4:6])[0]
        open(dst_path, "wb").write(dst[:pos] + b"".join(keep) + dst[pos:])
        return True
    except Exception:
        return False
