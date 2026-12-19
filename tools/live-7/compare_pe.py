"""Compare x64 MSVC builds in memory, ignoring only PE timestamp fields."""
import argparse
from pathlib import Path
import struct

FILES = ("tela.exe", "tela-live7.exe", "tela-live7-anchor.exe", "tela-live7-split.exe", "h3.dll")


def without_timestamps(path):
    data = bytearray(path.read_bytes())

    def read(fmt, pos):
        return struct.unpack_from("<" + fmt, data, pos)

    pe, = read("I", 60)
    signature, machine, count = read("4sHH", pe)
    opt = pe + 24
    if signature != b"PE\0\0" or machine != 0x8664 or read("H", opt) != (0x20B,):
        raise ValueError(f"expected x64 PE32+ in {path}")
    size, = read("H", pe + 20)
    sections = opt + size
    fields = [pe + 8]
    for index, stride in ((0, 40), (6, 28)):  # Export directory and debug records
        rva, length = read("II", opt + 112 + 8 * index)
        if not rva:
            continue
        if length < stride or (index == 6 and length % stride):
            raise ValueError(f"invalid directory {index} in {path}")
        for i in range(count):
            start, raw_size, offset = read("III", sections + 40 * i + 12)
            if start <= rva and rva + length <= start + raw_size:
                base = offset + rva - start
                entries = 1 if index == 0 else length // stride
                fields.extend(base + j * stride + 4 for j in range(entries))
                break
        else:
            raise ValueError(f"unmapped directory {index} in {path}")
    for pos in fields:
        struct.pack_into("<I", data, pos, 0)
    return fields, data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("rebuilt", type=Path)
    args = parser.parse_args()
    failed = False
    for name in FILES:
        a = without_timestamps(args.original / name)
        b = without_timestamps(args.rebuilt / name)
        print(name, "OK" if a == b else "DIFFERENT", "timestamp offsets", a[0])
        failed |= a != b
    raise SystemExit(int(failed))
