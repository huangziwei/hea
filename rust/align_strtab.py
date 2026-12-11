"""Align a Mach-O dylib's string table to 8 bytes, in place, and re-sign it.

macOS 27's dyld refuses a library linked against the 27 SDK whose LINKEDIT
string table starts off an 8-byte boundary ("mis-aligned LINKEDIT string
pool"). The 27 SDK's linker puts the string table straight after the indirect
symbol table, whose entries are 4 bytes, so the table starts 4 bytes off
whenever the library imports an odd number of symbols. This moves the table up
to the boundary inside the padding the linker leaves before the code
signature, updates ``LC_SYMTAB``'s ``stroff``, and re-signs ad hoc, since the
moved bytes change the page hashes. A library already aligned is left alone.

Usage: python align_strtab.py LIB.so
"""

import struct
import subprocess
import sys

MH_MAGIC_64 = 0xFEEDFACF
LC_SYMTAB = 0x2
LC_SEGMENT_64 = 0x19
LC_CODE_SIGNATURE = 0x1D


def align(path):
    with open(path, "rb") as f:
        buf = bytearray(f.read())
    magic, _, _, _, ncmds, _, _, _ = struct.unpack_from("<IiiIIIII", buf, 0)
    if magic != MH_MAGIC_64:
        return False
    off = 32
    symtab = sig = linkedit = None
    for _ in range(ncmds):
        cmd, cmdsize = struct.unpack_from("<II", buf, off)
        if cmd == LC_SYMTAB:
            symtab = off
        elif cmd == LC_CODE_SIGNATURE:
            sig = struct.unpack_from("<II", buf, off + 8)[0]
        elif (
            cmd == LC_SEGMENT_64
            and buf[off + 8 : off + 24].rstrip(b"\0") == b"__LINKEDIT"
        ):
            fileoff, filesize = struct.unpack_from("<QQ", buf, off + 40)
            linkedit = fileoff + filesize
        off += cmdsize
    if symtab is None:
        return False
    stroff, strsize = struct.unpack_from("<II", buf, symtab + 16)
    pad = -stroff % 8
    if pad == 0:
        return False
    end = sig if sig is not None else linkedit
    if (
        end is None
        or stroff + strsize + pad > end
        or any(buf[stroff + strsize : stroff + strsize + pad])
    ):
        raise SystemExit(
            f"{path}: no zero padding after the string table to align it into"
        )
    buf[stroff + pad : stroff + strsize + pad] = buf[stroff : stroff + strsize]
    buf[stroff : stroff + pad] = bytes(pad)
    struct.pack_into("<I", buf, symtab + 16, stroff + pad)
    with open(path, "wb") as f:
        f.write(buf)
    subprocess.run(["codesign", "--force", "--sign", "-", path], check=True)
    return True


if __name__ == "__main__":
    for p in sys.argv[1:]:
        if align(p):
            print(f"aligned the string table of {p}")
