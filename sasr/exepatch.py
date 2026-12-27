"""Patch for the unpacked Steam PC executable: show the Xbox 360 A-button prompt (instead of "ACTION BUTTON") while an XInput pad is connected.

The in-race item prompt picks its sprites from a table of four 24-byte records at 0x006F0B10 (sprite hashes: idle, normal, burst, -, -, HOLD).
A small routine placed in the unused tail of .text is run at the start of the chooser (0x00535A10).  Once a second it asks XInput whether
any of the four pads is connected (XInputGetState through the game's own import) and rewrites the table with the Xbox 360 sprites
(green A, burst, A + HOLD!) or the original ACTION BUTTON sprites.  The sprites are the ones in the retail CommonHud atlas.
Works on the *unpacked* executable (Steam DRM removed, e.g. with Steamless).
"""
import struct

HOOK = 0x535A10
HOOK_ORIG = bytes.fromhex("8b81300c0000a801")           # mov eax,[ecx+0xC30] ; test al,1
CAVE = 0x67A860
TABLE = 0x6F0B10
TABLE_ORIG = struct.pack("<6I", 0x97B2B2CC, 0x40C21883, 0x10D24EE4, 0, 0, 0x0FAB5957) * 3 + struct.pack("<6I", 0x97B2B2CC, 0x40C21883, 0x10D24EE4, 0, 0, 0)
SECTIONS = ((0x401000, 0x400), (0x6E9000, 0x2E7000))   # (virtual address, file offset) of .text / .data
TEXT_HDR = 0x1F8
CODE = bytes.fromhex("53565751ff15b4d1670089c6833de4a86700ff740f89f02b05e8a867003de8030000724f8935e8a8670031db31ff68eca8670057e8099cdaff85c07507bb01000000eb064783ff0472e43b1de4a867007421891de4a86700befca8670085db7405be5ca96700bf100b6f00b918000000fcf3a5595f5e5b8b81300c0000e934b1ebff9090ffffffff0000000000000000000000000000000000000000ccb2b2978318c240e44ed21000000000000000005759ab0fccb2b2978318c240e44ed21000000000000000005759ab0fccb2b2978318c240e44ed21000000000000000005759ab0fccb2b2978318c240e44ed2100000000000000000000000002654d5842654d584eda9d1cb00000000000000005732fa572654d5842654d584eda9d1cb00000000000000005732fa572654d5842654d584eda9d1cb00000000000000005732fa572654d5842654d584eda9d1cb000000000000000000000000")


class PatchError(Exception):
    pass


def _off(va):
    for base, fo in SECTIONS:
        if 0 <= va - base < 0x280000:
            return fo + va - base
    raise PatchError("address 0x%X is not mapped" % va)


def is_patched(buf):
    return bytes(buf[_off(CAVE):_off(CAVE) + 8]) == CODE[:8]


def patch(buf):
    buf = bytearray(buf)
    if buf[:2] != b"MZ" or len(buf) < 0x2F9000 or buf[TEXT_HDR:TEXT_HDR + 5] != b".text":
        raise PatchError("not the SASR PC executable (use the unpacked one)")
    if is_patched(buf):
        raise PatchError("already patched")
    if bytes(buf[_off(HOOK):_off(HOOK) + 8]) != HOOK_ORIG:
        raise PatchError("the item prompt code is not where expected (wrong executable version, or still packed with Steam DRM)")
    if bytes(buf[_off(TABLE):_off(TABLE) + 96]) != TABLE_ORIG:
        raise PatchError("the sprite table is not what the patch expects")
    c = _off(CAVE)
    if any(buf[c:c + len(CODE)]):
        raise PatchError("the free space at the end of .text is not empty")
    buf[c:c + len(CODE)] = CODE
    rel = CAVE - (HOOK + 5)
    buf[_off(HOOK):_off(HOOK) + 5] = b"\xE9" + struct.pack("<i", rel)
    struct.pack_into("<I", buf, TEXT_HDR + 8, 0x279A00)              # VirtualSize: map the whole raw size
    ch = struct.unpack_from("<I", buf, TEXT_HDR + 36)[0]
    struct.pack_into("<I", buf, TEXT_HDR + 36, ch | 0x80000000)      # .text writable (the routine keeps its state there)
    return bytes(buf)
