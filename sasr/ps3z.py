"""PS3 .zif / .zig container compression (Sumo): paged raw-deflate chunks.

Layout (all big-endian):
  The file is a series of 0x80000-byte pages, each padded with zeros.
  Page 0 : u32 total uncompressed size, u32 n, n x u32 entries, then n chunk bodies
  Page k : u32 n, n x u32 entries, then n chunk bodies
  entry  : bit 31 set = raw-deflate compressed (no zlib header), clear = stored; low 31 bits = body size
  Each chunk covers 0x10000 uncompressed bytes (the last one may be shorter).
  Chunks are packed greedily: a new page starts when the next chunk would not fit.
"""
import struct
import zlib

PAGE = 0x80000
CHUNK = 0x10000


class Ps3zError(Exception):
    pass


def decompress(buf):
    """Return the uncompressed data of a PS3 .zif/.zig file."""
    if len(buf) < 8:
        raise Ps3zError("file too small")
    total = struct.unpack(">I", buf[:4])[0]
    out = []
    got = 0
    pos = 0
    first = True
    while got < total:
        if pos >= len(buf):
            raise Ps3zError("file ends before %d bytes were produced (got %d)" % (total, got))
        p = pos + (4 if first else 0)
        n = struct.unpack(">I", buf[p:p + 4])[0]
        if n == 0 or n > PAGE // 4:
            raise Ps3zError("bad chunk count %d at page 0x%x" % (n, pos))
        entries = struct.unpack(">%dI" % n, buf[p + 4:p + 4 + 4 * n])
        q = p + 4 + 4 * n
        for e in entries:
            size = e & 0x7FFFFFFF
            body = buf[q:q + size]
            if len(body) != size:
                raise Ps3zError("chunk runs past end of file")
            q += size
            if e >> 31:
                try:
                    raw = zlib.decompress(body, -15)
                except zlib.error as ex:
                    raise Ps3zError("bad deflate data in page 0x%x: %s" % (pos, ex))
            else:
                raw = body
            out.append(raw)
            got += len(raw)
        pos += PAGE
        first = False
    data = b"".join(out)
    if len(data) != total:
        raise Ps3zError("size mismatch: header says %d, decoded %d" % (total, len(data)))
    return data


def compress(data, level=9):
    """Compress data into the PS3 paged format (reproduces the original files byte-for-byte)."""
    chunks = []
    for o in range(0, len(data), CHUNK):
        raw = data[o:o + CHUNK]
        co = zlib.compressobj(level, zlib.DEFLATED, -15, 8)
        comp = co.compress(raw) + co.flush()
        if len(comp) < len(raw):
            chunks.append((0x80000000 | len(comp), comp))
        else:
            chunks.append((len(raw), raw))
    pages = []
    i = 0
    first = True
    while i < len(chunks):
        head = 8 if first else 4
        used = head
        page = []
        while i < len(chunks):
            e, body = chunks[i]
            need = 4 + len(body)
            if page and used + need > PAGE:
                break
            if used + need > PAGE:
                raise Ps3zError("a single chunk does not fit in a page")
            page.append(chunks[i])
            used += need
            i += 1
        buf = bytearray()
        if first:
            buf += struct.pack(">I", len(data))
        buf += struct.pack(">I", len(page))
        buf += b"".join(struct.pack(">I", e) for e, _ in page)
        buf += b"".join(b for _, b in page)
        buf += b"\0" * (PAGE - len(buf))
        pages.append(bytes(buf))
        first = False
    return b"".join(pages)


def with_length_prefix(data):
    """The 'decompressed .zif/.zig' form used by the Xbox 360 files: u32 length + data."""
    return struct.pack(">I", len(data)) + data


def strip_length_prefix(buf):
    if len(buf) >= 4 and struct.unpack(">I", buf[:4])[0] == len(buf) - 4:
        return buf[4:]
    return buf
