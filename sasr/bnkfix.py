"""Re-time a Wwise music track inside a .bnk after its .wem was replaced by a longer / shorter one.

A music track source entry in the bank's HIRC section stores, right after the source id:
    fPlayAt, fBeginTrimOffset, fEndTrimOffset, fSrcDuration      (four doubles, milliseconds)
and the music segment that owns the track stores its own duration (and the exit cue marker) as a double too.  If these
still describe the old audio the game loops the segment at the old length ("plays only part of the song, then
jumps back to the start").  This rewrites them in place (the bank keeps its size, so repacking works as before).
"""
import struct


class BnkError(Exception):
    pass


def _find_sources(buf, sid):
    """[(offset of fPlayAt, endianness)] for every  sourceID + 4 plausible doubles  in the bank."""
    out = []
    for e in (">", "<"):
        key = struct.pack(e + "I", sid)
        i = -1
        while True:
            i = buf.find(key, i + 1)
            if i < 0:
                break
            o = i + 4
            if o + 32 > len(buf):
                continue
            play, begin, end, dur = struct.unpack_from(e + "4d", buf, o)
            if not all(abs(v) < 1e8 for v in (play, begin, end, dur)) or dur < 1.0:
                continue
            if abs(begin) > dur or end > 1e-6 or -end > dur:
                continue
            out.append((o, e))
    return out


def retime(buf, source_id, new_ms, keep_trims=False):
    """Returns (new bytes, report lines).  new_ms = length of the new audio in milliseconds."""
    data = bytearray(buf)
    found = _find_sources(buf, source_id)
    if not found:
        raise BnkError("no music track source with id %d (0x%08X) found in this bank" % (source_id, source_id))
    report = []
    olds = []
    for o, e in found:
        play, begin, end, dur = struct.unpack_from(e + "4d", buf, o)
        old_len = dur + end - begin
        if keep_trims:
            nplay, nbegin, nend = play, begin, end
        else:
            nplay = nbegin = nend = 0.0
        new_len = new_ms + nend - nbegin
        struct.pack_into(e + "4d", data, o, nplay, nbegin, nend, float(new_ms))
        olds.append((old_len, new_len, e))
        report.append("track source at 0x%X: length %.3f ms -> %.3f ms (play at %.3f, begin trim %.3f, end trim %.3f -> %.3f / %.3f / %.3f)"
                      % (o, dur, new_ms, play, begin, end, nplay, nbegin, nend))
    # segment duration / exit cue doubles that equal the old clip length (found by their leading bytes, then checked)
    n = 0
    done = set()
    for old_len, new_len, e in olds:
        if old_len < 100:
            continue
        lead = struct.pack(e + "d", old_len)
        lead = lead[:4] if e == ">" else lead[4:]
        i = -1
        while True:
            i = buf.find(lead, i + 1)
            if i < 0:
                break
            o = i if e == ">" else i - 4
            if o < 0 or o + 8 > len(buf) or o in done:
                continue
            v = struct.unpack_from(e + "d", buf, o)[0]
            if v == v and abs(v - old_len) < 1e-3:
                struct.pack_into(e + "d", data, o, new_len)
                done.add(o)
                n += 1
    report.append("segment length / marker values updated: %d" % n)
    if n == 0:
        report.append("warning: no segment duration found - the music segment may be in another bank")
    return bytes(data), report
