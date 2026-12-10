"""Read selected arrays from a remote Roman ASDF file with HTTP range requests.

A level-2 cal file is about 215 MB, but the search needs only `data`, `dq` and `err` (about 103 MB). The YAML tree
names each array's block (`source: N`); the block index at the end of the file gives each block's offset. Each block
is fetched in one request and lz4-decompressed the way asdf frames it (4-byte big-endian chunk length, then an lz4
block that stores its own size).
"""
import re, struct, time, urllib.request
import numpy as np

UA = {"User-Agent": "blink/1 (+https://github.com/dogum/ML-Ratchet)"}


def get(url, start=None, end=None, tries=6):
    """bytes [start, end] inclusive (or a suffix when start is negative); returns (bytes, total size)"""
    hdr = dict(UA)
    if start is not None:
        hdr["Range"] = f"bytes={start}-" + ("" if end is None else str(end)) if start >= 0 else f"bytes={start}"
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=180) as r:
                body = r.read(); cr = r.headers.get("Content-Range", "")
                total = int(cr.rsplit("/", 1)[1]) if "/" in cr else len(body)
                if start is not None and start >= 0 and end is not None and len(body) != end - start + 1:
                    raise IOError(f"short read {len(body)} of {end - start + 1}")
                return body, total
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def _lz4_decompress(buf, nbytes):
    import lz4.block
    out = bytearray(nbytes); p = q = 0
    while p < len(buf):
        n = struct.unpack(">I", buf[p:p + 4])[0]; p += 4
        chunk = lz4.block.decompress(bytes(buf[p:p + n])); p += n
        out[q:q + len(chunk)] = chunk; q += len(chunk)
    if q != nbytes:
        raise IOError(f"decompressed {q} bytes, expected {nbytes}")
    return out


def read_arrays(url, names=("data", "dq", "err")):
    """{name: ndarray} for top-level arrays of the `roman` node, plus 'head' (the YAML tree text)"""
    head, total = get(url, 0, 262143)
    end = head.find(b"\n...\n")
    while end < 0:                                    # rare: trees longer than 256 KB
        more, _ = get(url, len(head), len(head) * 2 - 1); head += more; end = head.find(b"\n...\n")
    tree = head[:end].decode("utf-8", "replace")
    tail, _ = get(url, -16384)
    i = tail.rfind(b"#ASDF BLOCK INDEX")
    offsets = [int(v) for v in re.findall(rb"\n- (\d+)", tail[i:])]
    out = {"head": tree}
    for name in names:
        m = re.search(r"\n  " + name + r": !core/ndarray-[\d.]+\n    source: (\d+)\n    datatype: (\w+)\n    byteorder: (\w+)\n"
                      r"    shape: \[(\d+), (\d+)\]", tree)
        if not m:
            raise KeyError(name)
        src, dt, order, ny, nx = int(m.group(1)), m.group(2), m.group(3), int(m.group(4)), int(m.group(5))
        o = offsets[src]; nxt = offsets[src + 1] if src + 1 < len(offsets) else total
        blk, _ = get(url, o, nxt - 1)
        if blk[:4] != b"\xd3BLK":
            raise IOError("bad block magic")
        hs = struct.unpack(">H", blk[4:6])[0]
        flags, comp, alloc, used, dsize = struct.unpack(">I4sQQQ", blk[6:6 + 32])
        body = memoryview(blk)[6 + hs:6 + hs + used]
        raw = _lz4_decompress(body, dsize) if comp.rstrip(b"\x00") == b"lz4" else bytes(body)
        dtype = np.dtype(dt).newbyteorder("<" if order == "little" else ">")
        out[name] = np.frombuffer(raw, dtype=dtype).reshape(ny, nx)
    return out


def times(tree):
    """exposure start/end (ISO strings) and effective exposure time from the YAML tree"""
    blk = tree[tree.find("\n    exposure:"):]
    st = re.search(r"start_time: !time/time-[\d.]+ (\S+)", blk).group(1)
    en = re.search(r"end_time: !time/time-[\d.]+ (\S+)", blk).group(1)
    te = float(re.search(r"effective_exposure_time: ([\d.]+)", blk).group(1))
    return st, en, te
