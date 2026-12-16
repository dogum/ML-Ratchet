"""CAMELS v1.2 basin-mean Daymet and NLDAS forcing, read by HTTP range requests from the remote zip (resumable).

Source: Zenodo record 15529996 (the CAMELS DOI 10.5065/D6MW2F4D now resolves there; CC BY 4.0; Newman et al. 2015,
Addor et al. 2017), file basin_timeseries_v1p2_metForcing_obsFlow.zip (3.41 GB). The old NCAR GDEX URLs answer 404.
Only two folders of the zip are read, never the whole archive:
  basin_dataset_public_v1p2/basin_mean_forcing/daymet/<huc2>/<gauge>_lump_cida_forcing_leap.txt   (677 files)
  basin_dataset_public_v1p2/basin_mean_forcing/nldas/<huc2>/<gauge>_lump_nldas_forcing_leap.txt   (675 files)
about 148 + 142 MB compressed (512 + 509 MB as text). Daily 1980-01-01..2014-12-31, columns
Year Mnth Day Hr dayl(s) prcp(mm/day) srad(W/m2) swe(mm) tmax(C) tmin(C) vp(Pa); three header lines (latitude,
mean elevation m, area m2). There is no PET and no wind. Other members of the folders (3 stray Daymet files) are
skipped and listed in the manifest.

How: the zip's central directory is read first (zipfile over scripts/httpzip.HttpFile: a few range requests). The
wanted members are contiguous in the zip, so they are read in blocks of about BLOCK bytes (one range request each,
about 20 in all), each member's local header is parsed, its deflate stream is inflated and its CRC-32 checked against
the central directory before the file is written (atomically: .part, then rename).

Out (all under the data root, git-ignored):
  data/raw/camels_forcing/{daymet,nldas}/<huc2>/<file>.txt   the members as published (decompressed)
  data/raw/camels_forcing/MANIFEST.json                      source, zip size and md5 (from Zenodo), per file:
                                                             size, sha256, crc32; skipped members; hosts that failed
Restart-safe: a block whose files are all on disk with the right size and CRC is not fetched again.
The archive is untrusted data: nothing from it is executed; member names are checked against the expected pattern.

usage: python -I shared/water/data/scripts/fetch_camels_forcing.py [--sources daymet,nldas] [--dry-run]
       (or: python -I shared/water/data/build.py --only camels_forcing; not part of the default stage order)
"""
import argparse
import hashlib
import json
import os
import re
import struct
import sys
import time
import zlib

import requests

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODE = os.path.dirname(os.path.dirname(_HERE))                                      # shared/water (code)
_DATA = os.environ.get('ML_RATCHET_WATER') or _CODE                                  # data root
sys.path.insert(0, _HERE)
import httpzip  # noqa: E402  (data only: reads bytes, runs nothing)

RECORD = 'https://zenodo.org/api/records/15529996'
ZIPNAME = 'basin_timeseries_v1p2_metForcing_obsFlow.zip'
URL = f'{RECORD}/files/{ZIPNAME}/content'
ROOT = os.path.join(_DATA, 'data').replace(os.sep, '/')
OUT = f'{ROOT}/raw/camels_forcing'
PREFIX = 'basin_dataset_public_v1p2/basin_mean_forcing/'
PATTERN = {'daymet': re.compile(r'^daymet/(\d\d)/(\d{8})_lump_cida_forcing_leap\.txt$'),
           'nldas': re.compile(r'^nldas/(\d\d)/(\d{8})_lump_nldas_forcing_leap\.txt$')}
BLOCK = 16 << 20                       # bytes per range request
UA = 'mlratchet-data-rebuild/1.0 (research data rebuild)'   # generic; no personal details
STOP = (401, 403, 404, 429, 451)       # blocked, gone or throttled: stop, do not work around it


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def crc_file(p):
    c = 0
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            c = zlib.crc32(b, c)
    return c & 0xFFFFFFFF


def zenodo_meta():
    """(size, md5) of the zip as Zenodo lists it, or (None, None)."""
    try:
        r = requests.get(RECORD, headers={'User-Agent': UA, 'Accept': 'application/json'}, timeout=60)
        r.raise_for_status()
        for f in r.json().get('files', []):
            if f.get('key') == ZIPNAME:
                return f.get('size'), f.get('checksum')
    except Exception as e:
        log('  Zenodo record API:', type(e).__name__, e)
    return None, None


def central_directory():
    """[(name, header_offset, compress_size, file_size, crc, compress_type)] of the remote zip."""
    import zipfile
    hf = httpzip.HttpFile(URL)
    with zipfile.ZipFile(hf) as z:
        infos = z.infolist()
    return hf.size, [(i.filename, i.header_offset, i.compress_size, i.file_size, i.CRC, i.compress_type) for i in infos]


def select(cd, sources):
    """The wanted members, as dicts with the local path; plus the names skipped inside the two folders."""
    want, skipped = [], []
    for name, off, csize, usize, crc, ctype in cd:
        if not name.startswith(PREFIX) or name.endswith('/'):
            continue
        rel = name[len(PREFIX):]
        src = rel.split('/')[0]
        if src not in sources:
            continue
        m = PATTERN[src].match(rel)
        if not m or ctype not in (0, 8):
            skipped.append(name)
            continue
        want.append({'name': name, 'src': src, 'huc2': m.group(1), 'gauge': m.group(2), 'offset': off,
                     'csize': csize, 'usize': usize, 'crc': crc, 'ctype': ctype,
                     'path': f'{OUT}/{src}/{m.group(1)}/{os.path.basename(rel)}'})
    want.sort(key=lambda w: w['offset'])
    return want, skipped


def on_disk_ok(w):
    p = w['path']
    return os.path.exists(p) and os.path.getsize(p) == w['usize'] and crc_file(p) == w['crc']


def blocks(want):
    """Group members (sorted by offset) into contiguous byte ranges of about BLOCK bytes. The end of each range
    leaves room for the local header (30 bytes + name + extra; the extra field is not in the central directory, so
    1 KB is allowed and a short read is topped up)."""
    out, cur = [], []
    for w in want:
        if cur and (w['offset'] + w['csize'] + 1024 - cur[0]['offset'] > BLOCK):
            out.append(cur)
            cur = []
        cur.append(w)
    if cur:
        out.append(cur)
    return out


def get_range(sess, url, a, b, tries=6):
    """Bytes a..b-1 of url (one range request, retried)."""
    last = None
    for i in range(tries):
        try:
            r = sess.get(url, headers={'Range': f'bytes={a}-{b - 1}'}, timeout=(30, 600))
            if r.status_code in STOP:
                raise SystemExit(f'HTTP {r.status_code} from {url.split("/")[2]}: stopping (blocked, gone or '
                                 'throttled); record it, do not work around it')
            if r.status_code != 206:
                raise IOError(f'range not honoured: HTTP {r.status_code}')
            data = r.content
            if len(data) != b - a:
                raise IOError(f'short read {len(data)} of {b - a}')
            return data
        except SystemExit:
            raise
        except Exception as e:
            last = e
            log(f'  retry {i + 1}: bytes {a}-{b - 1}: {type(e).__name__} {e}')
            time.sleep(10 * (i + 1))
    raise IOError(f'failed bytes {a}-{b - 1}: {last}')


def extract(buf, base, w):
    """Inflate member w from buf (bytes of the zip starting at offset base); returns the file bytes."""
    o = w['offset'] - base
    sig, = struct.unpack('<I', buf[o:o + 4])
    if sig != 0x04034B50:
        raise IOError(f'no local header at {w["offset"]} for {w["name"]}')
    n, m = struct.unpack('<HH', buf[o + 26:o + 30])
    name = buf[o + 30:o + 30 + n].decode('utf-8', 'replace')
    if name != w['name']:
        raise IOError(f'local header name {name!r} differs from the central directory {w["name"]!r}')
    d0 = o + 30 + n + m
    comp = buf[d0:d0 + w['csize']]
    if len(comp) != w['csize']:
        raise IndexError('block too short')
    data = comp if w['ctype'] == 0 else zlib.decompress(comp, -15)
    if len(data) != w['usize'] or (zlib.crc32(data) & 0xFFFFFFFF) != w['crc']:
        raise IOError(f'size or CRC mismatch for {w["name"]}')
    return data


def write(w, data):
    os.makedirs(os.path.dirname(w['path']), exist_ok=True)
    part = w['path'] + '.part'
    with open(part, 'wb') as f:
        f.write(data)
    os.replace(part, w['path'])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--sources', default='daymet,nldas', help='comma-separated: daymet, nldas')
    ap.add_argument('--dry-run', action='store_true', help='read the central directory and plan; fetch nothing')
    a = ap.parse_args(argv)
    sources = [s.strip() for s in a.sources.split(',') if s.strip()]
    bad = [s for s in sources if s not in PATTERN]
    if bad:
        ap.error(f'unknown source(s) {bad}; known: {sorted(PATTERN)}')
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    zsize, zmd5 = zenodo_meta()
    try:
        size, cd = central_directory()
    except Exception as e:
        log('central directory not readable:', type(e).__name__, e)
        man = {'source': URL, 'failed': {'zenodo.org': f'{type(e).__name__}: {e}'},
               'checked': time.strftime('%Y-%m-%d %H:%M')}
        with open(f'{OUT}/MANIFEST.failed.json', 'w') as f:
            json.dump(man, f, indent=1)
        return 1
    if zsize and size != zsize:
        log(f'WARNING: the served zip has {size} bytes, Zenodo lists {zsize}')
    want, skipped = select(cd, sources)
    log(f'{ZIPNAME}: {size / 1e9:.2f} GB, {len(cd)} members; wanted {len(want)} '
        f'({sum(w["csize"] for w in want) / 1e6:.1f} MB compressed, {sum(w["usize"] for w in want) / 1e6:.1f} MB '
        f'as text); skipped {len(skipped)} other members of the folders')
    todo = [b for b in blocks(want) if not all(on_disk_ok(w) for w in b)]
    log(f'{len(todo)} of {len(blocks(want))} blocks to fetch')
    if a.dry_run:
        return 0
    sess = requests.Session()
    sess.headers['User-Agent'] = UA
    url = requests.head(URL, headers={'User-Agent': UA}, allow_redirects=True, timeout=60).url
    nbytes = 0
    for k, blk in enumerate(todo):
        a0 = blk[0]['offset']
        a1 = min(blk[-1]['offset'] + blk[-1]['csize'] + 1024, size)
        buf = get_range(sess, url, a0, a1)
        nbytes += len(buf)
        for w in blk:
            try:
                data = extract(buf, a0, w)
            except IndexError:                     # a long extra field: top up the block once
                more = get_range(sess, url, a0 + len(buf), min(a0 + len(buf) + 65536, size))
                buf += more
                nbytes += len(more)
                data = extract(buf, a0, w)
            write(w, data)
        log(f'block {k + 1}/{len(todo)}: {len(blk)} files, {len(buf) / 1e6:.1f} MB '
            f'({nbytes / 1e6:.0f} MB so far, {time.time() - t0:.0f} s)')
    files, per = {}, {}
    for w in want:
        rel = os.path.relpath(w['path'], OUT).replace(os.sep, '/')
        if not on_disk_ok(w):
            log('  missing or bad after fetch:', rel)
            continue
        files[rel] = {'size': w['usize'], 'sha256': sha256_file(w['path']), 'crc32': f'{w["crc"]:08x}',
                      'zip_member': w['name']}
        s = per.setdefault(w['src'], {'files': 0, 'bytes': 0, 'bytes_compressed': 0})
        s['files'] += 1
        s['bytes'] += w['usize']
        s['bytes_compressed'] += w['csize']
    runs = []
    if os.path.exists(f'{OUT}/MANIFEST.json'):
        try:
            with open(f'{OUT}/MANIFEST.json') as f:
                runs = json.load(f).get('runs', [])
        except Exception:
            runs = []
    runs.append({'at': time.strftime('%Y-%m-%d %H:%M'), 'blocks_fetched': len(todo), 'bytes_downloaded': nbytes,
                 'seconds': round(time.time() - t0)})
    man = {'source': {'record': RECORD, 'doi': '10.5065/D6MW2F4D (CAMELS v1.2; resolves to Zenodo 15529996)',
                      'licence': 'CC BY 4.0', 'zip': ZIPNAME, 'zip_bytes': size, 'zip_checksum_zenodo': zmd5,
                      'url': URL, 'how': 'HTTP range requests: central directory, then contiguous blocks of members'},
           'citation': 'Newman et al. 2015 (HESS 19, 209-223); Addor et al. 2017 (HESS 21, 5293-5313); '
                       'Daymet: Thornton et al.; NLDAS-2: Xia et al. 2012',
           'runs': runs, 'per_source': per, 'n_files': len(files),
           'skipped_members': skipped, 'files': dict(sorted(files.items()))}
    with open(f'{OUT}/MANIFEST.json.part', 'w') as f:
        json.dump(man, f, indent=1)
    os.replace(f'{OUT}/MANIFEST.json.part', f'{OUT}/MANIFEST.json')
    log(f'done: {len(files)} of {len(want)} files on disk; {json.dumps(per)}; {nbytes / 1e6:.0f} MB fetched in '
        f'{time.time() - t0:.0f} s')
    return 0 if len(files) == len(want) else 1


if __name__ == '__main__':
    sys.exit(main())
