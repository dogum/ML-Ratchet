"""Read just the ASDF/YAML header (first ~64 KB) of one detector file per exposure, via HTTP range requests,
and pull out time, pointing, filter, exposure time, program title. Output: work/bucket/exposures.csv"""
import csv, glob, json, os, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE = "https://stpubdata.s3.amazonaws.com/roman/public/"

def get_range(url, nbytes):
    for i in range(6):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes=0-{nbytes-1}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read().decode("utf-8", "replace")
        except Exception:
            time.sleep(1.5 * (i + 1))
    return ""

def block(txt, key, indent=4):
    """Return the text of a YAML block (mapping or flow mapping) at the given indent."""
    m = re.search(r"\n" + " " * indent + re.escape(key) + r":(.*)\n", txt)
    if not m:
        return ""
    start = m.start() + 1
    rest = txt[m.end():]
    if "{" in m.group(1):  # flow mapping, may span lines
        depth, out = 0, ""
        for ch in txt[start:]:
            out += ch
            depth += ch == "{"
            depth -= ch == "}"
            if depth == 0 and "{" in out:
                return out
        return out
    lines = []
    for ln in rest.split("\n"):
        if ln.strip() and (len(ln) - len(ln.lstrip(" "))) <= indent:
            break
        lines.append(ln)
    return m.group(0) + "\n".join(lines)

def val(b, key):
    m = re.search(r"(?<![a-z_])" + re.escape(key) + r":\s*(?:!\S+\s*)?('([^']*)'|\"([^\"]*)\"|[^,\n}]+)", b)
    if not m:
        return ""
    return (m.group(2) or m.group(3) or m.group(1)).strip()

def parse(txt):
    e, p, prog, ins, vis, eph = (block(txt, k) for k in ("exposure", "pointing", "program", "instrument", "visit", "ephemeris"))
    return {
        "start": val(e, "start_time"), "end": val(e, "end_time"),
        "texp": val(e, "effective_exposure_time"), "ma": val(e, "ma_table_name"), "etype": val(e, "type"),
        "ra": val(p, "target_ra"), "dec": val(p, "target_dec"), "pa": val(p, "pa_aperture"),
        "filter": val(ins, "optical_element"), "title": val(prog, "title"), "category": val(prog, "category"),
        "visit_type": val(vis, "type"), "nexp_visit": val(vis, "nexposures"), "dither": val(vis, "primary_name"),
        "eph_x": val(eph, "spatial_x"), "eph_y": val(eph, "spatial_y"), "eph_z": val(eph, "spatial_z"),
    }

def one(prog, expname, fname):
    url = f"{BASE}{prog}/L2/{fname}"
    txt = get_range(url, 65536)
    row = parse(txt)
    if not row["ra"] or not row["start"]:
        txt = get_range(url, 262144)
        row = parse(txt)
    row.update({"program": prog, "exposure": expname, "file": fname})
    return row

if __name__ == "__main__":
    todo = []
    for f in sorted(glob.glob("work/bucket/listing/*_L2.json")):
        prog = os.path.basename(f).split("_")[0]
        cal = sorted(o[0] for o in json.load(open(f)) if o[0].endswith("_cal.asdf"))
        seen = {}
        for name in cal:  # one detector file per exposure (lowest-numbered detector present)
            exp = re.sub(r"_wfi\d\d_.*", "", name)
            seen.setdefault(exp, name)
        todo += [(prog, e, n) for e, n in seen.items()]
    out = "work/bucket/exposures.csv"
    done = set()
    if os.path.exists(out):
        done = {r["exposure"] for r in csv.DictReader(open(out))}
    todo = [t for t in todo if t[1] not in done]
    print("to fetch:", len(todo), flush=True)
    fields = ["program", "exposure", "file", "start", "end", "texp", "ma", "etype", "filter", "ra", "dec", "pa",
              "title", "category", "visit_type", "nexp_visit", "dither", "eph_x", "eph_y", "eph_z"]
    newfile = not os.path.exists(out)
    with open(out, "a", newline="") as fh, ThreadPoolExecutor(max_workers=10) as ex:
        w = csv.DictWriter(fh, fieldnames=fields)
        if newfile: w.writeheader()
        for i, fut in enumerate(as_completed([ex.submit(one, *t) for t in todo])):
            w.writerow(fut.result())
            if i % 200 == 0:
                fh.flush(); print(i, flush=True)
