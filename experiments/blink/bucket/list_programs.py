"""Parallel, resumable listing of s3://stpubdata/roman/public/<program>/<level>/ (public HTTPS, no creds).
Writes data/listing/<program>_<level>.json per prefix so partial progress survives."""
import json, os, sys, time, urllib.parse, urllib.request, xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE = "https://stpubdata.s3.amazonaws.com/"
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
OUT = "work/bucket/listing"

def fetch_xml(url, tries=8):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                return ET.fromstring(r.read())
        except Exception as e:
            time.sleep(1.5 * (i + 1))
    raise RuntimeError("listing failed: " + url)

def list_prefix(prefix):
    token, out = None, []
    while True:
        q = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token: q["continuation-token"] = token
        root = fetch_xml(BASE + "?" + urllib.parse.urlencode(q))
        for c in root.findall("s3:Contents", NS):
            out.append([c.find("s3:Key", NS).text.rsplit("/", 1)[-1], int(c.find("s3:Size", NS).text)])
        if root.find("s3:IsTruncated", NS).text != "true":
            return out
        token = root.find("s3:NextContinuationToken", NS).text

def job(prog, level):
    path = f"{OUT}/{prog}_{level}.json"
    if os.path.exists(path):
        return prog, level, -1
    objs = list_prefix(f"roman/public/{prog}/{level}/")
    json.dump(objs, open(path, "w"))
    return prog, level, len(objs)

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    progs = sys.argv[1].split(",")
    levels = sys.argv[2].split(",") if len(sys.argv) > 2 else ["L2", "L3", "L4"]
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(job, p, l) for p in progs for l in levels]
        for f in as_completed(futs):
            p, l, n = f.result()
            print(p, l, n, flush=True)
