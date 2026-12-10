"""AB zero points per detector and filter, from each frame's own photometry keywords (HTTP range read of the header).

Usage (from experiments/blink): python -I pipeline/zeropoints.py [--out results/zeropoints.json]

ZP is the AB magnitude of 1 DN/s: -2.5 log10(conversion_megajanskys * pixel_area * 1e6 / 3631), the conversion in
MJy/sr per DN/s and the pixel area in sr. One frame per detector and filter (F146 exposure 2, F106 and F158 exposure 1).
Run 1 and 2 used one zero point, 26.977, for every detector; the keywords spread over 26.95-27.36 in F146. The sky
checks them: in DN/s it varies 8% from detector to detector, times each detector's conversion it agrees to 1%.
"""
import argparse, json, math, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rangeio                                                     # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/zeropoints.json"); a = ap.parse_args()
base = "https://stpubdata.s3.amazonaws.com/roman/public/1083/L2/"
out = {}
for d in range(1, 19):
    det = f"wfi{d:02d}"; out[det] = {}
    for band, vis in (("F146", "r0108301001001001001_0002"), ("F106", "r0108301002001001001_0001"), ("F158", "r0108301003001001001_0001")):
        head, _ = rangeio.get(base + f"{vis}_{det}_{band.lower()}_cal.asdf", 0, 131071); tree = head.decode("utf-8", "replace")
        conv = float(re.search(r"conversion_megajanskys: ([0-9.eE+-]+)", tree).group(1)); area = float(re.search(r"pixel_area: ([0-9.eE+-]+)", tree).group(1))
        unc = re.search(r"conversion_megajanskys_uncertainty: ([0-9.eE+-]+)", tree)
        out[det][band] = dict(conv=conv, area=area, conv_unc=float(unc.group(1)) if unc else None, zp=round(-2.5 * math.log10(conv * area * 1e6 / 3631), 4))
    print(det, {b: v["zp"] for b, v in out[det].items()}, flush=True)
json.dump(out, open(a.out, "w"), indent=1)
