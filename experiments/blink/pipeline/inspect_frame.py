"""Print what is inside one Roman L2 cal file: arrays, units, DQ flag usage, WCS sanity. Usage: python -I inspect_frame.py <file>"""
import sys, warnings, numpy as np
warnings.filterwarnings("ignore")
import asdf, roman_datamodels as rdm
from roman_datamodels import dqflags
path = sys.argv[1]
with asdf.open(path, lazy_load=True, memmap=False) as af:
    blocks = af._blocks if hasattr(af, "_blocks") else None
    try:
        comp = {b.header.get("compression", b"").decode() if isinstance(b.header.get("compression"), bytes) else str(b.header.get("compression")) for b in af._blocks.blocks}
        print("block compression:", comp)
    except Exception as e:
        print("block info n/a:", type(e).__name__)
m = rdm.open(path)
for k in ["data", "dq", "err", "var_poisson", "var_rnoise", "var_flat", "amp33", "chisq", "dumo"]:
    if hasattr(m, k):
        a = getattr(m, k); v = np.asarray(getattr(a, "value", a))
        print(f"{k:12s} {v.dtype} {v.shape} unit={getattr(a, 'unit', None)}")
d = np.asarray(getattr(m.data, "value", m.data), dtype=np.float32); e = np.asarray(getattr(m.err, "value", m.err), dtype=np.float32)
dq = np.asarray(m.dq)
print("data pct 1/50/99:", np.nanpercentile(d, [1, 50, 99]).round(4), " err median:", float(np.nanmedian(e)))
print("start", m.meta.exposure.start_time, "end", m.meta.exposure.end_time, "texp", m.meta.exposure.effective_exposure_time)
print("photometry:", {k: getattr(m.meta.photometry, k, None) for k in ("conversion_megajanskys", "pixel_area")})
cnt = {f.name: int(np.count_nonzero(dq & int(f.value))) for f in dqflags.pixel}
print("dq flags in use (pixels):", {k: v for k, v in sorted(cnt.items(), key=lambda kv: -kv[1]) if v})
print("any dq:", int(np.count_nonzero(dq)), "of", dq.size)
w = m.meta.wcs
ra, dec = w(2043.5, 2043.5); print("center sky:", float(ra), float(dec))
ra2, dec2 = w(2044.5, 2043.5); print("pixel scale x (arcsec):", float(np.hypot((ra2 - ra) * np.cos(np.radians(dec)), dec2 - dec) * 3600))
x, y = w.invert(ra, dec); print("round trip:", float(x), float(y))
