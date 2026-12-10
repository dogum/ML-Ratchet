"""Rebuild the two self-contained pages from their sources.

python pages/build_pages.py            # sandbox from the bucket summary
python pages/build_pages.py --report work/run/main/report_assets.json   # also the run 1 report
"""
import os, sys

here = os.path.dirname(os.path.abspath(__file__)); root = os.path.dirname(here)


def inject(src, token, payload, dst):
    s = open(os.path.join(here, src)).read()
    assert token in s, f"{token} missing from {src}"
    open(os.path.join(here, dst), "w").write(s.replace(token, payload.replace("</", "<\\/")))
    print("wrote", dst)


bucket = os.path.join(root, "work/bucket/bucket_page.json")
if not os.path.exists(bucket):
    bucket = os.path.join(root, "bucket/manifests/bucket_page.json")
inject("sandbox_src.html", "__BUCKET__", open(bucket).read(), "sandbox.html")
if "--report" in sys.argv:
    inject("run1_report_src.html", "__ASSETS__", open(sys.argv[sys.argv.index("--report") + 1]).read(), "run1_report.html")
