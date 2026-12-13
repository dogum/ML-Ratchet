"""Build the roadmap page and ROADMAP.md from one source, pages/roadmap/roadmap.json.

Usage (from experiments/blink): python3 pages/roadmap/build.py

Writes pages/roadmap/index.html (roadmap_src.html with the data in place of __DATA__) and ROADMAP.md. Edit the JSON,
not the outputs.
"""
import json, os

here = os.path.dirname(os.path.abspath(__file__)); root = os.path.normpath(os.path.join(here, "..", ".."))
D = json.load(open(f"{here}/roadmap.json"))
STATE = {"complete": "complete", "ready": "ready", "next": "next", "idea": "idea", "needs data": "needs data", "long shot": "long shot"}

src = open(f"{here}/roadmap_src.html").read()
assert "__DATA__" in src
page = {k: v for k, v in D.items() if k != "page_url"}          # the page never needs its own address
html = src.replace("__DATA__", json.dumps(page, ensure_ascii=False).replace("</", "<\\/"))
open(f"{here}/index.html", "w").write(html)

md = [f"# {D['title']}", "",
      f"As of {D['asof']}. [Open the star chart](pages/roadmap/index.html). "
      "Generated from `pages/roadmap/roadmap.json` by `pages/roadmap/build.py`.", "", D["lede"], "", "## Where it stands", ""]
md += [f"- **{n['n']}** {n['t']}" for n in D["numbers"]]
md += ["", "## On the branch", ""] + [f"- **{b['t']}**: {b['d']}" for b in D["built"]]
md += ["", "## Fixed along the way", ""] + [f"- **{f['t']}.** {f['d']}" for f in D["fixed"]]
md += ["", "## Every road, nearest first", ""]
for r in D["rings"]:
    md += [f"### {r['name']}, {r['where']} ({r['span']})", ""]
    for q in [q for q in D["quests"] if q["ring"] == r["id"]]:
        method, result = ("Method", "Result") if q["state"] == "complete" else ("First step", "Done when")
        md += [f"**{q['title']}** · {STATE[q['state']]} · {q['where']}", "", q["why"], "",
               f"- {method}: {q['first']}", f"- {result}: {q['done']}", ""]
md += ["## Rules that come along", ""] + [f"{i}. {t}" for i, t in enumerate(D["rules"], 1)]
md += ["", "## Pages", "",
       "- Run 3 field review: https://claude.ai/artifact/2SMnmcgFzWZpWb3sFR7BbL (also opens from disk: pages/review/index.html)",
       "- How Blink works: https://claude.ai/artifact/JfYHyTQACm2u4RDY2JuZqJ",
       "- The whole field: https://claude.ai/artifact/UWMnZsDBUFRfvk2jNYSC3d",
       "- Run 1 report: https://claude.ai/artifact/Sh422Rc9xgvGr6FpVdZR5c",
       "- Teaching sandbox: https://claude.ai/artifact/ESpFEPFCMvTb9Qbw7E1df9", ""]
open(f"{root}/ROADMAP.md", "w").write("\n".join(md))
print(f"wrote {here}/index.html ({len(html) // 1024} KB) and {root}/ROADMAP.md ({len(md)} lines)")
