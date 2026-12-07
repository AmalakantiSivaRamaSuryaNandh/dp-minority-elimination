#!/usr/bin/env python
"""Pre-release checks for manuscript/paperB.tex: inputs and figures exist, each custom macro is
defined once, every citation is in references.bib, every reference has a label, no placeholders or
empty/nan macro values. Writes results/manuscript_literals.txt (prose lines with literal digits) and
prints flagged wording and every MST/PrivBayes/AIM mention for manual review."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
tex = (ROOT / "manuscript" / "paperB.tex").read_text(encoding="utf-8")
body = re.sub(r"(?<!\\)%.*", "", tex)
ok = True


def rep(name, items):
    global ok
    print(f"{'OK' if not items else 'XX'}  {name}: {items if items else 'none'}")
    ok = ok and not items


inputs = re.findall(r"\\input\{([^}]+)\}", body)
rep("missing input files", [i for i in inputs if not (ROOT / i).exists()])
figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", body)
rep("missing figures", [f for f in figs if not (ROOT / f).exists()])
vals = "".join((ROOT / i).read_text(encoding="utf-8-sig") for i in inputs if "values" in i and (ROOT / i).exists())
tables = "".join((ROOT / i).read_text(encoding="utf-8-sig") for i in inputs if "values" not in i and (ROOT / i).exists())
defs = re.findall(r"\\newcommand\{?\\([A-Za-z]+)\}?", vals)
rep("macros defined more than once", sorted({d for d in defs if defs.count(d) > 1}))
used = set(re.findall(r"\\([a-z]+[A-Z][A-Za-z]*)", body + tables))
rep("undefined custom macros", sorted(used - set(defs)))
rep("empty, nan or inf macro values", re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(?:nan|inf|-inf|)\}", vals))
bib = (ROOT / "manuscript" / "references.bib").read_text(encoding="utf-8-sig")
keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
cites = {k.strip() for grp in re.findall(r"\\cite[tp]?\{([^}]*)\}", body) for k in grp.split(",")}
rep("citations missing from references.bib", sorted(cites - keys))
labels = set(re.findall(r"\\label\{([^}]+)\}", body + tables))
refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", body))
rep("references without labels", sorted(refs - labels))
rep("placeholders", [w for w in ("TODO", "XXX", "[CHECK]", "??") if w in body + vals])
prose = re.sub(r"\$[^$]*\$", " ", body)
prose = re.sub(r"\\begin\{(equation|tabular)\}.*?\\end\{\1\}", " ", prose, flags=re.S)
prose = re.sub(r"\\(?:cite[tp]?|ref|eqref|label|input|includegraphics|url|texttt)(?:\[[^\]]*\])?\{[^}]*\}", " ", prose)
lines = [x.strip() for x in prose.splitlines() if re.search(r"\d", x) and not x.strip().startswith("\\")]
(ROOT / "results" / "manuscript_literals.txt").write_text("\n".join(lines), encoding="utf-8")
print(f"--  {len(lines)} prose lines contain literal digits: review results/manuscript_literals.txt")
flag = ["novel", "crucial", "delve", "leverage", "comprehensive", "groundbreaking", "pivotal", "notably",
        "furthermore", "moreover", "landscape", "underscore", "seamless", "paramount", "significantly"]
print("--  wording to review:", [w for w in flag if re.search(rf"\b{w}\b", body, re.I)] or "none")
print("--  lines mentioning MST, PrivBayes or AIM (related work or limitations only):")
for x in body.splitlines():
    if re.search(r"MST|PrivBayes|AIM", x):
        print("    " + x.strip()[:150])
print("ALL CHECKS PASSED" if ok else "CHECKS FAILED")
sys.exit(0 if ok else 1)
