import re
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
body = re.sub(r"(?<!\\)%.*", "", (ROOT / "manuscript" / "paperB.tex").read_text(encoding="utf-8"))
arts = re.findall(r"\\input\{([^}]+)\}", body) + re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", body)
code = {p.name: p.read_text(encoding="utf-8", errors="ignore") for p in (ROOT / "code").glob("*.py")}
rows, bad = [], 0
for a in arts:
    name, stem = Path(a).name, Path(a).stem
    pre = stem.rsplit("_", 1)[0]
    writers = sorted(n for n, s in code.items() if name in s or stem in s or (len(pre) > 8 and pre in s))
    ok = (ROOT / a).exists()
    bad += (not ok) or (not writers)
    rows.append(f"| `{a}` | {'yes' if ok else 'NO'} | {', '.join(writers) or 'NOT FOUND'} |")
txt = "# Traceability of manuscript artefacts\n\nEach table, value file and figure used by `manuscript/paperB.tex`, whether it exists, and the scripts that name it.\n\n| Artefact | Exists | Scripts |\n|---|---|---|\n" + "\n".join(rows) + "\n"
(ROOT / "TRACEABILITY.md").write_text(txt, encoding="utf-8")
print(txt)
print(f"artefacts missing a file or a generating script: {bad}")
