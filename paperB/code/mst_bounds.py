"""Lower-bound MST elimination probability (one-way budget not divided among marginals)."""
import csv, math
from pathlib import Path
PAPERB = Path(__file__).resolve().parents[1]
Phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))
L = math.log(1e9)
low = {}
with (PAPERB / "results" / "gaussian_extension.csv").open(encoding="utf-8", newline="") as fh:
    for r in csv.DictReader(fh):
        eps, m = float(r["epsilon"]), int(r["m_minority"])
        rho = (math.sqrt(eps + L) - math.sqrt(L)) ** 2
        low[r["dataset"], r["fraction"], r["epsilon"]] = Phi(-m / math.sqrt(3 / (2 * rho)))
smallest = {d: ("0.25" if d == "hepatitis" else "0.1") for d, _, _ in low}
vals = [v for (d, f, e), v in low.items() if f == smallest[d] and e == "1.0"]
out = {"mstElimCkdOneLow": f'{low["ckd", "0.1", "1.0"]:.2f}', "mstElimLowMin": f"{min(vals):.2f}", "mstElimLowMax": f"{max(vals):.2f}"}
(PAPERB / "tables" / "values_mst.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in out.items()) + "\n", encoding="utf-8")
print(out)
