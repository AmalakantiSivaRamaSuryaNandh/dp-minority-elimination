import re
from pathlib import Path
p = Path(__file__).resolve().parent.parent / "manuscript" / "references.bib"
bib = p.read_text(encoding="utf-8-sig")
new = {
 "asiaee2026prism": "@misc{asiaee2026prism, author={Asiaee, A. and Yan, C. and Abrams, Z. B. and Malin, B. A.}, title={{PRISM}: differentially private synthetic data with structure-aware budget allocation for prediction}, howpublished={arXiv:2602.10228}, note={Preprint, not peer reviewed}, year={2026}}",
 "nnona2026cortec": "@misc{nnona2026cortec, author={Nnona, C.}, title={{CoRTeC}: a differentially private release for synthetic tabular data, decodable by any generator}, howpublished={arXiv:2611.06342}, note={Preprint, not peer reviewed}, year={2026}}",
 "tantipongpipat2021": "@article{tantipongpipat2021, author={Tantipongpipat, U. T. and Waites, C. and Boob, D. and Siva, A. A. and Cummings, R.}, title={Differentially private synthetic mixed-type data generation for unsupervised learning}, journal={Intelligent Decision Technologies}, volume={15}, number={4}, pages={779--807}, year={2021}, doi={10.3233/IDT-210195}}",
 "mironov2012": "@inproceedings{mironov2012, author={Mironov, I.}, title={On significance of the least significant bits for differential privacy}, booktitle={Proceedings of the 2012 ACM Conference on Computer and Communications Security}, pages={650--661}, year={2012}, doi={10.1145/2382196.2382264}}",
}
keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
added = [k for k in new if k not in keys]
bib = bib.rstrip() + "\n" + "\n".join(new[k] for k in added) + "\n"
p.write_text(bib, encoding="utf-8")
print("added:", added or "none")
out = []
for m in re.finditer(r"@(\w+)\{([^,\s]+),(.*?)\}\s*(?=@|\Z)", bib, re.S):
    typ, key, body = m.group(1).lower(), m.group(2), m.group(3)
    get = lambda f: (re.search(f + r"\s*=\s*\{(.*?)\}\s*(,|$)", body, re.S) or [None, ""])[1]
    venue = get("journal") or get("booktitle") or get("howpublished") or get("publisher")
    kind = "PREPRINT" if ("arxiv" in venue.lower() or typ == "misc") else "peer-reviewed or archival"
    out.append(f"{key:<22} {typ:<13} {get('year'):<5} {kind:<26} {get('title')[:70]} | {venue[:60]} | doi={get('doi')}")
txt = "\n".join(out)
(p.parent.parent / "results" / "bibliography_check.txt").write_text(txt + "\n", encoding="utf-8")
print(txt)
