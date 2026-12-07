"""Download the five UCI datasets used in Paper B and verify their SHA-256 checksums."""
import hashlib, io, urllib.request, zipfile
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
SETS = {
    "heart_disease": ("https://archive.ics.uci.edu/static/public/45/heart+disease.zip", "processed.cleveland.data",
                      "a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8"),
    "heart_failure": ("https://archive.ics.uci.edu/static/public/519/heart+failure+clinical+records.zip",
                      "heart_failure_clinical_records_dataset.csv", "9c73cea7468ff5d517801ec050fe9993dda5912fce4b56f296f8df3b38dd75912"),
    "ilpd": ("https://archive.ics.uci.edu/static/public/225/ilpd+indian+liver+patient+dataset.zip",
             "Indian Liver Patient Dataset (ILPD).csv", "84feac16488de5cf89bd22bd802c77f25841fe93e9ddd32355683e94d46c3425"),
    "hepatitis": ("https://archive.ics.uci.edu/static/public/46/hepatitis.zip", "hepatitis.data",
                  "9971f9d18abb4fc9dd6749eefb0f864b36fa7bdd59f54188c0b148a5c28214bc"),
    "cervical_cancer": ("https://archive.ics.uci.edu/static/public/383/cervical+cancer+risk+factors.zip",
                        "risk_factors_cervical_cancer.csv", "8df193ad5c9ff4288fb4c401eef70dcd2cbda404ce7f82ac74c68cfc960ab063"),
}
for name, (url, fname, sha) in SETS.items():
    dest = RAW / name
    dest.mkdir(parents=True, exist_ok=True)
    zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url, timeout=120).read())).extractall(dest)
    got = hashlib.sha256((dest / fname).read_bytes()).hexdigest()
    print(("OK       " if got == sha else "MISMATCH ") + f"{name}/{fname}")
