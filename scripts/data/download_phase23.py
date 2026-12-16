"""Phase 2/3 data: download + integrity check (prepared, not yet run).

Sources verified 2026-12-09 (GitHub API / HTTP HEAD / Dryad API / matminer metadata):

| key              | what                                         | size (bytes) | entries | licence |
|------------------|----------------------------------------------|--------------|---------|---------|
| bartel2019       | Bartel et al., Sci. Adv. 5, eaav0693 (2019),  | 36,379       | 576     | MIT (repo) |
|                  | TableS1.csv, GitHub CJBartel/perovskite-stability |          |         |         |
| hoip_kim2017     | Kim et al., Sci. Data 4, 170057 (2017),       | 5,030,912    | 1,346 CIFs | CC0-1.0 |
|                  | Dryad doi:10.5061/dryad.gq3rg, HOIP_cif.tar   |              |         |         |
| matbench_expt_gap| Matbench v0.1 (Zhuo et al. JPCL 2018 data),   | 37,200       | 4,604   | not stated for the file |
|                  | ml.materialsproject.org json.gz               |              |         |         |

Gotchas
* Dryad now refuses scripted downloads (API: 401 "must have current bearer
  token"; web file_stream: 403).  HOIP must be downloaded by hand in a browser
  from https://datadryad.org/dataset/doi:10.5061/dryad.gq3rg and placed at
  data/raw/hoip_kim2017/HOIP_cif.tar; this script then verifies the md5 and
  unpacks it.  Fallback (raw VASP runs, 8,076 entries, CC BY 4.0, NOT the
  curated table): NOMAD doi:10.17172/NOMAD/2017.03.15-1.
* matbench_expt_gap: keep the original row order (nested-CV folds depend on it).
  matminer's load_dataset("matbench_expt_gap") is the canonical loader and
  checks the same sha256 used here.

Usage
    python scripts/data/download_phase23.py --check          # HEAD only, no download
    python scripts/data/download_phase23.py --download all   # fetch + verify
    python scripts/data/download_phase23.py --download bartel2019
"""
import argparse
import gzip
import hashlib
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "data" / "raw"
UA = {"User-Agent": "topo-sr-data-fetch/0.1"}

DATASETS = {
    "bartel2019": dict(
        url="https://raw.githubusercontent.com/CJBartel/perovskite-stability/master/TableS1.csv",
        file="TableS1.csv", size=36379,
        git_blob_sha1="8145b442f39c2322331a5a69f571137cc5ca6a02",
        entries=576,
        columns=["ABX3", "exp_label", "is_train", "A", "B", "X", "nA", "nB", "nX",
                 "rA (Ang)", "rB (Ang)", "rX (Ang)", "t", "tau", "t_pred", "tau_pred", "tau_prob"],
        doi="10.1126/sciadv.aav0693"),
    "hoip_kim2017": dict(
        url=None,  # manual: Dryad blocks scripted downloads
        landing="https://datadryad.org/dataset/doi:10.5061/dryad.gq3rg",
        file="HOIP_cif.tar", size=5030912, md5="8cd63b3f1d0c6ebf6d6872c1b2b5c263",
        entries=1346, doi="10.1038/sdata.2017.57"),
    "matbench_expt_gap": dict(
        url="https://ml.materialsproject.org/projects/matbench_expt_gap.json.gz",
        file="matbench_expt_gap.json.gz", size=37200,
        sha256="783e7d1461eb83b00b2f2942da4b95fda5e58a0d1ae26b581c24cf8a82ca75b2",
        entries=4604, columns=["composition", "gap expt"]),
}


def head(url):
    req = urllib.request.Request(url, method="HEAD", headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.status, int(r.headers.get("Content-Length") or -1)


def fetch(url, dest):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return data


def verify(key, data):
    d = DATASETS[key]
    ok = len(data) == d["size"]
    msgs = [f"size {len(data)} (expected {d['size']})"]
    if "sha256" in d:
        h = hashlib.sha256(data).hexdigest()
        ok &= h == d["sha256"]
        msgs.append(f"sha256 {'ok' if h == d['sha256'] else 'MISMATCH ' + h}")
    if "md5" in d:
        h = hashlib.md5(data).hexdigest()
        ok &= h == d["md5"]
        msgs.append(f"md5 {'ok' if h == d['md5'] else 'MISMATCH ' + h}")
    if "git_blob_sha1" in d:
        h = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
        ok &= h == d["git_blob_sha1"]
        msgs.append(f"git blob {'ok' if h == d['git_blob_sha1'] else 'MISMATCH ' + h}")
    return ok, "; ".join(msgs)


def postprocess(key, path):
    if key == "bartel2019":
        lines = path.read_text().splitlines()
        hdr = lines[0].split(",")
        print(f"  rows={len(lines) - 1} (expected 576) header_ok={hdr == DATASETS[key]['columns']}")
    elif key == "matbench_expt_gap":
        obj = json.loads(gzip.decompress(path.read_bytes()))
        n = len(obj.get("data", []))
        print(f"  entries={n} (expected 4604) columns={obj.get('columns')}")
    elif key == "hoip_kim2017":
        out = path.parent / "cif"
        with tarfile.open(path) as tf:
            members = [m for m in tf.getmembers() if m.isfile()]
            tf.extractall(out, members=members, filter="data")
        n = sum(1 for m in members if m.name.lower().endswith(".cif"))
        print(f"  extracted {n} CIF files to {out} (expected 1346)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="HEAD the URLs only")
    ap.add_argument("--download", nargs="*", default=None)
    a = ap.parse_args()
    if a.check or a.download is None:
        for k, d in DATASETS.items():
            if d["url"] is None:
                print(f"{k:18s} manual download: {d['landing']}  ({d['size']:,} bytes, md5 {d['md5']})")
                continue
            try:
                st, n = head(d["url"])
                print(f"{k:18s} HTTP {st}, Content-Length {n:,} (expected {d['size']:,}) "
                      f"{'OK' if n == d['size'] else 'CHANGED?'}")
            except Exception as e:  # noqa: BLE001
                print(f"{k:18s} HEAD failed: {e}")
        return
    keys = list(DATASETS) if (not a.download or a.download == ["all"]) else a.download
    bad = 0
    for k in keys:
        d = DATASETS[k]
        dest = ROOT / k / d["file"]
        if d["url"] is None:
            if not dest.exists():
                print(f"{k}: download by hand from {d['landing']} and save as {dest}")
                bad += 1
                continue
            data = dest.read_bytes()
        else:
            print(f"{k}: fetching {d['url']}")
            data = fetch(d["url"], dest)
        ok, msg = verify(k, data)
        print(f"  {msg} -> {'OK' if ok else 'FAILED'}")
        if ok:
            postprocess(k, dest)
        bad += not ok
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
