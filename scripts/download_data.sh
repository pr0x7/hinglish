#!/usr/bin/env bash
# Fetch the three official Task A files and record their provenance.
# Usage: scripts/download_data.sh [DEST_DIR]
set -euo pipefail

DEST="${1:-$(cd "$(dirname "$0")/.." && pwd)/data/raw}"
REPO="LCS2-IIITD/EDiReF-SemEval2024"
REF="b28a3673b2561ffc7d5b11149266bf8b63cba5ab"
BASE="https://raw.githubusercontent.com/${REPO}/${REF}/Data/Task%20A"

mkdir -p "$DEST"

echo "source: ${REPO}@${REF}"
REVISION="$REF"
echo "revision: ${REVISION:-unknown}"

for split in train val test; do
  file="MaSaC_${split}_erc.json"
  curl -fsSL -o "${DEST}/${file}" "${BASE}/${file}"
  echo "fetched ${file}"
done

python3 - "$DEST" "$REPO" "$REF" "${REVISION:-}" <<'PY'
import hashlib, json, pathlib, sys
from datetime import datetime, timezone

dest, repo, ref, revision = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
files = {}
for split in ("train", "val", "test"):
    path = dest / f"MaSaC_{split}_erc.json"
    files[split] = {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "url": f"https://raw.githubusercontent.com/{repo}/{ref}/Data/Task%20A/{path.name}",
    }
manifest = {
    "repo": f"https://github.com/{repo}",
    "ref": ref,
    "revision": revision or None,
    "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "files": files,
}
(dest / "SOURCES.json").write_text(json.dumps(manifest, indent=2) + "\n")
for split, info in files.items():
    print(f"{split:5s} {info['bytes']:>8} bytes  {info['sha256']}")
PY
