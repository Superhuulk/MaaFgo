"""Generate the compact offline visual-lookalike map for F1 servant disambiguation.

Scans unique 158x158 servant_face portraits once offline and records pairs of
distinct servant IDs whose plain or masked TM_CCOEFF_NORMED correlation exceeds
conservative safety thresholds, so runtime disambiguation only checks a tiny
local competitor set on matched card patches instead of scanning all 480 servants.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for rel in ("agent", "agent/custom"):
    p = str(ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

import servant_identity as si

OUTPUT_REL = "agent/custom/servant_lookalikes.json"
PLAIN_THRESHOLD = 0.52
MASKED_THRESHOLD = 0.76
COARSE_PLAIN_FLOOR = 0.46
COARSE_MASKED_FLOOR = 0.62


def build(root: Path = ROOT) -> dict:
    base_dir = str(root / "assets/resource/base/image/servant_face")
    cn_dir = str(root / "assets/resource/cn/image/servant_face")
    catalog = si.load_servant_catalog(str(root / "agent/custom/servant_list.json"))

    mask158 = si.portrait_mask(158, 158)
    mask_bool = (mask158 > 0).reshape(-1)
    mask32 = (cv2.resize(mask158, (32, 32), interpolation=cv2.INTER_NEAREST) > 0).reshape(-1)

    sids: list[str] = []
    imgs: list[np.ndarray] = []
    p32: list[np.ndarray] = []
    m32: list[np.ndarray] = []

    for row in catalog.get("servants") or []:
        sid = str(row["id"])
        files, _ = si.collect_unique_servant_face_files(row, cn_dir, base_dir, catalog=catalog)
        tpls, _ = si.load_scaled_portraits(files, cn_dir, base_dir, 1.0, 1.0, deduplicate=True)
        for _name, img in tpls:
            if img.shape != (158, 158, 3):
                continue
            small = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
            pv = small.reshape(-1)
            pv = pv - pv.mean()
            pn = float(np.linalg.norm(pv))
            if pn > 0:
                pv = pv / pn
            mv = small.reshape(-1, 3)[mask32].reshape(-1)
            mv = mv - mv.mean()
            mn = float(np.linalg.norm(mv))
            if mn > 0:
                mv = mv / mn
            sids.append(sid)
            imgs.append(img)
            p32.append(pv)
            m32.append(mv)

    if not sids:
        return {"schema": 1, "plain_threshold": PLAIN_THRESHOLD, "masked_threshold": MASKED_THRESHOLD, "lookalikes": {}}

    sim_p = np.stack(p32) @ np.stack(p32).T
    sim_m = np.stack(m32) @ np.stack(m32).T
    cand_pairs = set()
    for i, j in np.vstack([np.argwhere(sim_p >= COARSE_PLAIN_FLOOR), np.argwhere(sim_m >= COARSE_MASKED_FLOOR)]):
        if i < j and sids[i] != sids[j]:
            cand_pairs.add((int(i), int(j)))

    exact_p: dict[int, np.ndarray] = {}
    exact_m: dict[int, np.ndarray] = {}

    def vec_p(k: int) -> np.ndarray:
        if k not in exact_p:
            v = imgs[k].astype(np.float32).reshape(-1)
            v -= v.mean()
            v /= float(np.linalg.norm(v)) or 1.0
            exact_p[k] = v
        return exact_p[k]

    def vec_m(k: int) -> np.ndarray:
        if k not in exact_m:
            v = imgs[k].astype(np.float32).reshape(-1, 3)[mask_bool].reshape(-1)
            v -= v.mean()
            v /= float(np.linalg.norm(v)) or 1.0
            exact_m[k] = v
        return exact_m[k]

    peers: dict[str, set[str]] = collections.defaultdict(set)
    for i, j in cand_pairs:
        sp = float(np.dot(vec_p(i), vec_p(j)))
        sm = float(np.dot(vec_m(i), vec_m(j)))
        if sp >= PLAIN_THRESHOLD or sm >= MASKED_THRESHOLD:
            peers[sids[i]].add(sids[j])
            peers[sids[j]].add(sids[i])

    ordered = {sid: sorted(other_ids) for sid, other_ids in sorted(peers.items())}
    return {
        "schema": 1,
        "plain_threshold": PLAIN_THRESHOLD,
        "masked_threshold": MASKED_THRESHOLD,
        "lookalikes": ordered,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify generated file matches without writing")
    args = parser.parse_args()
    document = build(ROOT)
    encoded = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
    path = ROOT / OUTPUT_REL
    if args.check:
        if not path.is_file() or path.read_text(encoding="utf-8") != encoded:
            raise SystemExit(f"Generated lookalikes differ: {OUTPUT_REL}")
        return
    path.write_text(encoded, encoding="utf-8", newline="\n")
    print(f"{OUTPUT_REL}: {len(document['lookalikes'])} servants")


if __name__ == "__main__":
    main()
