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


def _per_channel_unit_vector(pixels_n3: np.ndarray) -> np.ndarray:
    """Compute a per-channel zero-mean unit vector matching OpenCV TM_CCOEFF_NORMED."""
    centered = pixels_n3.astype(np.float32)
    centered = centered - centered.mean(axis=0, keepdims=True)
    flat = centered.reshape(-1)
    norm = float(np.linalg.norm(flat))
    return flat / norm if norm > 0 else flat


def build(root: Path = ROOT) -> dict:
    base_dir = str(root / "assets/resource/base/image/servant_face")
    cn_dir = str(root / "assets/resource/cn/image/servant_face")
    catalog = si.load_servant_catalog(str(root / "agent/custom/servant_list.json"))

    mask158 = si.portrait_mask(158, 158)
    mask_bool = (mask158 > 0).reshape(-1)
    mask32 = (cv2.resize(mask158, (32, 32), interpolation=cv2.INTER_NEAREST) > 0).reshape(-1)

    skill_mask158 = si.skill_portrait_mask(158, 158)
    skill_mask_bool = (skill_mask158 > 0).reshape(-1)
    skill_mask32 = (cv2.resize(skill_mask158, (32, 32), interpolation=cv2.INTER_NEAREST) > 0).reshape(-1)

    sids: list[str] = []
    imgs: list[np.ndarray] = []
    p32: list[np.ndarray] = []
    m32: list[np.ndarray] = []
    sm32: list[np.ndarray] = []

    for row in catalog.get("servants") or []:
        sid = str(row["id"])
        files, _ = si.collect_unique_servant_face_files(row, cn_dir, base_dir, catalog=catalog)
        tpls, _ = si.load_scaled_portraits(files, cn_dir, base_dir, 1.0, 1.0, deduplicate=True)
        for _name, img in tpls:
            if img.shape != (158, 158, 3):
                continue
            small = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA)
            small_n3 = small.reshape(-1, 3)
            pv = _per_channel_unit_vector(small_n3)
            mv = _per_channel_unit_vector(small_n3[mask32])
            smv = _per_channel_unit_vector(small_n3[skill_mask32])
            sids.append(sid)
            imgs.append(img)
            p32.append(pv)
            m32.append(mv)
            sm32.append(smv)

    if not sids:
        return {"schema": 1, "plain_threshold": PLAIN_THRESHOLD, "masked_threshold": MASKED_THRESHOLD, "lookalikes": {}}

    sim_p = np.stack(p32) @ np.stack(p32).T
    sim_m = np.stack(m32) @ np.stack(m32).T
    sim_sm = np.stack(sm32) @ np.stack(sm32).T
    cand_pairs = set()
    for i, j in np.vstack([
        np.argwhere(sim_p >= COARSE_PLAIN_FLOOR),
        np.argwhere(sim_m >= COARSE_MASKED_FLOOR),
        np.argwhere(sim_sm >= COARSE_MASKED_FLOOR),
    ]):
        if i < j and sids[i] != sids[j]:
            cand_pairs.add((int(i), int(j)))

    exact_p: dict[int, np.ndarray] = {}
    exact_m: dict[int, np.ndarray] = {}
    exact_sm: dict[int, np.ndarray] = {}

    def vec_p(k: int) -> np.ndarray:
        if k not in exact_p:
            exact_p[k] = _per_channel_unit_vector(imgs[k].reshape(-1, 3))
        return exact_p[k]

    def vec_m(k: int) -> np.ndarray:
        if k not in exact_m:
            exact_m[k] = _per_channel_unit_vector(imgs[k].reshape(-1, 3)[mask_bool])
        return exact_m[k]

    def vec_sm(k: int) -> np.ndarray:
        if k not in exact_sm:
            exact_sm[k] = _per_channel_unit_vector(imgs[k].reshape(-1, 3)[skill_mask_bool])
        return exact_sm[k]

    peers: dict[str, set[str]] = collections.defaultdict(set)
    for i, j in cand_pairs:
        sp = float(np.dot(vec_p(i), vec_p(j)))
        sm = float(np.dot(vec_m(i), vec_m(j)))
        ssm = float(np.dot(vec_sm(i), vec_sm(j)))
        if sp >= PLAIN_THRESHOLD or sm >= MASKED_THRESHOLD or ssm >= MASKED_THRESHOLD:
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
