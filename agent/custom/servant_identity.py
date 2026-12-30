# -*- coding: utf-8 -*-
"""Shared servant identity, catalog, template loading, and portrait matching helpers.

Used by ordinary servant enhancement (servant_up_action), expball (expball_action),
and the isolated F1 active-skill servant selection validator (skill_select_action).
Contains no game actions, clicks, or resource-consumption logic.
"""
from dataclasses import dataclass
import hashlib
import json
import os
import re
import unicodedata

import cv2
import numpy as np

from battle.data.support_forms import OLGA_ID

BASE_W, BASE_H = 1280, 720
SERVANT_FACE_DIR = "servant_face"
DEFAULT_SERVANT_LIST_ROI = (60, 171, 935, 549)
DEFAULT_FACE_THRESHOLD = 0.55
DEFAULT_MASKED_FACE_THRESHOLD = 0.815

# 职介内部键 -> 强化筛选职介模板中文名。
CLASS_TEMPLATE_MAP = {
    "saber": "剑士",
    "archer": "弓兵",
    "lancer": "枪兵",
    "rider": "骑兵",
    "caster": "魔术师",
    "assassin": "暗杀者",
    "berserker": "狂战士",
    "ruler": "裁定者",
    "avenger": "复仇者",
    "moonCancer": "月之癌",
    "alterEgo": "他人格",
    "foreigner": "降临者",
    "pretender": "伪装者",
    "shielder": "盾兵",
    "beast": "兽",
    "unBeast": "兽",
}

# 只允许目录中的符号缺失或变体，保留称号、前缀和组合从者双方的名字。
_NAME_DOT = r"[·・･•.． 　]?"
_NAME_SYMBOLS = {
    "·": _NAME_DOT, "・": _NAME_DOT, ".": _NAME_DOT, "　": r"[ 　]?",
    "－": r"[－—–−ー-]?", "＆": r"[＆&]?", "／": r"[／/]?", "＝": r"[＝=]?", "：": r"[：:]?",
    "〔": r"[〔【（(\[]?", "〕": r"[〕】）)\]]?", "“": r'[“"]?', "”": r'[”"]?',
}

_FACE_FILENAME_RE = re.compile(r"^f_(\d+)\d{3}d?\.png$")


@dataclass(frozen=True)
class PortraitCandidate:
    """Single clustered portrait match on one frame."""
    score: float
    x: int
    y: int
    template: str
    masked: bool


@dataclass(frozen=True)
class PortraitSearchResult:
    """All clustered portrait matches above threshold plus runner-up score."""
    candidates: tuple[PortraitCandidate, ...]
    best_score: float
    best_template: str
    runner_up_score: float
    ambiguous_similarity: bool

    @property
    def best(self):
        return self.candidates[0] if self.candidates else None


def servant_name_pattern(name):
    """Build a strict full-string regex tolerating OCR punctuation variants."""
    def part(char):
        if "Ａ" <= char <= "Ｚ":
            return f"[{char}{unicodedata.normalize('NFKC', char)}]"
        return _NAME_SYMBOLS.get(char, re.escape(char))

    return "^" + "".join(part(char) for char in name) + "$"


def servant_name_patterns(servant, *, include_card_name=False):
    """Return exact-match regexes for verifying a servant's identity."""
    if str(servant.get("id", "")) == str(OLGA_ID):
        # 仅奥尔加玛丽按各阶段共有的完整名字确认，允许 U 前缀或第三阶段姓氏残缺。
        return [r"^.*奥尔加玛丽.*$", r"^.*オルガマリー.*$"]
    patterns = [
        servant_name_pattern(name)
        for name in (servant.get("name"), servant.get("name_jp"))
        if name
    ]
    card_name = servant.get("card_name") if include_card_name else None
    if card_name:
        patterns.append(servant_name_pattern(card_name))
    return patterns


def norm_img(img):
    """Convert screenshot buffers to an independent contiguous BGR uint8 array."""
    if img is None:
        return None
    if hasattr(img, "to_numpy"):
        img = img.to_numpy()
    elif not isinstance(img, np.ndarray):
        try:
            from PIL import Image
            if isinstance(img, Image.Image):
                img = np.array(img)
        except Exception:
            pass
    arr = np.asarray(img)
    if arr is None or arr.size == 0:
        return None
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3:
        if arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.shape[2] != 3:
            return None
    else:
        return None
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    return arr.copy()


def read_tpl(path):
    """Decode an image file supporting non-ASCII Windows paths."""
    if not path or not os.path.isfile(path):
        return None
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def default_servant_list_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "servant_list.json")


def default_lookalikes_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "servant_lookalikes.json")


def load_servant_catalog(path=None):
    """Load the upstream servant_list.json catalog."""
    target = path or default_servant_list_path()
    with open(target, encoding="utf-8") as f:
        return json.load(f)


def load_servant_lookalikes(path=None):
    """Load and validate the precomputed visual lookalike map (servant_id -> [peer_ids]).

    Raises FileNotFoundError or ValueError when the index is missing, unreadable, or malformed.
    A valid index where a servant has no peers simply omits that servant ID.
    """
    target = path or default_lookalikes_path()
    if not os.path.isfile(target):
        raise FileNotFoundError(
            f"缺少近似头像索引文件: {target}（请运行 tools/generate_servant_lookalikes.py 生成）"
        )
    try:
        with open(target, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"近似头像索引文件无法解析: {target} ({exc})"
        ) from exc
    if (
        not isinstance(data, dict)
        or data.get("schema") != 1
        or not isinstance(data.get("lookalikes"), dict)
        or not data["lookalikes"]
    ):
        raise ValueError(
            f"近似头像索引结构无效或为空: {target}（请运行 tools/generate_servant_lookalikes.py --check 校验）"
        )
    lookalikes = data["lookalikes"]
    for sid, peers in lookalikes.items():
        if not isinstance(sid, str) or not sid.isdigit() or not isinstance(peers, list):
            raise ValueError(f"近似头像索引条目格式非法: {target} (key={sid!r})")
        if not all(isinstance(p, str) and p.isdigit() for p in peers):
            raise ValueError(f"近似头像索引竞争列表格式非法: {target} (key={sid!r})")
    return lookalikes


def resolve_servant(servant_id, *, catalog=None, path=None):
    """Resolve a servant strictly by internal ID (exact id first, then aliases).

    Never matches by display name or collection_no.
    """
    sid = str(servant_id or "").strip()
    if not sid:
        return None
    data = catalog if catalog is not None else load_servant_catalog(path)
    servants = data.get("servants") or []
    for servant in servants:
        if str(servant.get("id", "")) == sid:
            return servant
    for servant in servants:
        if sid in [str(a) for a in (servant.get("aliases") or [])]:
            return servant
    return None


def resolve_resource_subdir(layer, subdir, root_dir=None):
    """Find assets/resource/<layer>/image/<subdir> (dev) or resource/<layer>/image/<subdir> (packaged)."""
    root = root_dir or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    for candidate in (
        os.path.join(root, "assets", "resource", layer, "image", subdir),
        os.path.join(root, "resource", layer, "image", subdir),
    ):
        if os.path.isdir(candidate):
            return candidate
    return None


def resolve_face_path(name, primary_dir, base_dir=None):
    """Resolve a servant_face/<file> path preferring regional override over base."""
    filename = name.split("/", 1)[1] if name.startswith(f"{SERVANT_FACE_DIR}/") else name
    if primary_dir:
        candidate = os.path.join(primary_dir, filename)
        if os.path.isfile(candidate):
            return candidate
    if base_dir and base_dir != primary_dir:
        candidate = os.path.join(base_dir, filename)
        if os.path.isfile(candidate):
            return candidate
    return None


def collect_servant_face_files(servant, primary_dir, base_dir=None):
    """Collect face template relative paths ONLY for the target servant.

    Uses declared images plus a prefix scan on the face directory (supporting
    all ascension stages, costumes 00-99, special forms, and 'd' variants)
    without decoding or scanning unrelated servants' images.
    """
    sid = str(servant.get("id", "")).strip()
    prefixes = {
        identity[:-2] if len(identity) > 2 else identity
        for identity in (sid, *(str(a) for a in (servant.get("aliases") or [])))
        if identity
    }
    declared = [f"{SERVANT_FACE_DIR}/{name}" for name in (servant.get("images") or [])]
    discovered = []
    seen_dirs = set()
    for directory in (primary_dir, base_dir):
        if not directory or directory in seen_dirs or not os.path.isdir(directory):
            continue
        seen_dirs.add(directory)
        for filename in sorted(os.listdir(directory)):
            if not filename.endswith(".png") or not filename.startswith("f_"):
                continue
            match = _FACE_FILENAME_RE.match(filename)
            if match and match.group(1) in prefixes:
                discovered.append(f"{SERVANT_FACE_DIR}/{filename}")
    ordered = list(dict.fromkeys([*declared, *discovered]))
    return [rel for rel in ordered if resolve_face_path(rel, primary_dir, base_dir) is not None]


def _norm_compare_name(value):
    return re.sub(r"[\s·・･•.．\[\]【】〔〕()（）\-－—–−ー]", "", unicodedata.normalize("NFKC", str(value or ""))).lower()


def find_same_name_servants(servant, catalog):
    """Return other catalog entries sharing the same normalized CN/JP/card name."""
    sid = str(servant.get("id", "")).strip()
    names = {
        _norm_compare_name(n)
        for n in (servant.get("name"), servant.get("name_jp"), servant.get("card_name"))
        if n
    }
    peers = []
    for other in (catalog or {}).get("servants") or []:
        oid = str(other.get("id", "")).strip()
        if not oid or oid == sid:
            continue
        other_names = {
            _norm_compare_name(n)
            for n in (other.get("name"), other.get("name_jp"), other.get("card_name"))
            if n
        }
        if names & other_names:
            peers.append(other)
    return peers


def find_confusable_servants(servant, catalog, *, lookalikes=None):
    """Return the small subset of other catalog entries confusable with servant.

    Includes servants sharing the same normalized CN/JP name, colliding aliases,
    shared declared image filenames, and precomputed visually similar servants
    from servant_lookalikes.json. Never scans unrelated servants.
    """
    sid = str(servant.get("id", "")).strip()
    names = {
        _norm_compare_name(n)
        for n in (servant.get("name"), servant.get("name_jp"), servant.get("card_name"))
        if n
    }
    aliases = {str(a) for a in (servant.get("aliases") or [])}
    images = set(servant.get("images") or [])
    visual_map = load_servant_lookalikes() if lookalikes is None else lookalikes
    visual_ids = {str(pid) for pid in (visual_map.get(sid) or ())}
    peers = []
    for other in (catalog or {}).get("servants") or []:
        oid = str(other.get("id", "")).strip()
        if not oid or oid == sid:
            continue
        other_names = {
            _norm_compare_name(n)
            for n in (other.get("name"), other.get("name_jp"), other.get("card_name"))
            if n
        }
        other_aliases = {str(a) for a in (other.get("aliases") or [])}
        other_images = set(other.get("images") or [])
        if (
            (names & other_names)
            or (oid in aliases)
            or (sid in other_aliases)
            or bool(images & other_images)
            or (oid in visual_ids)
        ):
            peers.append(other)
    return peers


def collect_unique_servant_face_files(servant, primary_dir, base_dir=None, *, catalog=None, strict=False):
    """Collect face files uniquely owned by servant, excluding templates owned by other standalone IDs.

    When strict=True, raises FileNotFoundError if any uniquely owned declared image is missing on disk.
    Returns (owned_files, excluded_files).
    """
    sid = str(servant.get("id", "")).strip()
    own_prefix = sid[:-2] if len(sid) > 2 else sid
    other_prefixes = set()
    if catalog:
        other_prefixes = {
            (oid[:-2] if len(oid) > 2 else oid)
            for other in (catalog.get("servants") or [])
            for oid in (str(other.get("id", "")).strip(),)
            if oid and oid != sid
        }

    def _owned_by_other(rel):
        match = _FACE_FILENAME_RE.match(os.path.basename(rel))
        prefix = match.group(1) if match else ""
        return bool(prefix and prefix != own_prefix and prefix in other_prefixes)

    if strict:
        for name in dict.fromkeys(servant.get("images") or ()):
            rel = f"{SERVANT_FACE_DIR}/{name}"
            if not _owned_by_other(rel) and resolve_face_path(rel, primary_dir, base_dir) is None:
                raise FileNotFoundError(f"从者 {sid} 缺少声明头像资源: {rel}")

    all_files = collect_servant_face_files(servant, primary_dir, base_dir)
    if not catalog:
        return all_files, []
    owned, excluded = [], []
    for rel in all_files:
        if _owned_by_other(rel):
            excluded.append(rel)
        else:
            owned.append(rel)
    return owned, excluded


def load_scaled_portraits(face_files, primary_dir, base_dir, sx=1.0, sy=1.0, *, deduplicate=True, strict=False):
    """Decode and resize only the target servant's face templates.

    When strict=True, raises RuntimeError if any requested template is missing or fails to decode.
    When deduplicate=True (default), drops pixel-identical scaled templates while
    preserving the first canonical filename so redundant OpenCV passes are avoided.
    Returns (templates, skipped_count) where templates is [(rel_name, bgr_array), ...].
    """
    templates = []
    skipped = 0
    seen_hashes = set()
    for name in face_files:
        path = resolve_face_path(name, primary_dir, base_dir)
        tpl = read_tpl(path) if path else None
        if tpl is None:
            if strict:
                raise RuntimeError(f"头像模板缺失或损坏无法解码: {name}")
            skipped += 1
            continue
        tw = max(1, int(tpl.shape[1] * sx))
        th = max(1, int(tpl.shape[0] * sy))
        if tw != tpl.shape[1] or th != tpl.shape[0]:
            tpl = cv2.resize(tpl, (tw, th))
        if deduplicate:
            digest = (tpl.shape, tpl.dtype, hashlib.sha256(tpl.tobytes()).digest())
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)
        templates.append((name, tpl))
    return templates, skipped


def portrait_mask(width, height):
    """Exclude fixed UI overlays on 158x158 servant list cards while preserving center."""
    mask = np.ones((height, width), dtype=np.uint8)
    for left, top, right, bottom in (
        (0, 0, 46, 44),       # 职阶
        (58, 0, 104, 13),     # 新！
        (82, 6, 156, 30),     # 消耗
        (0, 52, 15, 96),      # 锁
        (62, 105, 158, 120),  # 再临标记
        (0, 120, 158, 158),   # 已选时「卸除」横跨底部，未选时右侧显示星级
    ):
        mask[round(top * height / 158):round(bottom * height / 158),
             round(left * width / 158):round(right * width / 158)] = 0
    return mask


def skill_portrait_mask(width, height):
    """Exclude fixed CN active-skill list UI overlays including centered 「可以强化」 text."""
    mask = np.ones((height, width), dtype=np.uint8)
    for left, top, right, bottom in (
        (0, 0, 46, 44),       # 职阶
        (48, 0, 158, 34),     # 新！+ 等级XX/XX
        (0, 52, 15, 96),      # 锁
        (24, 66, 136, 101),   # 技能列表居中「可以强化」文字
        (62, 105, 158, 120),  # 技能等级 X/X/X / 再临标记
        (0, 120, 158, 158),   # 底部星级/圣杯/卸除
    ):
        mask[round(top * height / 158):round(bottom * height / 158),
             round(left * width / 158):round(right * width / 158)] = 0
    return mask


# Reuses upstream 整理礼物盒 icon-size button templates (zero clicks, read-only).
LIST_ZOOM_BUTTON_ROI = (0, 620, 80, 100)
LIST_ZOOM_SPECS = (
    ("small", "图标缩放按钮小.png", 111.0 / 158.0),   # 7 columns, 111x111 on 1280x720 (real CN verified)
    ("medium", "图标缩放按钮中.png", 130.0 / 158.0),  # 6 columns, ~130x130 on 1280x720
    ("large", "图标缩放按钮大.png", 1.0),             # 5 columns, 158x158 on 1280x720 (real CN verified)
)


def detect_list_card_scale(image, sx=1.0, sy=1.0, *, box_dir=None, threshold=0.85):
    """Detect active servant-list icon density read-only from the bottom-left zoom button.

    Returns (card_scale, mode_name). Falls back to (1.0, 'default') when the zoom button
    is not present (e.g. cropped offline test frames).
    """
    if image is None or image.size == 0:
        return 1.0, "default"
    directory = box_dir or resolve_resource_subdir("base", "整理礼物盒")
    if not directory:
        return 1.0, "default"
    region, _, _ = _crop_roi(image, LIST_ZOOM_BUTTON_ROI, sx, sy)
    if region is None:
        return 1.0, "default"
    best_score = -1.0
    best_result = (1.0, "default")
    for mode_name, filename, scale_val in LIST_ZOOM_SPECS:
        tpl = read_tpl(os.path.join(directory, filename))
        if tpl is None:
            continue
        tw = max(1, int(round(tpl.shape[1] * sx)))
        th = max(1, int(round(tpl.shape[0] * sy)))
        if tw != tpl.shape[1] or th != tpl.shape[0]:
            tpl = cv2.resize(tpl, (tw, th))
        if region.shape[0] < th or region.shape[1] < tw:
            continue
        score = float(cv2.minMaxLoc(cv2.matchTemplate(region, tpl, cv2.TM_CCOEFF_NORMED))[1])
        if score >= threshold and score > best_score:
            best_score = score
            best_result = (scale_val, mode_name)
    return best_result


def _crop_roi(img, roi, sx, sy):
    if roi is None:
        return img, 0, 0
    x, y, w, h = roi
    x = max(0, int(round(x * sx)))
    y = max(0, int(round(y * sy)))
    w = min(int(round(w * sx)), img.shape[1] - x)
    h = min(int(round(h * sy)), img.shape[0] - y)
    if w <= 0 or h <= 0:
        return None, 0, 0
    return img[y:y + h, x:x + w], x, y


def _cluster_peaks(peaks, radius_x, radius_y):
    """Greedy NMS clustering: keep the highest-scoring peak per spatial card slot."""
    ordered = sorted(peaks, key=lambda item: item.score, reverse=True)
    kept = []
    for candidate in ordered:
        if any(abs(candidate.x - prev.x) <= radius_x and abs(candidate.y - prev.y) <= radius_y for prev in kept):
            continue
        kept.append(candidate)
    return kept


def _extract_peaks(score_map, ox, oy, tw, th, name, masked, min_score, max_peaks=12):
    """Extract spatially separated local peaks above min_score from a matchTemplate score map."""
    ys, xs = np.where(score_map >= min_score)
    if ys.size == 0:
        return []
    values = score_map[ys, xs]
    if values.size > 4096:
        idx = np.argpartition(values, -4096)[-4096:]
        ys, xs, values = ys[idx], xs[idx], values[idx]
    order = np.argsort(values)[::-1]
    peaks = []
    rx = max(1, tw // 2)
    ry = max(1, th // 2)
    for pos in order:
        cx = int(ox + xs[pos] + tw // 2)
        cy = int(oy + ys[pos] + th // 2)
        if any(abs(cx - p.x) <= rx and abs(cy - p.y) <= ry for p in peaks):
            continue
        peaks.append(PortraitCandidate(float(values[pos]), cx, cy, name, masked))
        if len(peaks) >= max_peaks:
            break
    return peaks


def _search_pass(
    region, ox, oy, templates, *, masked, threshold, runner_up_floor, radius_x, radius_y, mask_fn=portrait_mask
):
    best_score = -1.0
    best_template = ""
    all_peaks = []
    rh, rw = region.shape[:2]
    # Use 0.5x coarse-to-fine prefiltering for masked matching on large regions (>= 2x template):
    # every coarse peak >= coarse_floor is verified at exact full resolution, preserving exact
    # scores and thresholds while cutting full-resolution masked matchTemplate work by ~5x.
    use_coarse = masked and rh >= 160 and rw >= 160
    half_region = cv2.resize(region, (rw // 2, rh // 2), interpolation=cv2.INTER_AREA) if use_coarse else None
    coarse_floor = min(0.68, runner_up_floor - 0.08)
    mask_cache = {}

    for name, tpl in templates:
        th, tw = tpl.shape[:2]
        if rh < th or rw < tw:
            continue
        if masked and tw != th:
            # Non-square partial CN crops only apply to plain matching.
            continue
        if masked:
            full_mask = mask_cache.get((th, tw))
            if full_mask is None:
                full_mask = mask_fn(tw, th)
                mask_cache[(th, tw)] = full_mask
            if (
                use_coarse
                and th >= 48
                and tw >= 48
                and half_region.shape[0] >= th // 2
                and half_region.shape[1] >= tw // 2
                and float(cv2.absdiff(tpl[:-1, :], tpl[1:, :]).mean()) < 45.0
            ):
                htw, hth = max(8, tw // 2), max(8, th // 2)
                half_mask = mask_cache.get((hth, htw))
                if half_mask is None:
                    half_mask = mask_fn(htw, hth)
                    mask_cache[(hth, htw)] = half_mask
                htpl = cv2.resize(tpl, (htw, hth), interpolation=cv2.INTER_AREA)
                coarse = cv2.matchTemplate(half_region, htpl, cv2.TM_CCOEFF_NORMED, mask=half_mask)
                coarse[~np.isfinite(coarse)] = -1.0
                _, cmv, _, _ = cv2.minMaxLoc(coarse)
                if cmv < coarse_floor:
                    if cmv > best_score:
                        best_score = float(cmv)
                        best_template = name
                    continue
                cpeaks = _extract_peaks(coarse, 0, 0, htw, hth, name, True, coarse_floor)
                pad = 16
                for cp in cpeaks:
                    fx, fy = cp.x * 2, cp.y * 2
                    x0 = max(0, fx - tw // 2 - pad)
                    y0 = max(0, fy - th // 2 - pad)
                    x1 = min(rw, fx + (tw - tw // 2) + pad)
                    y1 = min(rh, fy + (th - th // 2) + pad)
                    sub = region[y0:y1, x0:x1]
                    if sub.shape[0] < th or sub.shape[1] < tw:
                        continue
                    fine = cv2.matchTemplate(sub, tpl, cv2.TM_CCOEFF_NORMED, mask=full_mask)
                    fine[~np.isfinite(fine)] = -1.0
                    _, fmv, _, fml = cv2.minMaxLoc(fine)
                    if fmv > best_score:
                        best_score = float(fmv)
                        best_template = name
                    if fmv >= runner_up_floor:
                        all_peaks.append(PortraitCandidate(
                            float(fmv),
                            int(ox + x0 + fml[0] + tw // 2),
                            int(oy + y0 + fml[1] + th // 2),
                            name,
                            True,
                        ))
                continue
            scores = cv2.matchTemplate(region, tpl, cv2.TM_CCOEFF_NORMED, mask=full_mask)
            scores[~np.isfinite(scores)] = -1.0
        else:
            scores = cv2.matchTemplate(region, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, _ = cv2.minMaxLoc(scores)
        if max_val > best_score:
            best_score = float(max_val)
            best_template = name
        if max_val >= runner_up_floor:
            all_peaks.extend(_extract_peaks(scores, ox, oy, tw, th, name, masked, runner_up_floor))
    clustered = _cluster_peaks(all_peaks, radius_x, radius_y)
    above = tuple(c for c in clustered if c.score >= threshold)
    runner_up = clustered[1].score if len(clustered) >= 2 else -1.0
    return above, best_score, best_template, runner_up


def find_portrait_candidates(
    image,
    templates,
    roi=DEFAULT_SERVANT_LIST_ROI,
    *,
    sx=1.0,
    sy=1.0,
    plain_threshold=DEFAULT_FACE_THRESHOLD,
    masked_threshold=DEFAULT_MASKED_FACE_THRESHOLD,
    cluster_radius_px=48,
    min_score_margin=0.05,
    runner_up_floor=None,
    mask_fn=portrait_mask,
):
    """Find all distinct portrait matches in ROI, detecting duplicates and close lookalikes.

    Square 158x158 templates use the masked channel exclusively (eliminating unmasked
    low-score false positives on UI overlays and dark cards), while non-square regional
    partial overrides (e.g. cn/f_2006002.png) use plain matching. All hits are merged
    and clustered by physical card position.
    """
    region, ox, oy = _crop_roi(image, roi, sx, sy)
    if region is None or not templates:
        return PortraitSearchResult((), -1.0, "", -1.0, False)
    radius_x = max(1, int(round(cluster_radius_px * sx)))
    radius_y = max(1, int(round(cluster_radius_px * sy)))

    square_tpls = [(n, t) for n, t in templates if t.shape[0] == t.shape[1]]
    partial_tpls = [(n, t) for n, t in templates if t.shape[0] != t.shape[1]]

    all_above = []
    best_score = -1.0
    best_template = ""
    runner_ups = []
    ambiguous_similarity = False

    if square_tpls:
        m_floor = masked_threshold - min_score_margin if runner_up_floor is None else min(runner_up_floor, masked_threshold)
        m_above, m_best, m_tpl, m_ru = _search_pass(
            region, ox, oy, square_tpls,
            masked=True, threshold=masked_threshold, runner_up_floor=m_floor,
            radius_x=radius_x, radius_y=radius_y, mask_fn=mask_fn,
        )
        if m_best > best_score:
            best_score, best_template = m_best, m_tpl
        if m_above:
            all_above.extend(m_above)
            if m_ru >= 0:
                runner_ups.append((m_ru, m_floor))
            if len(m_above) == 1 and m_ru >= m_floor and (m_above[0].score - m_ru) < min_score_margin:
                ambiguous_similarity = True

    if partial_tpls:
        p_floor = plain_threshold - min_score_margin if runner_up_floor is None else min(runner_up_floor, plain_threshold)
        part_above, part_best, part_tpl, part_ru = _search_pass(
            region, ox, oy, partial_tpls,
            masked=False, threshold=plain_threshold, runner_up_floor=p_floor,
            radius_x=radius_x, radius_y=radius_y,
        )
        if part_best > best_score:
            best_score, best_template = part_best, part_tpl
        if part_above:
            all_above.extend(part_above)
            if part_ru >= 0:
                runner_ups.append((part_ru, p_floor))
            if len(part_above) == 1 and part_ru >= p_floor and (part_above[0].score - part_ru) < min_score_margin:
                ambiguous_similarity = True

    merged = tuple(_cluster_peaks(all_above, radius_x, radius_y))
    runner_up = max((score for score, _ in runner_ups), default=-1.0)
    if merged:
        best_score = max(best_score, merged[0].score)
        best_template = merged[0].template
    return PortraitSearchResult(merged, best_score, best_template, runner_up, ambiguous_similarity)


def score_templates_near_point(
    image,
    templates,
    cx,
    cy,
    *,
    sx=1.0,
    sy=1.0,
    patch_radius_px=110,
    masked_threshold=DEFAULT_MASKED_FACE_THRESHOLD,
    mask_fn=portrait_mask,
):
    """Score competitor templates only within a tight local patch around (cx, cy).

    Square templates are scored with mask_fn exclusively (matching find_portrait_candidates);
    non-square partial overrides use plain matching.
    Returns (best_score, best_template, best_masked).
    """
    if image is None or not templates:
        return -1.0, "", False
    h, w = image.shape[:2]
    rx = max(20, int(round(patch_radius_px * sx)))
    ry = max(20, int(round(patch_radius_px * sy)))
    x0, y0 = max(0, cx - rx), max(0, cy - ry)
    x1, y1 = min(w, cx + rx), min(h, cy + ry)
    patch = image[y0:y1, x0:x1]
    if patch.size == 0:
        return -1.0, "", False

    best_score = -1.0
    best_tpl = ""
    best_masked = False
    mask_cache = {}
    for name, tpl in templates:
        th, tw = tpl.shape[:2]
        if patch.shape[0] < th or patch.shape[1] < tw:
            continue
        if tw == th:
            m = mask_cache.get((th, tw))
            if m is None:
                m = mask_fn(tw, th)
                mask_cache[(th, tw)] = m
            res_m = cv2.matchTemplate(patch, tpl, cv2.TM_CCOEFF_NORMED, mask=m)
            res_m[~np.isfinite(res_m)] = -1.0
            _, val_m, _, _ = cv2.minMaxLoc(res_m)
            if val_m > best_score:
                best_score, best_tpl, best_masked = float(val_m), name, True
        else:
            res_p = cv2.matchTemplate(patch, tpl, cv2.TM_CCOEFF_NORMED)
            _, val_p, _, _ = cv2.minMaxLoc(res_p)
            if val_p > best_score:
                best_score, best_tpl, best_masked = float(val_p), name, False
    return best_score, best_tpl, best_masked


class ListScrollTracker:
    """Detect when a scrollable servant list stops moving.

    When allow_reverse=True (default), reverses direction once on the first
    stable plateau (matching ordinary servant_up_action behavior). When
    allow_reverse=False, stops immediately at the bottom plateau.
    """

    def __init__(self, *, roi=DEFAULT_SERVANT_LIST_ROI, stable_limit=3, diff_threshold=0.012,
                 allow_reverse=True, on_reverse=None):
        self.roi = roi
        self.stable_limit = stable_limit
        self.diff_threshold = diff_threshold
        self.allow_reverse = allow_reverse
        self.on_reverse = on_reverse
        self.previous = None
        self.stable = 0
        self.reverse = False

    def observe(self, image):
        h, w = image.shape[:2]
        x, y, rw, rh = self.roi
        top = max(0, round(y * h / BASE_H))
        bottom = min(h, round(min(645, y + rh) * h / BASE_H))
        left = max(0, round(x * w / BASE_W))
        right = min(w, round((x + rw) * w / BASE_W))
        roi = image[top:bottom, left:right]
        if roi.size == 0:
            return
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        current = cv2.GaussianBlur(cv2.resize(gray, (104, 49), interpolation=cv2.INTER_AREA), (5, 5), 0)
        same = self.previous is not None and cv2.absdiff(current, self.previous).mean() / 255 <= self.diff_threshold
        self.stable = self.stable + 1 if same else 0
        self.previous = current

    def can_scroll(self):
        if self.stable < self.stable_limit:
            return True
        if not self.allow_reverse or self.reverse:
            return False
        self.reverse = True
        self.stable = 0
        if self.on_reverse is not None:
            self.on_reverse()
        return True
