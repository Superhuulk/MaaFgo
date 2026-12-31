# -*- coding: utf-8 -*-
"""F1 active-skill servant selection validator (structurally zero-consumption).

Only locates, selects, and verifies a target servant starting from the active
skill enhancement servant list. Never imports or invokes skill upgrades,
confirmations, material selection, feeding, or QP-consuming nodes.
"""
from dataclasses import dataclass, field
import os
import re
import time
import traceback

import cv2
import numpy as np
from maa.agent.agent_server import AgentServer
from maa.custom_action import CustomAction
from maa.context import Context

import mfaalog
from resource_package import resolve_resource_package
from servant_identity import (
    CLASS_TEMPLATE_MAP,
    DEFAULT_FACE_THRESHOLD,
    DEFAULT_MASKED_FACE_THRESHOLD,
    DEFAULT_SERVANT_LIST_ROI,
    ListScrollTracker,
    SERVANT_FACE_DIR,
    collect_unique_servant_face_files,
    detect_list_card_scale,
    find_confusable_servants,
    find_portrait_candidates,
    find_same_name_servants,
    load_scaled_portraits,
    load_servant_catalog,
    norm_img,
    portrait_mask,
    resolve_resource_subdir,
    resolve_servant,
    score_templates_near_point,
    servant_name_patterns,
    skill_portrait_mask,
)

# Structural allowlist of node prefixes permitted for F1 execution.
# None of these nodes lead to skill upgrade, confirmation, material selection, or QP consumption.
ALLOWED_NODE_NAMES = frozenset({
    "技能选人-返回选人列表",
    "技能选人-列表回顶",
    "技能选人-列表下滑",
    "技能选人-列表上滑",
    "技能选人-点击候选",
    "技能选人-关闭列表",
    "技能选人-打开从者资料",
    "技能选人-关闭从者资料",
    "搓丸子网络-等待恢复",
    "强化从者-筛选准备",
})

LIST_READY_NODE = "技能选人-选人列表就绪"
LIST_TOP_NODE = "技能选人-列表在顶部"
DETAIL_READY_NODE = "技能选人-详情页就绪"
SERVANT_COUNT_NODE = "技能选人-持有从者标志"
WRONG_PAGE_NODE = "技能选人-误入其他页标志"
CARD_NAME_NODE = "技能选人-已选从者名称"
PROFILE_NAME_NODE = "搓丸子-资料从者名称"
ALREADY_SELECTED_NODE = "搓丸子-候选已是当前从者"
NETWORK_EXHAUSTED_NODE = "搓丸子网络-重试耗尽"

MAX_ALLOWED_PAGES = 80
DEFAULT_MAX_PAGES = 12
DEFAULT_ENTRY_TIMEOUT_S = 10.0
DEFAULT_DETAIL_TIMEOUT_S = 10.0
DEFAULT_POLL_INTERVAL_S = 0.25
MAX_ENTRY_CHECKS = 12
DEFAULT_DETAIL_PORTRAIT_ROI = (40, 120, 335, 480)
DETAIL_STANDING_FACE_SCALE = 0.60

# Calibrated from real CN 1280x720 skill detail pages (Emiya 4/10,4/10,4/10 & Nitocris 1/10,-,-).
# Pure read-only ROIs (287px horizontal pitch); zero clicks or upgrade actions.
SKILL_LEVEL_SLOT_ROIS = (
    (530, 282, 136, 48),
    (817, 282, 136, 48),
    (1104, 282, 136, 48),
)


_SKILL_LEVEL_TOKEN_RE = re.compile(r"(?:等级|等級|Lv\.?|LV\.?)(\d+)/10")


def _extract_skill_levels_from_text(text) -> list[int] | None:
    """Strictly consume the entire normalized slot text as one or more level expressions (1..10).

    Returns None when empty, containing any unparsed prefix/suffix/remnant, or containing
    any out-of-range level (outside 1..10).
    """
    compact = re.sub(r"\s+", "", str(text or ""))
    if not compact:
        return None
    levels = []
    pos = 0
    end = len(compact)
    while pos < end:
        m = _SKILL_LEVEL_TOKEN_RE.match(compact, pos)
        if m is None:
            return None
        lvl = int(m.group(1))
        if not 1 <= lvl <= 10:
            return None
        levels.append(lvl)
        pos = m.end()
    return levels if levels else None


def parse_skill_level_text(text) -> int | None:
    """Parse a single active-skill slot's trusted OCR text strictly into 1..10.

    Requires the entire whitespace-normalized string to consist solely of valid level
    expressions (e.g. '等级 4/10', 'Lv.10/10') with a single consistent level value.
    Returns None when empty, locked, malformed, out-of-range, containing unparsed
    remnants, or containing conflicting values.
    """
    levels = _extract_skill_levels_from_text(text)
    if not levels:
        return None
    unique = set(levels)
    return next(iter(unique)) if len(unique) == 1 else None


_LOCKED_MARKER_RE = re.compile(r"^[-—–－_]+$")


def parse_skill_slot_state(text) -> tuple[str, int | None]:
    """Classify a single skill slot's trusted OCR text into ('level', 1..10), ('locked', None), or ('unreadable', None)."""
    lvl = parse_skill_level_text(text)
    if lvl is not None:
        return "level", lvl
    compact = re.sub(r"\s+", "", str(text or ""))
    if compact and _LOCKED_MARKER_RE.fullmatch(compact):
        return "locked", None
    return "unreadable", None


def read_skill_slots_readonly(context, detail_img, *, sx=1.0, sy=1.0, stop_check=None):
    """Read the 3 active-skill slots with explicit state classification and zero side effects.

    Trusts ONLY MaaFramework hit=True and non-empty filtered_results (never recovers
    rejected all_results), and distinguishes 'level' (1..10), 'locked' (explicit marker),
    and 'unreadable' (missing/rejected/empty/conflict/garbage).
    Returns (states_tuple, levels_tuple, raw_texts_tuple) of length 3.
    """
    if detail_img is None or context is None:
        return ("unreadable", "unreadable", "unreadable"), (None, None, None), ("", "", "")
    import maa.pipeline as mp
    states = []
    levels = []
    raws = []
    for x, y, w, h in SKILL_LEVEL_SLOT_ROIS:
        if stop_check is not None and stop_check():
            states.append("unreadable")
            levels.append(None)
            raws.append("")
            continue
        roi = (
            int(round(x * sx)),
            int(round(y * sy)),
            max(1, int(round(w * sx))),
            max(1, int(round(h * sy))),
        )
        res = context.run_recognition_direct("OCR", mp.JOCR(roi=roi), detail_img)
        if res is None or not bool(getattr(res, "hit", False)):
            states.append("unreadable")
            raws.append("")
            levels.append(None)
            continue
        filtered = list(getattr(res, "filtered_results", None) or ())
        texts = [str(getattr(it, "text", "") or "").strip() for it in filtered]
        texts = [t for t in texts if t]
        joined = " ".join(texts).strip()
        raws.append(joined)
        if not joined:
            states.append("unreadable")
            levels.append(None)
            continue
        state, lvl = parse_skill_slot_state(joined)
        states.append(state)
        levels.append(lvl)
    return tuple(states), tuple(levels), tuple(raws)


@dataclass(frozen=True)
class SkillSelectConfig:
    servant_id: str
    apply_filter: bool = False
    reset_to_top: bool = True
    verify_cross_page_duplicates: bool = True
    max_pages: int = DEFAULT_MAX_PAGES
    entry_timeout_s: float = DEFAULT_ENTRY_TIMEOUT_S
    detail_timeout_s: float = DEFAULT_DETAIL_TIMEOUT_S
    plain_threshold: float = DEFAULT_FACE_THRESHOLD
    masked_threshold: float = DEFAULT_MASKED_FACE_THRESHOLD
    min_score_margin: float = 0.05
    list_roi: tuple[int, int, int, int] = DEFAULT_SERVANT_LIST_ROI
    detail_portrait_roi: tuple[int, int, int, int] = DEFAULT_DETAIL_PORTRAIT_ROI
    allow_reselect_from_detail: bool = False


@dataclass
class CandidateRecord:
    page: int
    score: float
    x: int
    y: int
    template: str
    masked: bool
    is_current: bool = False


@dataclass
class SelectionReport:
    status: str
    reason: str
    servant_id: str = ""
    collection_no: int | None = None
    servant_name: str = ""
    templates_loaded: int = 0
    templates_skipped: int = 0
    template_load_ms: float = 0.0
    screenshots: int = 0
    pages_scanned: int = 0
    swipes: int = 0
    reselect_clicks: int = 0
    candidate_clicks: int = 0
    candidates_seen: list[CandidateRecord] = field(default_factory=list)
    identity_verified: bool = False
    identity_source: str | None = None
    elapsed_ms: float = 0.0
    recognition_ms: float = 0.0
    model_calls: int = 0
    image_uploads: int = 0

    @property
    def succeeded(self):
        return self.status in ("selected", "already_selected")


def _has_real_recognition(node_data) -> bool:
    """Return True only if node_data declares a concrete, non-DirectHit recognition rule."""
    if not isinstance(node_data, dict):
        return False
    rec = node_data.get("recognition")
    if isinstance(rec, str):
        rec_type = rec
    elif isinstance(rec, dict):
        rec_type = rec.get("type")
    else:
        return False
    return bool(rec_type) and rec_type != "DirectHit"


def is_list_layout_calibrated(list_node, top_node) -> tuple[bool, str]:
    """Single source of truth for whether list layout and top-of-list guard are calibrated."""
    if not isinstance(list_node, dict) or not list_node:
        return False, "缺少列表就绪节点配置，未标定"
    attach = list_node.get("attach") or {}
    if attach.get("layout_calibrated") is not True:
        return False, "列表布局尚未标定（layout_calibrated 非布尔 true），禁止执行自动选人"
    if not isinstance(top_node, dict) or not top_node:
        return False, "缺少列表顶部核验节点（技能选人-列表在顶部），禁止执行自动选人"
    if top_node.get("enabled", True) is not True:
        return False, "列表顶部核验节点未启用（enabled 非布尔 true），禁止执行自动选人"
    if not _has_real_recognition(top_node):
        return False, "列表顶部核验节点缺少实质识别规则（禁止 DirectHit 占位），禁止执行自动选人"
    return True, ""


def _parse_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes", "on"):
            return True
        if lowered in ("false", "0", "no", "off"):
            return False
    raise ValueError(f"非法布尔配置值: {value!r}")


def parse_skill_select_config(attach, *, list_roi=None, detail_portrait_roi=None):
    """Validate F1 attach configuration strictly."""
    raw_id = attach.get("servant_id")
    sid = str(raw_id or "").strip()
    if not sid or not sid.isdigit():
        raise ValueError(f"servant_id 必须为明确的从者内部数字 ID，当前为 {raw_id!r}")
    max_pages = attach.get("max_pages", DEFAULT_MAX_PAGES)
    if isinstance(max_pages, bool) or not isinstance(max_pages, int):
        try:
            max_pages = int(str(max_pages).strip())
        except (TypeError, ValueError):
            raise ValueError(f"max_pages 必须为整数，当前为 {attach.get('max_pages')!r}") from None
    if not 1 <= max_pages <= MAX_ALLOWED_PAGES:
        raise ValueError(f"max_pages 须在 1..{MAX_ALLOWED_PAGES} 范围内，当前为 {max_pages}")
    roi = attach.get("list_roi") or list_roi or DEFAULT_SERVANT_LIST_ROI
    if not isinstance(roi, (list, tuple)) or len(roi) != 4:
        raise ValueError(f"list_roi 必须为 4 元坐标 [x, y, w, h]，当前为 {roi!r}")
    roi_tuple = tuple(int(v) for v in roi)
    if roi_tuple[2] <= 0 or roi_tuple[3] <= 0:
        raise ValueError(f"list_roi 宽高必须大于 0，当前为 {roi_tuple!r}")
    d_roi = attach.get("detail_portrait_roi") or detail_portrait_roi or DEFAULT_DETAIL_PORTRAIT_ROI
    if not isinstance(d_roi, (list, tuple)) or len(d_roi) != 4:
        raise ValueError(f"detail_portrait_roi 必须为 4 元坐标 [x, y, w, h]，当前为 {d_roi!r}")
    d_roi_tuple = tuple(int(v) for v in d_roi)
    if d_roi_tuple[2] <= 0 or d_roi_tuple[3] <= 0:
        raise ValueError(f"detail_portrait_roi 宽高必须大于 0，当前为 {d_roi_tuple!r}")
    reset_to_top = _parse_bool(attach.get("reset_to_top"), True)
    if not reset_to_top:
        raise ValueError("F1 禁止跳过列表回顶（reset_to_top 必须为 true，以确保全列表唯一性核验）")
    verify_cross_page = _parse_bool(attach.get("verify_cross_page_duplicates"), True)
    if not verify_cross_page:
        raise ValueError("F1 禁止关闭跨页多副本核验（verify_cross_page_duplicates 必须为 true）")
    return SkillSelectConfig(
        servant_id=sid,
        apply_filter=_parse_bool(attach.get("apply_filter"), False),
        reset_to_top=True,
        verify_cross_page_duplicates=True,
        max_pages=max_pages,
        entry_timeout_s=float(attach.get("entry_timeout_s", DEFAULT_ENTRY_TIMEOUT_S)),
        detail_timeout_s=float(attach.get("detail_timeout_s", DEFAULT_DETAIL_TIMEOUT_S)),
        plain_threshold=float(attach.get("plain_threshold", DEFAULT_FACE_THRESHOLD)),
        masked_threshold=float(attach.get("masked_threshold", DEFAULT_MASKED_FACE_THRESHOLD)),
        min_score_margin=float(attach.get("min_score_margin", 0.05)),
        list_roi=roi_tuple,
        detail_portrait_roi=d_roi_tuple,
        allow_reselect_from_detail=_parse_bool(attach.get("allow_reselect_from_detail"), False),
    )


def estimate_vertical_scroll(prev_img, curr_img, roi, sx=1.0, sy=1.0, *, min_score=0.85):
    """Estimate upward content displacement (dy > 0) after scrolling down one step.

    Returns (dy_px, min_match_score) when two horizontal texture strips agree on
    shift, else None. Used only to avoid double-counting the same card visible in
    overlapping list rows across adjacent scroll frames.
    """
    if prev_img is None or curr_img is None or prev_img.shape != curr_img.shape:
        return None
    h, w = prev_img.shape[:2]
    x, y, rw, rh = roi
    x0 = max(0, int(round(x * sx)))
    y0 = max(0, int(round(y * sy)))
    x1 = min(w, int(round((x + rw) * sx)))
    y1 = min(h, int(round((y + rh) * sy)))
    strip_h = max(16, int(round(48 * sy)))
    if (x1 - x0) < 64 or (y1 - y0) < strip_h * 3:
        return None
    margin_x = max(2, int(round(8 * sx)))
    shifts = []
    scores = []
    for frac in (0.55, 0.78):
        sy0 = y0 + int((y1 - y0 - strip_h) * frac)
        strip = prev_img[sy0:sy0 + strip_h, x0 + margin_x:x1 - margin_x]
        if strip.size == 0 or float(strip.std()) < 8.0:
            return None
        search_area = curr_img[y0:y1, x0:x1]
        res = cv2.matchTemplate(search_area, strip, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, (best_x, best_y) = cv2.minMaxLoc(res)
        if max_val < min_score or abs(best_x - margin_x) > margin_x:
            return None
        actual_y = y0 + best_y
        dy = sy0 - actual_y
        if dy <= 0:
            return None
        shifts.append(dy)
        scores.append(float(max_val))
    if abs(shifts[0] - shifts[1]) > max(4, int(round(12 * sy))):
        return None
    return int(round((shifts[0] + shifts[1]) / 2.0)), min(scores)


class SkillServantSelector:
    """Bounded, read-only-first, zero-consumption servant selector for active skill page."""

    def __init__(self, context, controller=None, *, catalog=None, face_dir=None, face_base_dir=None):
        self._context = context
        self._controller = controller if controller is not None else context.tasker.controller
        self._catalog = catalog
        self._face_dir = face_dir
        self._face_base_dir = face_base_dir
        self.sx = 1.0
        self.sy = 1.0
        self.card_scale = 1.0
        self.verified_detail_image = None
        self._screenshots = 0
        self._recognition_ms = 0.0

    def _stopping(self):
        return bool(self._context.tasker.stopping)

    def _shot(self):
        if self._stopping():
            return None
        raw = self._controller.post_screencap().wait().get()
        self._screenshots += 1
        return norm_img(raw)

    def _reco(self, node, image, override=None):
        if image is None or self._stopping():
            return None
        t0 = time.perf_counter()
        result = self._context.run_recognition(node, image, pipeline_override=override or {})
        self._recognition_ms += (time.perf_counter() - t0) * 1000.0
        return result if (result and result.hit) else None

    def _run_step(self, entry, terminal, *, reset=(), override=None):
        self._last_step_nodes = []
        if entry not in ALLOWED_NODE_NAMES:
            raise RuntimeError(f"拒绝调用未列入 F1 白名单的节点: {entry}")
        if self._stopping():
            return False
        for name in reset:
            self._context.clear_hit_count(name)
        retries_before = self._context.get_hit_count("搓丸子网络-重试")
        detail = self._context.run_task(entry, pipeline_override=override or {})
        if detail is not None and getattr(detail, "nodes", None):
            self._last_step_nodes = list(detail.nodes)
        if self._stopping() or self._context.get_hit_count(NETWORK_EXHAUSTED_NODE) > 0:
            return False
        # Any network retry inside an action step invalidates pre-verified coordinates or scan continuity.
        if entry != "搓丸子网络-等待恢复" and self._context.get_hit_count("搓丸子网络-重试") != retries_before:
            return False
        return bool(
            detail is not None
            and detail.status.succeeded
            and any(step.name == terminal and step.completed for step in self._last_step_nodes)
        )

    def _init_dirs(self):
        if self._face_dir is not None or self._face_base_dir is not None:
            self._face_dir = self._face_dir or self._face_base_dir
            self._face_base_dir = self._face_base_dir or self._face_dir
            return
        layer = resolve_resource_package(self._context, caller="技能选人验证")
        self._face_base_dir = resolve_resource_subdir("base", SERVANT_FACE_DIR) or ""
        self._face_dir = resolve_resource_subdir(layer, SERVANT_FACE_DIR) or self._face_base_dir

    def _update_scale(self, image):
        if image is not None and image.shape[0] > 0 and image.shape[1] > 0:
            self.sx = image.shape[1] / 1280.0
            self.sy = image.shape[0] / 720.0

    def _px(self, x):
        return int(round(x * self.sx))

    def _py(self, y):
        return int(round(y * self.sy))

    def _build_filter_override(self, servant):
        class_name = CLASS_TEMPLATE_MAP.get(servant.get("class"))
        if not class_name:
            raise ValueError(f"从者 {servant.get('id')} 的职介 {servant.get('class')!r} 暂无筛选模板映射")
        override = {
            "强化从者-筛选职介": {
                "recognition": {"param": {"template": f"强化从者/职介-{class_name}.png"}}
            }
        }
        if str(servant.get("id")) == "800100":
            # 玛修星级随剧情变化，不能按图鉴星级筛选。
            override["强化从者-筛重置"] = {"next": ["强化从者-筛选职介"]}
        elif int(servant.get("rarity") or 0) == 0:
            override["强化从者-筛选星级"] = {
                "recognition": {"type": "DirectHit"},
                "action": {"type": "DoNothing"},
            }
        else:
            override["强化从者-筛选星级"] = {
                "recognition": {"param": {"template": f"整理礼物盒/{servant['rarity']}星未选中.png"}}
            }
        return override

    def _finish(self, report, started_at):
        report.screenshots = self._screenshots
        report.recognition_ms = round(self._recognition_ms, 3)
        report.elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 3)
        return report

    def _is_already_selected(self, image, candidate):
        x, y = candidate.x, candidate.y
        cs = self.card_scale
        label_left = max(self._px(60), x - self._px(100 * cs))
        label_top = min(self._py(610), y + self._py(30 * cs))
        roi_h = min(self._py(110 * cs), max(0, image.shape[0] - label_top))
        roi_w = min(self._px(200 * cs), max(0, image.shape[1] - label_left))
        if roi_h <= 0 or roi_w <= 0:
            return False
        hit = self._reco(ALREADY_SELECTED_NODE, image, {
            ALREADY_SELECTED_NODE: {"recognition": {"param": {"roi": [label_left, label_top, roi_w, roi_h]}}}
        })
        return hit is not None

    def _is_skill_detail(self, image):
        if image is None or self._stopping():
            return False
        if self._reco(WRONG_PAGE_NODE, image) or self._stopping():
            return False
        if self._reco(SERVANT_COUNT_NODE, image) or self._stopping():
            return False
        return bool(self._reco(DETAIL_READY_NODE, image))

    def _is_skill_list(self, image):
        if image is None or self._stopping():
            return False
        if self._reco(WRONG_PAGE_NODE, image) or self._stopping():
            return False
        return bool(self._reco(LIST_READY_NODE, image))

    def _wait_for_skill_list(self, config, report):
        """Confirm current screen is the active skill servant list before any action."""
        deadline = time.monotonic() + config.entry_timeout_s
        for attempt in range(MAX_ENTRY_CHECKS):
            if self._stopping():
                report.status, report.reason = "stopped", "任务已取消"
                return None
            image = self._shot()
            if image is None:
                if self._stopping():
                    report.status, report.reason = "stopped", "任务已取消"
                else:
                    report.status, report.reason = "error", "无法获取游戏截图"
                return None
            if attempt == 0:
                self._update_scale(image)
            # Fail fast on known wrong pages (ordinary servant enhancement, append skill, CE enhancement).
            if self._reco(WRONG_PAGE_NODE, image):
                report.status = "wrong_page"
                report.reason = "当前处于非主动技能强化页面（例如普通从者强化/追加技能强化/礼装强化），已拒绝操作"
                return None
            if self._stopping():
                report.status, report.reason = "stopped", "任务已取消"
                return None
            if self._reco(LIST_READY_NODE, image):
                return image
            if self._stopping():
                report.status, report.reason = "stopped", "任务已取消"
                return None
            if self._is_skill_detail(image):
                if not config.allow_reselect_from_detail:
                    report.status = "wrong_page"
                    report.reason = "当前处于技能详情页而非选人列表；F1 要求从主动技能选人列表开始，不自动沿用当前从者"
                    return None
                # F2: execute at most one switch back to servant list, then re-verify list page.
                ok = self._run_step(
                    "技能选人-返回选人列表",
                    "技能选人-返回选人列表完成",
                    reset=("技能选人-返回选人列表执行",),
                )
                if (
                    any(step.name == "技能选人-返回选人列表执行" and step.completed for step in self._last_step_nodes)
                    or self._context.get_hit_count("技能选人-返回选人列表执行") > 0
                ):
                    report.reselect_clicks += 1
                if self._stopping():
                    report.status, report.reason = "stopped", "任务已取消"
                    return None
                if not ok:
                    report.status = "wrong_page"
                    report.reason = "从技能详情页点击「重新选择从者」后未能确认返回选人列表，已停止"
                    return None
                list_img = self._shot()
                if list_img is None or self._stopping():
                    report.status = "stopped" if self._stopping() else "error"
                    report.reason = "任务已取消" if self._stopping() else "返回选人列表后截图失败"
                    return None
                if not self._is_skill_list(list_img):
                    report.status = "wrong_page"
                    report.reason = "返回选人列表后复核未确认位于主动技能选人列表，已停止"
                    return None
                return list_img
            if self._stopping():
                report.status, report.reason = "stopped", "任务已取消"
                return None
            if time.monotonic() >= deadline or attempt + 1 >= MAX_ENTRY_CHECKS:
                break
            network_ok = self._run_step("搓丸子网络-等待恢复", "搓丸子网络-界面无通信弹窗")
            if self._stopping():
                report.status, report.reason = "stopped", "任务已取消"
                return None
            if not network_ok:
                report.status = "error"
                report.reason = "入口等待网络恢复未确认完成，已停止"
                return None
            time.sleep(DEFAULT_POLL_INTERVAL_S)
        report.status = "wrong_page"
        report.reason = "未能确认当前页面为主动技能强化选人列表（可能被遮挡或页面不符），已停止"
        return None

    def _wait_for_detail_page(self, config):
        deadline = time.monotonic() + config.detail_timeout_s
        while not self._stopping():
            image = self._shot()
            if image is None or self._stopping():
                return None
            if self._reco(WRONG_PAGE_NODE, image) or self._stopping():
                return None
            if self._is_skill_detail(image):
                return image
            if time.monotonic() >= deadline:
                return None
            time.sleep(DEFAULT_POLL_INTERVAL_S)
        return None

    def _verify_detail_portrait_against_peers(
        self, detail_img, templates, peers, config, report,
        *, face_files=(), catalog=None, load_peers_at_scale=None,
    ):
        """Verify detail_img's detail_portrait_roi positively matches target and beats confusable peers.

        - When peers is empty (no known confusable competitor), requires strong target match.
        - When peers is non-empty, loads peer templates strictly (missing/corrupt resource raises).
        - Evaluates target and peers symmetrically over the full detail_portrait_roi at every
          evaluated scale (list scale and, when distinct, the 0.60x standing-art scale).
        """
        if peers and catalog is None:
            raise RuntimeError("存在同名或易混淆从者，但缺少从者目录无法构建竞争对照")

        scales_to_check = [self.card_scale]
        if face_files and abs(self.card_scale - DETAIL_STANDING_FACE_SCALE) > 0.05:
            scales_to_check.append(DETAIL_STANDING_FACE_SCALE)

        best_target_score = -1.0
        best_target_tpl = ""
        best_target_ambiguous = False

        t0 = time.perf_counter()
        try:
            # 1. Evaluate target across all candidate scales first; skip competitor scan if target lacks strong proof.
            for sc in scales_to_check:
                if abs(sc - self.card_scale) <= 1e-6:
                    t_tpls = templates
                else:
                    t_tpls, _ = load_scaled_portraits(
                        face_files, self._face_dir, self._face_base_dir,
                        self.sx * sc, self.sy * sc, strict=True,
                    )
                if not t_tpls:
                    continue
                cluster_r = max(16, int(round(48 * sc)))
                t_res = find_portrait_candidates(
                    detail_img,
                    t_tpls,
                    roi=config.detail_portrait_roi,
                    sx=self.sx,
                    sy=self.sy,
                    plain_threshold=config.plain_threshold,
                    masked_threshold=config.masked_threshold,
                    cluster_radius_px=cluster_r,
                    min_score_margin=config.min_score_margin,
                    mask_fn=portrait_mask,
                )
                if t_res.candidates and t_res.candidates[0].score > best_target_score:
                    best_target_score = t_res.candidates[0].score
                    best_target_tpl = t_res.candidates[0].template
                    best_target_ambiguous = t_res.ambiguous_similarity

            # Weak plain hits (< masked_threshold) cannot independently prove internal ID.
            if best_target_score < config.masked_threshold or best_target_ambiguous:
                if report is not None:
                    report.status = "unverified_identity"
                    report.reason = (
                        f"详情页目标视觉证据不足 ({best_target_score:.3f} < {config.masked_threshold:.3f})，"
                        "已拒绝自动核实（请手选）"
                    )
                return False

            if not peers:
                return True

            # 2. Evaluate peers symmetrically over the full detail_portrait_roi using the same matcher.
            reject_floor = best_target_score - config.min_score_margin

            comp_files = None
            if load_peers_at_scale is None:
                comp_files = []
                for peer in peers:
                    peer_owned, _ = collect_unique_servant_face_files(
                        peer, self._face_dir, self._face_base_dir, catalog=catalog, strict=True
                    )
                    if not peer_owned:
                        raise FileNotFoundError(f"易混淆从者 {peer.get('id')} 缺少可用对照头像资源")
                    comp_files.extend(peer_owned)
                comp_files = list(dict.fromkeys(comp_files))

            for sc in scales_to_check:
                if load_peers_at_scale is not None:
                    c_tpls = load_peers_at_scale(sc)
                else:
                    c_tpls, _ = load_scaled_portraits(
                        comp_files, self._face_dir, self._face_base_dir,
                        self.sx * sc, self.sy * sc, strict=True,
                    )
                if not c_tpls:
                    continue
                cluster_r = max(16, int(round(48 * sc)))
                c_res = find_portrait_candidates(
                    detail_img,
                    c_tpls,
                    roi=config.detail_portrait_roi,
                    sx=self.sx,
                    sy=self.sy,
                    plain_threshold=reject_floor,
                    masked_threshold=reject_floor,
                    cluster_radius_px=cluster_r,
                    min_score_margin=0.0,
                    runner_up_floor=reject_floor,
                    mask_fn=portrait_mask,
                )
                if c_res.candidates:
                    best_c = c_res.candidates[0].score
                    cname = c_res.candidates[0].template
                    if report is not None:
                        report.status = "unverified_identity"
                        report.reason = (
                            f"详情页目标 ({best_target_score:.3f}, {best_target_tpl}) 与同名/易混淆从者 "
                            f"({best_c:.3f}, {cname}) 区分度不足 {config.min_score_margin:.2f}，已拒绝核实"
                        )
                    return False
            return True
        finally:
            self._recognition_ms += (time.perf_counter() - t0) * 1000.0

    def _verify_identity(
        self, servant, config, report,
        *, templates=(), same_name_peers=(), confusable_peers=(),
        load_confusable_at_scale=None, face_files=(), catalog=None,
    ):
        patterns_card = servant_name_patterns(servant, include_card_name=True)
        patterns_profile = servant_name_patterns(servant, include_card_name=False)
        if not patterns_profile:
            report.status = "unverified_identity"
            report.reason = "目标从者缺少中文/日文姓名，无法核验选中结果"
            return False
        detail_img = self._wait_for_detail_page(config)
        if self._stopping():
            report.status, report.reason = "stopped", "任务已取消"
            return False
        if detail_img is None:
            report.status = "unverified_identity"
            report.reason = "选人后未能确认进入主动技能详情页，无法核验目标身份"
            return False

        name_source = None
        verified_frame = None
        if self._reco(CARD_NAME_NODE, detail_img, {
            CARD_NAME_NODE: {"recognition": {"param": {"expected": patterns_card}}}
        }):
            name_source = "card_name"
            verified_frame = detail_img
        else:
            # 卡面小字不可读时回退资料页大字姓名；姓名不符时保留资料页现场并停止。
            if not self._run_step(
                "技能选人-打开从者资料", "技能选人-从者资料就绪",
                reset=("技能选人-长按从者资料",),
            ):
                if self._stopping():
                    report.status, report.reason = "stopped", "任务已取消"
                else:
                    report.status = "unverified_identity"
                    report.reason = "卡面姓名未命中且无法打开从者资料页进行复核"
                return False
            profile_img = self._shot()
            if self._stopping():
                report.status, report.reason = "stopped", "任务已取消"
                return False
            if profile_img is None or not self._reco(PROFILE_NAME_NODE, profile_img, {
                PROFILE_NAME_NODE: {"recognition": {"param": {"expected": patterns_profile}}}
            }):
                report.status = "unverified_identity"
                report.reason = f"资料页姓名未能确认目标为 {servant['name']}({servant['id']})，已保留现场停止"
                return False
            if not self._run_step(
                "技能选人-关闭从者资料", "技能选人-从者资料已关闭",
                reset=("技能选人-执行关闭从者资料", "技能选人-复核资料关闭按钮"),
            ):
                if self._stopping():
                    report.status, report.reason = "stopped", "任务已取消"
                else:
                    report.status = "unverified_identity"
                    report.reason = "资料页已核对姓名，但未能确认关闭资料并返回主动技能详情页"
                return False
            name_source = "profile_name"
            # Do not reuse the pre-profile detail_img for F2 level reading; capture a fresh
            # post-profile detail frame and positively bind it to the target servant.
            post_profile_img = self._shot()
            if self._stopping():
                report.status, report.reason = "stopped", "任务已取消"
                return False
            if post_profile_img is not None and self._is_skill_detail(post_profile_img):
                if same_name_peers:
                    verified_frame = post_profile_img
                elif self._reco(CARD_NAME_NODE, post_profile_img, {
                    CARD_NAME_NODE: {"recognition": {"param": {"expected": patterns_card}}}
                }) or self._verify_detail_portrait_against_peers(
                    post_profile_img, templates, confusable_peers, config, None,
                    face_files=face_files, catalog=catalog,
                    load_peers_at_scale=load_confusable_at_scale,
                ):
                    verified_frame = post_profile_img

        if same_name_peers:
            if verified_frame is None or not self._verify_detail_portrait_against_peers(
                verified_frame, templates, same_name_peers, config, report,
                face_files=face_files, catalog=catalog,
            ):
                if report.status != "unverified_identity":
                    report.status = "unverified_identity"
                    report.reason = "存在同名从者，资料页返回后未能重新绑定详情帧，已拒绝核实"
                return False
            self.verified_detail_image = verified_frame
            report.identity_verified = True
            report.identity_source = f"{name_source}+detail_portrait"
            return True

        self.verified_detail_image = verified_frame
        report.identity_verified = True
        report.identity_source = name_source
        return True

    def _disambiguate_candidates(
        self, frame, candidates, confusable_peers, competitor_templates, config,
        *, mask_fn=skill_portrait_mask, scale=None,
    ):
        """Compare matched candidates against confusable same-name / alias-conflict peers.

        Returns (kept_candidates, is_ambiguous, reason).
        - If a competitor scores clearly higher on a card patch, that card is a different
          servant and is excluded (0 clicks).
        - If a competitor is within min_score_margin of the target, or a same-name peer
          lacks templates for comparison while target only had a weak plain match,
          rejects as ambiguous (0 clicks).
        """
        if not candidates or not confusable_peers:
            return list(candidates), False, ""
        if not competitor_templates:
            # Same-name / alias peers exist, but none had templates to compare against.
            for cand in candidates:
                if not cand.masked and cand.score < config.masked_threshold:
                    return [], True, "存在同名或冲突从者且缺少对照头像，无法仅凭低分普通匹配确认内部 ID"
            return list(candidates), False, ""

        kept = []
        active_scale = self.card_scale if scale is None else scale
        patch_radius = max(48, int(round(110 * active_scale)))
        t0 = time.perf_counter()
        try:
            for cand in candidates:
                comp_score, comp_tpl, comp_masked = score_templates_near_point(
                    frame,
                    competitor_templates,
                    cand.x,
                    cand.y,
                    sx=self.sx,
                    sy=self.sy,
                    patch_radius_px=patch_radius,
                    masked_threshold=config.masked_threshold,
                    mask_fn=mask_fn,
                )
                comp_threshold = config.masked_threshold if comp_masked else config.plain_threshold
                if comp_score >= cand.score + config.min_score_margin and comp_score >= comp_threshold:
                    # Clearly a different confusable servant (e.g. Assassin vs Caster same-name).
                    continue
                if comp_score >= cand.score - config.min_score_margin:
                    return (
                        [],
                        True,
                        f"候选 ({cand.score:.3f}, {cand.template}) 与同名/冲突从者 ({comp_score:.3f}, {comp_tpl}) "
                        f"分差不足 {config.min_score_margin:.2f}，已拒绝选择",
                    )
                kept.append(cand)
        finally:
            self._recognition_ms += (time.perf_counter() - t0) * 1000.0
        return kept, False, ""

    def _same_card_after_scroll(self, prev_img, curr_img, prev_rec, curr_cand, config):
        shift = estimate_vertical_scroll(prev_img, curr_img, config.list_roi, self.sx, self.sy)
        if shift is None:
            return False
        dy, _score = shift
        dx_ok = abs(curr_cand.x - prev_rec.x) <= max(12, self._px(24))
        dy_ok = abs((curr_cand.y + dy) - prev_rec.y) <= max(12, self._py(28))
        return dx_ok and dy_ok

    def _verify_same_card_continuity(
        self, last_hit_image, last_hit_rec, confirm_frame, target, templates, *, scrolled
    ):
        """Verify confirm_frame's candidate is still the same physical copy seen in last_hit_rec.

        Enforces:
        1. Horizontal column invariant (vertical scrolling never changes column x).
        2. Vertical slot invariant when no scrollback occurred; allows vertical drift after scrollback.
        3. Appearance continuity via both canonical template equivalence (allowing pixel-identical
           templates without blindly equating different ascension stages) and direct masked
           card-patch correlation against last_hit_image.
        """
        dx_tol = max(12, self._px(24))
        dy_tol = max(12, self._py(28))
        if abs(target.x - last_hit_rec.x) > dx_tol:
            return False, (
                f"操作前复核发现候选换列 ({last_hit_rec.x},{last_hit_rec.y}) → "
                f"({target.x},{target.y})，无法确认同一副本，已取消操作"
            )
        if not scrolled and abs(target.y - last_hit_rec.y) > dy_tol:
            return False, (
                f"未翻页情况下候选纵向位置突变 ({last_hit_rec.x},{last_hit_rec.y}) → "
                f"({target.x},{target.y})，已取消操作"
            )

        # If the winning deduplicated template changed, verify whether the original template
        # matches the confirm card equally well (pixel-equivalent / tie) or strictly worse
        # (different ascension/costume copy).
        if target.template != last_hit_rec.template:
            tpl_map = {name: img for name, img in templates}
            orig_tpl = tpl_map.get(last_hit_rec.template)
            new_tpl = tpl_map.get(target.template)
            if orig_tpl is None or new_tpl is None:
                return False, "操作前复核模板无法对应原候选，已取消操作"
            t0 = time.perf_counter()
            patch_radius = max(48, int(round(110 * self.card_scale)))
            orig_score, _, _ = score_templates_near_point(
                confirm_frame, [(last_hit_rec.template, orig_tpl)], target.x, target.y,
                sx=self.sx, sy=self.sy, patch_radius_px=patch_radius, mask_fn=skill_portrait_mask,
            )
            new_score, _, _ = score_templates_near_point(
                confirm_frame, [(target.template, new_tpl)], target.x, target.y,
                sx=self.sx, sy=self.sy, patch_radius_px=patch_radius, mask_fn=skill_portrait_mask,
            )
            self._recognition_ms += (time.perf_counter() - t0) * 1000.0
            if new_score - orig_score > 0.005:
                return False, (
                    f"操作前复核发现候选外观变化 ({last_hit_rec.template}={orig_score:.4f} vs "
                    f"{target.template}={new_score:.4f})，疑似不同再临/灵衣副本，已取消操作"
                )

        # Direct masked card-patch comparison between last_hit_image and confirm_frame.
        if last_hit_image is not None and confirm_frame is not None:
            half_w = max(20, self._px(79 * self.card_scale))
            half_h = max(20, self._py(79 * self.card_scale))
            lh, lw = last_hit_image.shape[:2]
            ch, cw = confirm_frame.shape[:2]
            lx0, ly0 = max(0, last_hit_rec.x - half_w), max(0, last_hit_rec.y - half_h)
            lx1, ly1 = min(lw, last_hit_rec.x + half_w), min(lh, last_hit_rec.y + half_h)
            patch = last_hit_image[ly0:ly1, lx0:lx1]
            ph, pw = patch.shape[:2]
            pad_x = max(8, self._px(16))
            pad_y = max(8, self._py(16))
            cx0 = max(0, target.x - (last_hit_rec.x - lx0) - pad_x)
            cy0 = max(0, target.y - (last_hit_rec.y - ly0) - pad_y)
            cx1 = min(cw, cx0 + pw + 2 * pad_x)
            cy1 = min(ch, cy0 + ph + 2 * pad_y)
            region = confirm_frame[cy0:cy1, cx0:cx1]
            if ph >= 32 and pw >= 32 and region.shape[0] >= ph and region.shape[1] >= pw:
                t0 = time.perf_counter()
                if ph == pw:
                    res = cv2.matchTemplate(region, patch, cv2.TM_CCOEFF_NORMED, mask=skill_portrait_mask(pw, ph))
                    res[~np.isfinite(res)] = -1.0
                else:
                    res = cv2.matchTemplate(region, patch, cv2.TM_CCOEFF_NORMED)
                _, patch_score, _, _ = cv2.minMaxLoc(res)
                self._recognition_ms += (time.perf_counter() - t0) * 1000.0
                if float(patch_score) < 0.90:
                    return False, (
                        f"操作前复核卡面视觉连续性不足 (score={patch_score:.4f} < 0.90)，已取消操作"
                    )
        return True, ""

    def _scroll_to_page(self, target_page, last_page, config, report):
        """Navigate back to target_page after scanning forward to check duplicates."""
        if last_page == target_page:
            return True
        if target_page == 0 and last_page > 0:
            # Reuse the calibrated top-reset node directly for page-0 targets instead of
            # swiping back page-by-page; caller still re-verifies candidate continuity.
            return self._run_step(
                "技能选人-列表回顶", "技能选人-列表回顶完成",
                reset=("技能选人-列表回顶执行",),
            )
        if last_page > target_page:
            steps = last_page - target_page
            for _ in range(steps):
                if not self._run_step("技能选人-列表上滑", "技能选人-列表上滑执行",
                                      reset=("技能选人-列表上滑执行",)):
                    return False
                report.swipes += 1
            return True
        return False

    def _select_and_verify(
        self, servant, unique_hit, is_current, config, report,
        *, templates=(), same_name_peers=(), confusable_peers=(),
        load_confusable_at_scale=None, face_files=(), catalog=None,
    ):
        if is_current:
            ok = self._run_step(
                "技能选人-关闭列表", "技能选人-关闭列表执行",
                reset=("技能选人-关闭列表执行",),
            )
            if not ok:
                report.status = "stopped" if self._stopping() else "error"
                report.reason = "任务已取消" if self._stopping() else "关闭选人列表以保留当前选中从者失败"
                return False
            if not self._verify_identity(
                servant, config, report,
                templates=templates, same_name_peers=same_name_peers, confusable_peers=confusable_peers,
                load_confusable_at_scale=load_confusable_at_scale,
                face_files=face_files, catalog=catalog,
            ):
                return False
            report.status = "already_selected"
            report.reason = f"目标 {servant['name']}({servant['id']}) 已是当前选中从者，已保留选择并完成身份核验"
            return True

        ok = self._run_step(
            "技能选人-点击候选", "技能选人-点击候选执行",
            reset=("技能选人-点击候选执行",),
            override={
                "技能选人-点击候选执行": {
                    "action": {"param": {"target": [unique_hit.x, unique_hit.y, 1, 1]}}
                }
            },
        )
        if not ok:
            report.status = "stopped" if self._stopping() else "error"
            report.reason = "任务已取消" if self._stopping() else "点击唯一候选失败"
            return False
        report.candidate_clicks += 1
        if not self._verify_identity(
            servant, config, report,
            templates=templates, same_name_peers=same_name_peers, confusable_peers=confusable_peers,
            load_confusable_at_scale=load_confusable_at_scale,
            face_files=face_files, catalog=catalog,
        ):
            return False
        report.status = "selected"
        report.reason = f"已唯一选中并核验 {servant['name']}({servant['id']})"
        return True

    def run_selection(self, attach):
        started_at = time.perf_counter()
        self._screenshots = 0
        self._recognition_ms = 0.0
        self.verified_detail_image = None
        report = SelectionReport(status="error", reason="未开始")
        try:
            list_node = self._context.get_node_data(LIST_READY_NODE) or {}
            default_roi = (list_node.get("attach") or {}).get("list_roi")
            detail_node = self._context.get_node_data(DETAIL_READY_NODE) or {}
            default_detail_roi = (detail_node.get("attach") or {}).get("detail_portrait_roi")
            try:
                config = parse_skill_select_config(
                    attach, list_roi=default_roi, detail_portrait_roi=default_detail_roi
                )
            except ValueError as exc:
                report.status, report.reason = "invalid_target", str(exc)
                return self._finish(report, started_at)
            report.servant_id = config.servant_id

            catalog = self._catalog if self._catalog is not None else load_servant_catalog()
            servant = resolve_servant(config.servant_id, catalog=catalog)
            if servant is None:
                # 明确提示图鉴号与内部 ID 的区别，拒绝猜选。
                by_col = [s for s in (catalog.get("servants") or [])
                          if str(s.get("collection_no")) == config.servant_id]
                if by_col:
                    hint = f"；发现图鉴号={config.servant_id} 对应内部 ID={by_col[0]['id']}({by_col[0]['name']})，请显式传内部 ID"
                else:
                    hint = ""
                report.status = "invalid_target"
                report.reason = f"目录中未找到内部 ID={config.servant_id} 的从者{hint}"
                return self._finish(report, started_at)
            report.collection_no = servant.get("collection_no")
            report.servant_name = servant.get("name", "")

            # 0. Fail closed before any screenshot, hit-count reset, or network-retry wait
            # if list layout is uncalibrated or required lookalike index is missing/malformed.
            top_node = self._context.get_node_data(LIST_TOP_NODE) or {}
            calibrated, cal_reason = is_list_layout_calibrated(list_node, top_node)
            if not calibrated:
                report.status = "ambiguous"
                report.reason = cal_reason
                return self._finish(report, started_at)
            same_name_peers = find_same_name_servants(servant, catalog)
            confusable_peers = find_confusable_servants(servant, catalog)

            # Clear stale retry counters from previous runs on the same AgentServer.
            for node_name in ("搓丸子网络-重试", NETWORK_EXHAUSTED_NODE):
                self._context.clear_hit_count(node_name)

            # 1. Verify active skill servant selection page before loading/filtering/clicking.
            image = self._wait_for_skill_list(config, report)
            if image is None:
                return self._finish(report, started_at)

            # 2. Optional class/rarity filter (opt-in until CN skill list filter UI is verified).
            if config.apply_filter:
                try:
                    filter_override = self._build_filter_override(servant)
                except ValueError as exc:
                    report.status, report.reason = "invalid_target", str(exc)
                    return self._finish(report, started_at)
                if not self._run_step(
                    "强化从者-筛选准备", "强化从者-筛选完成",
                    reset=("强化从者-已在强化从者-点击缩放按钮", "强化从者-删除活动筛选点击"),
                    override=filter_override,
                ):
                    report.status = "stopped" if self._stopping() else "error"
                    report.reason = "任务已取消" if self._stopping() else "技能列表筛选未确认完成，已停止"
                    return self._finish(report, started_at)
                image = None

            # 3. Reset list to top and verify top-of-list guard on the same frame reused as page 0.
            if not self._run_step("技能选人-列表回顶", "技能选人-列表回顶完成",
                                  reset=("技能选人-列表回顶执行",)):
                report.status = "stopped" if self._stopping() else "error"
                report.reason = "任务已取消" if self._stopping() else "未能将技能选人列表复位到顶部，已停止"
                return self._finish(report, started_at)
            top_img = self._shot()
            if top_img is None or self._stopping():
                report.status = "stopped" if self._stopping() else "error"
                report.reason = "任务已取消" if self._stopping() else "回顶核验截图失败"
                return self._finish(report, started_at)
            if not self._is_skill_list(top_img):
                report.status = "stopped" if self._stopping() else "wrong_page"
                report.reason = "任务已取消" if self._stopping() else "回顶后页面不再是主动技能选人列表，已停止"
                return self._finish(report, started_at)
            if not self._reco(LIST_TOP_NODE, top_img):
                report.status = "stopped" if self._stopping() else "ambiguous"
                report.reason = (
                    "任务已取消"
                    if self._stopping()
                    else "回顶后未能确认列表位于顶部，无法排除上方存在多副本，已停止（请手动回到顶部或手选）"
                )
                return self._finish(report, started_at)
            image = top_img
            reused_verified_frame = True

            # 4. Detect active list icon density (read-only, zero clicks) and load ONLY target servant's
            # uniquely owned face templates at the matching pixel scale.
            # Competitor templates (small same-name / alias / precomputed lookalike set)
            # are lazy-loaded only if a candidate actually hits on screen.
            self.card_scale, _zoom_mode = detect_list_card_scale(top_img, self.sx, self.sy)
            tpl_sx = self.sx * self.card_scale
            tpl_sy = self.sy * self.card_scale
            cluster_radius = max(16, int(round(48 * self.card_scale)))
            self._init_dirs()
            t_load = time.perf_counter()
            face_files, _excluded_files = collect_unique_servant_face_files(
                servant, self._face_dir, self._face_base_dir, catalog=catalog, strict=True
            )
            templates, skipped = load_scaled_portraits(
                face_files, self._face_dir, self._face_base_dir, tpl_sx, tpl_sy, strict=True
            )
            report.template_load_ms = round((time.perf_counter() - t_load) * 1000.0, 3)
            report.templates_loaded = len(templates)
            report.templates_skipped = skipped
            if not templates:
                report.status = "error"
                report.reason = f"未找到可读取的唯一归属头像模板: {servant['id']}({servant['name']})"
                return self._finish(report, started_at)

            comp_files_cache = {"files": None}
            comp_tpls_by_scale = {}

            def load_confusable_at_scale(scale):
                key = round(float(scale), 4)
                if key not in comp_tpls_by_scale:
                    t_c = time.perf_counter()
                    if comp_files_cache["files"] is None:
                        files = []
                        for peer in confusable_peers:
                            peer_owned, _ = collect_unique_servant_face_files(
                                peer, self._face_dir, self._face_base_dir, catalog=catalog, strict=True
                            )
                            if not peer_owned:
                                raise FileNotFoundError(f"易混淆从者 {peer.get('id')} 缺少可用对照头像资源")
                            files.extend(peer_owned)
                        comp_files_cache["files"] = list(dict.fromkeys(files))
                    comp_tpls, _ = load_scaled_portraits(
                        comp_files_cache["files"],
                        self._face_dir,
                        self._face_base_dir,
                        self.sx * scale,
                        self.sy * scale,
                        strict=True,
                    )
                    report.template_load_ms = round(
                        report.template_load_ms + (time.perf_counter() - t_c) * 1000.0, 3
                    )
                    comp_tpls_by_scale[key] = comp_tpls
                return comp_tpls_by_scale[key]

            def get_competitors():
                return load_confusable_at_scale(self.card_scale)

            # 5. Bounded single-direction scan with same-frame and cross-page ambiguity rejection.
            tracker = ListScrollTracker(roi=config.list_roi, allow_reverse=False)
            unique_hit = None
            unique_is_current = False
            last_hit_image = None
            last_hit_rec = None
            last_hit_scroll_depth = None
            last_hit_frame_idx = None
            continuity_broken = False
            prev_frame = None
            scroll_depth = 0
            reached_bottom = False

            for page_index in range(config.max_pages):
                if self._stopping():
                    report.status, report.reason = "stopped", "任务已取消"
                    return self._finish(report, started_at)
                retries_before = self._context.get_hit_count("搓丸子网络-重试")
                network_ok = self._run_step("搓丸子网络-等待恢复", "搓丸子网络-界面无通信弹窗")
                if self._stopping():
                    report.status, report.reason = "stopped", "任务已取消"
                    return self._finish(report, started_at)
                if not network_ok:
                    report.status = "error"
                    report.reason = "等待网络恢复未确认完成，已停止（避免基于未恢复画面继续扫描或操作）"
                    return self._finish(report, started_at)
                network_retried = self._context.get_hit_count("搓丸子网络-重试") != retries_before
                if network_retried:
                    if page_index > 0:
                        report.status = "ambiguous"
                        report.reason = "翻页扫描期间发生网络重试，无法保证跨页扫描连续性，已停止"
                        return self._finish(report, started_at)
                    image = None
                    reused_verified_frame = False

                reusing = page_index == 0 and image is not None
                frame = image if reusing else self._shot()
                image = None
                if frame is None:
                    report.status = "stopped" if self._stopping() else "error"
                    report.reason = "任务已取消" if self._stopping() else "翻页过程中截图失败"
                    return self._finish(report, started_at)
                if not (reusing and reused_verified_frame):
                    is_list = self._is_skill_list(frame)
                    if self._stopping():
                        report.status, report.reason = "stopped", "任务已取消"
                        return self._finish(report, started_at)
                    if not is_list:
                        report.status = "wrong_page"
                        report.reason = "查找期间页面发生切换或被遮挡，已停止"
                        return self._finish(report, started_at)
                    if page_index == 0 and network_retried:
                        if not self._reco(LIST_TOP_NODE, frame):
                            report.status = "stopped" if self._stopping() else "ambiguous"
                            report.reason = (
                                "任务已取消"
                                if self._stopping()
                                else "首屏网络恢复后列表不再位于顶部，无法排除上方存在多副本，已停止"
                            )
                            return self._finish(report, started_at)
                        new_scale, _ = detect_list_card_scale(frame, self.sx, self.sy)
                        if abs(new_scale - self.card_scale) > 0.01:
                            report.status = "ambiguous"
                            report.reason = (
                                f"首屏网络恢复后列表缩放档位发生变化 ({self.card_scale:.4f} → {new_scale:.4f})，已停止"
                            )
                            return self._finish(report, started_at)
                reused_verified_frame = False

                pixel_identical = (
                    prev_frame is not None
                    and frame.shape == prev_frame.shape
                    and int(cv2.absdiff(frame, prev_frame).max()) <= 1
                )
                tracker.observe(frame)
                if tracker.stable >= tracker.stable_limit:
                    reached_bottom = True
                    # Even on the bottom-confirming frame, still inspect if pixels changed locally.
                    if pixel_identical:
                        break

                if page_index > 0 and tracker.stable == 0:
                    scroll_depth += 1
                if page_index == 0 or not pixel_identical:
                    if page_index == 0 or tracker.stable == 0:
                        report.pages_scanned += 1
                    t_match = time.perf_counter()
                    result = find_portrait_candidates(
                        frame,
                        templates,
                        roi=config.list_roi,
                        sx=self.sx,
                        sy=self.sy,
                        plain_threshold=config.plain_threshold,
                        masked_threshold=config.masked_threshold,
                        cluster_radius_px=cluster_radius,
                        min_score_margin=config.min_score_margin,
                        mask_fn=skill_portrait_mask,
                    )
                    self._recognition_ms += (time.perf_counter() - t_match) * 1000.0

                    if result.candidates and confusable_peers:
                        kept, peer_ambiguous, peer_reason = self._disambiguate_candidates(
                            frame, result.candidates, confusable_peers, get_competitors(), config
                        )
                    else:
                        kept, peer_ambiguous, peer_reason = list(result.candidates), False, ""
                    if peer_ambiguous:
                        report.status = "ambiguous"
                        report.reason = f"第 {scroll_depth + 1} 页：{peer_reason}"
                        return self._finish(report, started_at)

                    if len(kept) > 1 or (len(kept) == 1 and result.ambiguous_similarity):
                        for cand in kept:
                            report.candidates_seen.append(CandidateRecord(
                                page=scroll_depth, score=round(cand.score, 4),
                                x=cand.x, y=cand.y, template=cand.template, masked=cand.masked,
                            ))
                        report.status = "ambiguous"
                        if len(kept) > 1:
                            report.reason = (
                                f"第 {scroll_depth + 1} 页出现 {len(kept)} 个命中候选"
                                "（可能为多副本、同名或相似头像），已拒绝选择"
                            )
                        else:
                            report.reason = (
                                f"第 {scroll_depth + 1} 页最佳候选 ({result.best_score:.3f}) 与次佳候选 "
                                f"({result.runner_up_score:.3f}) 分差不足 {config.min_score_margin:.2f}，已拒绝选择"
                            )
                        return self._finish(report, started_at)

                    if len(kept) == 0:
                        if unique_hit is not None:
                            # Target left the viewport on a real non-identical frame;
                            # any future hit cannot be merged as a continuous overlap.
                            continuity_broken = True
                    elif len(kept) == 1:
                        cand = kept[0]
                        is_current = self._is_already_selected(frame, cand)
                        rec = CandidateRecord(
                            page=scroll_depth, score=round(cand.score, 4),
                            x=cand.x, y=cand.y, template=cand.template,
                            masked=cand.masked, is_current=is_current,
                        )
                        if unique_hit is None:
                            unique_hit = cand
                            unique_is_current = is_current
                            last_hit_rec = rec
                            last_hit_image = frame
                            last_hit_scroll_depth = scroll_depth
                            last_hit_frame_idx = page_index
                            report.candidates_seen.append(rec)
                        elif continuity_broken or page_index != last_hit_frame_idx + 1:
                            report.candidates_seen.append(rec)
                            report.status = "ambiguous"
                            report.reason = (
                                f"跨页检测到多个疑似副本（第 {report.candidates_seen[0].page + 1} 页与"
                                f"第 {scroll_depth + 1} 页，期间存在无目标断链），已拒绝选择"
                            )
                            return self._finish(report, started_at)
                        elif tracker.stable > 0 and last_hit_scroll_depth == scroll_depth:
                            same_copy, continuity_reason = self._verify_same_card_continuity(
                                last_hit_image, last_hit_rec, frame, cand, templates, scrolled=False
                            )
                            if same_copy:
                                last_hit_rec = rec
                                last_hit_image = frame
                                last_hit_frame_idx = page_index
                                unique_is_current = unique_is_current or is_current
                            else:
                                report.candidates_seen.append(rec)
                                report.status = "ambiguous"
                                report.reason = continuity_reason
                                return self._finish(report, started_at)
                        elif (
                            last_hit_scroll_depth is not None
                            and scroll_depth == last_hit_scroll_depth + 1
                            and self._same_card_after_scroll(last_hit_image, frame, last_hit_rec, cand, config)
                        ):
                            same_copy, continuity_reason = self._verify_same_card_continuity(
                                last_hit_image, last_hit_rec, frame, cand, templates, scrolled=True
                            )
                            if same_copy:
                                last_hit_rec = rec
                                last_hit_image = frame
                                last_hit_scroll_depth = scroll_depth
                                last_hit_frame_idx = page_index
                                unique_is_current = unique_is_current or is_current
                            else:
                                report.candidates_seen.append(rec)
                                report.status = "ambiguous"
                                report.reason = continuity_reason
                                return self._finish(report, started_at)
                        else:
                            report.candidates_seen.append(rec)
                            report.status = "ambiguous"
                            report.reason = (
                                f"跨页检测到多个疑似副本（第 {report.candidates_seen[0].page + 1} 页与"
                                f"第 {scroll_depth + 1} 页，不满足相邻连续重叠条件），已拒绝选择"
                            )
                            return self._finish(report, started_at)
                elif unique_hit is not None and not continuity_broken and page_index == last_hit_frame_idx + 1:
                    # Pixel-identical frame keeps continuity at the same frame.
                    last_hit_frame_idx = page_index

                prev_frame = frame
                if reached_bottom or page_index + 1 >= config.max_pages:
                    break
                if not self._run_step("技能选人-列表下滑", "技能选人-列表下滑执行",
                                      reset=("技能选人-列表下滑执行",)):
                    report.status = "stopped" if self._stopping() else "error"
                    report.reason = "任务已取消" if self._stopping() else "技能选人列表翻页失败"
                    return self._finish(report, started_at)
                report.swipes += 1

            if unique_hit is None:
                report.status = "not_found"
                if reached_bottom:
                    report.reason = f"已确认到达列表底部，未找到 {servant['name']}({servant['id']})"
                else:
                    report.reason = (
                        f"已达最大翻页上限 ({config.max_pages} 页，未确认到底)，"
                        f"未找到 {servant['name']}({servant['id']})"
                    )
                return self._finish(report, started_at)

            if not reached_bottom:
                report.status = "ambiguous"
                report.reason = (
                    f"虽在第 {report.candidates_seen[0].page + 1} 页命中候选，但达到最大翻页上限 "
                    f"({config.max_pages} 页) 仍未确认列表底部，无法排除后续页存在多副本"
                )
                return self._finish(report, started_at)

            # Both selected and already_selected branches share the same pre-action recheck.
            if not self._scroll_to_page(last_hit_scroll_depth, scroll_depth, config, report):
                report.status = "stopped" if self._stopping() else "error"
                report.reason = "任务已取消" if self._stopping() else "返回唯一候选所在页失败，未执行选人操作"
                return self._finish(report, started_at)

            scrolled_back = last_hit_scroll_depth != scroll_depth
            max_relocate_swipes = 2 if scrolled_back else 0
            confirm_frame = None
            recheck = None
            recheck_kept = []
            recheck_peer_ambiguous = False
            recheck_peer_reason = ""
            for adjust_idx in range(max_relocate_swipes + 1):
                if adjust_idx > 0:
                    if not self._run_step(
                        "技能选人-列表下滑", "技能选人-列表下滑执行",
                        reset=("技能选人-列表下滑执行",),
                    ):
                        report.status = "stopped" if self._stopping() else "error"
                        report.reason = "任务已取消" if self._stopping() else "操作前微调翻页失败，未执行选人操作"
                        return self._finish(report, started_at)
                    report.swipes += 1
                confirm_frame = self._shot()
                if confirm_frame is None or self._stopping():
                    report.status = "stopped" if self._stopping() else "error"
                    report.reason = "任务已取消" if self._stopping() else "操作前复核截图失败"
                    return self._finish(report, started_at)
                is_list = self._is_skill_list(confirm_frame)
                if self._stopping():
                    report.status, report.reason = "stopped", "任务已取消"
                    return self._finish(report, started_at)
                if not is_list:
                    report.status = "wrong_page"
                    report.reason = "操作前复核发现页面变化或遮挡，未执行选人操作"
                    return self._finish(report, started_at)
                t_recheck = time.perf_counter()
                recheck = find_portrait_candidates(
                    confirm_frame,
                    templates,
                    roi=config.list_roi,
                    sx=self.sx,
                    sy=self.sy,
                    plain_threshold=config.plain_threshold,
                    masked_threshold=config.masked_threshold,
                    cluster_radius_px=cluster_radius,
                    min_score_margin=config.min_score_margin,
                    mask_fn=skill_portrait_mask,
                )
                self._recognition_ms += (time.perf_counter() - t_recheck) * 1000.0
                if recheck.candidates and confusable_peers:
                    recheck_kept, recheck_peer_ambiguous, recheck_peer_reason = self._disambiguate_candidates(
                        confirm_frame, recheck.candidates, confusable_peers, get_competitors(), config
                    )
                else:
                    recheck_kept, recheck_peer_ambiguous, recheck_peer_reason = list(recheck.candidates), False, ""
                if recheck_peer_ambiguous or recheck.ambiguous_similarity or len(recheck_kept) > 0:
                    break
            if recheck_peer_ambiguous or len(recheck_kept) != 1 or recheck.ambiguous_similarity:
                report.status = "ambiguous"
                report.reason = recheck_peer_reason or "操作前未能唯一复核目标位置，已取消操作"
                return self._finish(report, started_at)
            target = recheck_kept[0]
            same_copy, continuity_reason = self._verify_same_card_continuity(
                last_hit_image,
                last_hit_rec,
                confirm_frame,
                target,
                templates,
                scrolled=scrolled_back,
            )
            if not same_copy:
                report.status = "ambiguous"
                report.reason = continuity_reason
                return self._finish(report, started_at)
            target_is_current = self._is_already_selected(confirm_frame, target)
            if unique_is_current and not target_is_current:
                report.status = "ambiguous"
                report.reason = "原已选候选在操作前复核时失去已选标志，已取消关闭列表"
                return self._finish(report, started_at)
            self._select_and_verify(
                servant, target, target_is_current, config, report,
                templates=templates, same_name_peers=same_name_peers, confusable_peers=confusable_peers,
                load_confusable_at_scale=load_confusable_at_scale,
                face_files=face_files, catalog=catalog,
            )
            return self._finish(report, started_at)

        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            report.status = "error"
            report.reason = f"必要资源或配置异常: {exc}"
            mfaalog.error(f"[技能选人] {report.reason}")
            return self._finish(report, started_at)
        except Exception as exc:
            report.status = "error"
            report.reason = f"未预期异常: {exc}"
            mfaalog.error(f"[技能选人] {report.reason}\n{traceback.format_exc()}")
            return self._finish(report, started_at)


@AgentServer.custom_action("verify_skill_servant_selection")
class VerifySkillServantSelection(CustomAction):
    """CustomAction wrapper for the isolated F1 validation pipeline."""

    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        node = context.get_node_data(argv.node_name) or {}
        attach = node.get("attach") or {}
        selector = SkillServantSelector(context.clone())
        report = selector.run_selection(attach)
        mfaalog.info(
            f"[技能选人] status={report.status} id={report.servant_id} "
            f"tpl={report.templates_loaded} shots={report.screenshots} "
            f"pages={report.pages_scanned} swipes={report.swipes} clicks={report.candidate_clicks} "
            f"verified={report.identity_verified}({report.identity_source}) "
            f"load={report.template_load_ms}ms reco={report.recognition_ms}ms total={report.elapsed_ms}ms "
            f"model={report.model_calls} uploads={report.image_uploads} reason={report.reason}"
        )
        return CustomAction.RunResult(success=report.succeeded)


TARGET_LEVEL_NODE_PAIRS = (
    ("自动强化-等级识别1-1", "自动强化-等级识别1-2"),
    ("自动强化-等级识别2-1", "自动强化-等级识别2-2"),
    ("自动强化-等级识别3-1", "自动强化-等级识别3-2"),
)


@dataclass(frozen=True)
class SkillUpgradePrecheckPlan:
    servant_id: str
    expected_levels: tuple[int | str, int | str, int | str]
    target_levels: tuple[int, int, int]
    planned_upgrades: tuple[tuple[int, int, int], ...]


@dataclass
class SkillUpgradePrecheckReport:
    status: str
    reason: str
    servant_id: str = ""
    servant_name: str = ""
    expected_levels: tuple[int | str, ...] = ()
    target_levels: tuple[int, ...] = ()
    actual_levels: tuple[int | None, ...] = ()
    raw_level_texts: tuple[str, ...] = ()
    planned_upgrades: tuple[tuple[int, int, int], ...] = ()
    identity_verified: bool = False
    identity_source: str | None = None
    levels_verified: bool = False
    ready_for_consumption: bool = False
    selection_status: str = ""
    screenshots: int = 0
    reselect_clicks: int = 0
    candidate_clicks: int = 0
    elapsed_ms: float = 0.0
    model_calls: int = 0
    image_uploads: int = 0

    @property
    def succeeded(self):
        return bool(self.status == "precheck_passed" and self.ready_for_consumption)


def _parse_expected_slot(raw, slot_idx: int) -> int | str:
    if isinstance(raw, bool) or raw is None:
        raise ValueError(f"invalid_plan: 缺少或非法的技能{slot_idx}预期起始等级: {raw!r}")
    if isinstance(raw, int):
        if 1 <= raw <= 10:
            return raw
        raise ValueError(f"invalid_plan: 技能{slot_idx}预期起始等级须在 1..10 范围内: {raw!r}")
    text = str(raw).strip().lower()
    if text == "locked":
        return "locked"
    if text in ("", "unset", "none"):
        raise ValueError(f"invalid_plan: 未提供技能{slot_idx}预期起始等级（必须显式绑定审批起点）")
    if text.isdigit():
        val = int(text)
        if 1 <= val <= 10:
            return val
    raise ValueError(f"invalid_plan: 非法的技能{slot_idx}预期起始等级: {raw!r}")


def resolve_target_levels_from_context(context, attach) -> tuple[int, int, int]:
    """Resolve 3-slot target levels strictly from official 自动强化-等级识别{1..3}-{1,2} nodes.

    Rejects any side-channel target_skill_* attach override, requires both OCR nodes per slot
    to exist with contiguous level sets 1..10, and requires both nodes to agree on target k.
    """
    for idx in (1, 2, 3):
        key = f"target_skill_{idx}"
        if key in (attach or {}):
            raise ValueError(f"invalid_plan: 禁止通过旁路字段 {key} 覆盖官方目标等级选项")
    targets = []
    for idx, (node_n1, node_n2) in enumerate(TARGET_LEVEL_NODE_PAIRS, 1):
        n1 = (context.get_node_data(node_n1) or {}) if context is not None else {}
        n2 = (context.get_node_data(node_n2) or {}) if context is not None else {}
        exp1 = ((n1.get("recognition") or {}).get("param") or {}).get("expected")
        exp2 = ((n2.get("recognition") or {}).get("param") or {}).get("expected")
        if not isinstance(exp1, list) or not exp1:
            raise ValueError(f"invalid_plan: 无法从官方选项节点 {node_n1} 解析技能{idx}目标等级")
        if not isinstance(exp2, list) or not exp2:
            raise ValueError(f"invalid_plan: 无法从官方选项节点 {node_n2} 解析技能{idx}目标等级")
        nums = []
        for item in exp1:
            s = str(item).strip()
            if not s.isdigit():
                raise ValueError(f"invalid_plan: 官方选项节点 {node_n1} 含非法等级项 {item!r}")
            v = int(s)
            if not 1 <= v <= 10:
                raise ValueError(f"invalid_plan: 官方选项节点 {node_n1} 等级越界 {v}")
            nums.append(v)
        k = min(nums)
        want1 = [str(v) for v in range(k, 11)]
        if [str(x).strip() for x in exp1] != want1:
            raise ValueError(f"invalid_plan: 官方选项节点 {node_n1} 等级集合不完整或顺序异常: {exp1!r}")
        want2 = [f"Lv. {k}/10", *[f"{v}/10" for v in range(k, 11)]]
        if [str(x).strip() for x in exp2] != want2:
            raise ValueError(f"invalid_plan: 官方选项节点 {node_n2} 与 {node_n1}(k={k}) 目标不一致: {exp2!r}")
        targets.append(k)
    return (targets[0], targets[1], targets[2])


def parse_precheck_plan(attach, *, context=None) -> SkillUpgradePrecheckPlan:
    """Validate F2 servant_id, 3-slot expected start levels, and 3-slot target levels strictly."""
    raw_id = attach.get("servant_id")
    sid = str(raw_id or "").strip()
    if not sid or not sid.isdigit() or len(sid) < 4 or int(sid) <= 0:
        raise ValueError(f"invalid_plan: servant_id 必须为明确的从者内部数字 ID（禁止 0 或占位值），当前为 {raw_id!r}")
    expected = (
        _parse_expected_slot(attach.get("expected_skill_1"), 1),
        _parse_expected_slot(attach.get("expected_skill_2"), 2),
        _parse_expected_slot(attach.get("expected_skill_3"), 3),
    )
    targets = resolve_target_levels_from_context(context, attach)
    if targets == (10, 10, 10) and attach.get("allow_all_ten") is not True:
        raise ValueError(
            "invalid_plan: 三槽目标为 10/10/10 但未显式开启「从者技能强化-确认目标全满」，拒绝默认全满"
        )
    upgrades = []
    for slot_idx, (exp, tgt) in enumerate(zip(expected, targets), 1):
        # 1 means 'do not upgrade this slot' per plan §4.
        if tgt > 1:
            if exp == "locked":
                raise ValueError(f"plan_mismatch: 技能{slot_idx}预期未解锁，禁止强化到 {tgt} 级")
            if tgt < exp:
                raise ValueError(f"plan_mismatch: 技能{slot_idx}目标等级({tgt})低于预期起始等级({exp})")
            if tgt > exp:
                upgrades.append((slot_idx, exp, tgt))
    if not upgrades:
        raise ValueError("no_upgrade_needed: 全部技能槽均已达标或设为 1（不提升），无需进入强化")
    return SkillUpgradePrecheckPlan(
        servant_id=sid,
        expected_levels=expected,
        target_levels=targets,
        planned_upgrades=tuple(upgrades),
    )


class SkillUpgradePrechecker:
    """F2 pre-consumption verifier: strict plan check + F1 selection + 3-slot read-only OCR gate."""

    def __init__(self, context, controller=None, *, catalog=None, face_dir=None, face_base_dir=None):
        self._context = context
        self._controller = controller if controller is not None else context.tasker.controller
        self._catalog = catalog
        self._face_dir = face_dir
        self._face_base_dir = face_base_dir

    def run_precheck(self, attach) -> SkillUpgradePrecheckReport:
        started_at = time.perf_counter()
        report = SkillUpgradePrecheckReport(status="error", reason="未开始")
        try:
            try:
                plan = parse_precheck_plan(attach, context=self._context)
            except ValueError as exc:
                msg = str(exc)
                if ":" in msg:
                    code, detail = msg.split(":", 1)
                    report.status = code.strip()
                    report.reason = detail.strip()
                else:
                    report.status, report.reason = "invalid_plan", msg
                report.elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 3)
                return report

            report.servant_id = plan.servant_id
            report.expected_levels = plan.expected_levels
            report.target_levels = plan.target_levels
            report.planned_upgrades = plan.planned_upgrades

            selector = SkillServantSelector(
                self._context,
                controller=self._controller,
                catalog=self._catalog,
                face_dir=self._face_dir,
                face_base_dir=self._face_base_dir,
            )
            sel_attach = dict(attach or {})
            sel_attach.setdefault("allow_reselect_from_detail", True)
            sel_report = selector.run_selection(sel_attach)
            report.servant_name = sel_report.servant_name
            report.selection_status = sel_report.status
            report.identity_verified = sel_report.identity_verified
            report.identity_source = sel_report.identity_source
            report.screenshots = sel_report.screenshots
            report.reselect_clicks = sel_report.reselect_clicks
            report.candidate_clicks = sel_report.candidate_clicks
            if not sel_report.succeeded or not sel_report.identity_verified:
                report.status = sel_report.status
                report.reason = sel_report.reason
                report.elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 3)
                return report

            # Reuse the exact detail frame on which identity was verified (zero extra shot,
            # preventing any identity/level frame drift between two different servants).
            detail_img = selector.verified_detail_image
            if selector._stopping():
                report.status, report.reason = "stopped", "任务已取消"
                report.elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 3)
                return report
            if detail_img is None:
                report.status = "unverified_levels"
                report.reason = "缺少已核验身份的详情帧，无法在同一帧核对三槽技能等级"
                report.elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 3)
                return report

            slot_states, actual, raws = read_skill_slots_readonly(
                self._context, detail_img, sx=selector.sx, sy=selector.sy, stop_check=selector._stopping
            )
            report.actual_levels = actual
            report.raw_level_texts = raws
            if selector._stopping():
                report.status, report.reason = "stopped", "任务已取消"
                report.elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 3)
                return report

            for slot_idx, (exp, state, act) in enumerate(zip(plan.expected_levels, slot_states, actual), 1):
                if exp == "locked":
                    if state == "level":
                        report.status = "level_mismatch"
                        report.reason = f"技能{slot_idx}预期未解锁，但实际读到 {act} 级，已拒绝进入强化"
                        report.elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 3)
                        return report
                    if state != "locked":
                        report.status = "unverified_levels"
                        report.reason = f"技能{slot_idx}预期未解锁，但缺少明确的未解锁识别证据（状态={state}），已拒绝进入强化"
                        report.elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 3)
                        return report
                else:
                    if state != "level" or act is None:
                        report.status = "unverified_levels"
                        report.reason = f"技能{slot_idx}预期为 {exp} 级，但当前详情页未能可信读出等级，已拒绝进入强化"
                        report.elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 3)
                        return report
                    if act != exp:
                        report.status = "level_mismatch"
                        report.reason = f"技能{slot_idx}实际等级({act})与审批预期起点({exp})不符，已拒绝进入强化"
                        report.elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 3)
                        return report

            if selector._stopping():
                report.status, report.reason = "stopped", "任务已取消"
                report.elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 3)
                return report

            report.levels_verified = True
            report.ready_for_consumption = True
            report.status = "precheck_passed"
            report.reason = (
                f"消费前核验通过：{report.servant_name}({report.servant_id}) "
                f"实际三槽={actual} 与审批起点一致，计划提升={list(plan.planned_upgrades)}（F2 零消耗停止）"
            )
            report.elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 3)
            return report
        except Exception as exc:
            report.status = "error"
            report.reason = f"F2 消费前核验未预期异常: {exc}"
            mfaalog.error(f"[技能核验] {report.reason}\n{traceback.format_exc()}")
            report.elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 3)
            return report


@AgentServer.custom_action("verify_skill_upgrade_precheck")
class VerifySkillUpgradePrecheck(CustomAction):
    """CustomAction wrapper for the F2 pre-consumption verification pipeline (zero consumption)."""

    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        node = context.get_node_data(argv.node_name) or {}
        attach = node.get("attach") or {}
        prechecker = SkillUpgradePrechecker(context.clone())
        report = prechecker.run_precheck(attach)
        mfaalog.info(
            f"[技能核验] status={report.status} id={report.servant_id} "
            f"exp={report.expected_levels} act={report.actual_levels} tgt={report.target_levels} "
            f"upgrades={report.planned_upgrades} id_ok={report.identity_verified} lvl_ok={report.levels_verified} "
            f"ready={report.ready_for_consumption} shots={report.screenshots} reselect={report.reselect_clicks} "
            f"clicks={report.candidate_clicks} total={report.elapsed_ms}ms "
            f"model={report.model_calls} uploads={report.image_uploads} reason={report.reason}"
        )
        return CustomAction.RunResult(success=report.succeeded)


@dataclass
class SkillLevelQueryReport:
    status: str
    reason: str
    servant_id: str = ""
    servant_name: str = ""
    slot_states: tuple[str, ...] = ()
    actual_levels: tuple[int | str | None, ...] = ()
    raw_level_texts: tuple[str, ...] = ()
    identity_verified: bool = False
    identity_source: str | None = None
    levels_verified: bool = False
    selection_status: str = ""
    screenshots: int = 0
    reselect_clicks: int = 0
    candidate_clicks: int = 0
    elapsed_ms: float = 0.0
    model_calls: int = 0
    image_uploads: int = 0

    @property
    def succeeded(self):
        return bool(self.status == "queried" and self.identity_verified and self.levels_verified)


class SkillLevelQuerier:
    """F2 read-only skill-level query: requires only servant_id (no expected/target levels)."""

    def __init__(self, context, controller=None, *, catalog=None, face_dir=None, face_base_dir=None):
        self._context = context
        self._controller = controller if controller is not None else context.tasker.controller
        self._catalog = catalog
        self._face_dir = face_dir
        self._face_base_dir = face_base_dir

    def run_query(self, attach) -> SkillLevelQueryReport:
        started_at = time.perf_counter()
        report = SkillLevelQueryReport(status="error", reason="未开始")
        try:
            raw_id = (attach or {}).get("servant_id")
            sid = str(raw_id or "").strip()
            if not sid or not sid.isdigit() or len(sid) < 4 or int(sid) <= 0:
                report.status = "invalid_target"
                report.reason = f"servant_id 必须为明确的从者内部数字 ID（禁止 0 或占位值），当前为 {raw_id!r}"
                report.elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 3)
                return report
            report.servant_id = sid

            selector = SkillServantSelector(
                self._context,
                controller=self._controller,
                catalog=self._catalog,
                face_dir=self._face_dir,
                face_base_dir=self._face_base_dir,
            )
            sel_attach = dict(attach or {})
            sel_attach["servant_id"] = sid
            sel_attach.setdefault("allow_reselect_from_detail", True)
            sel_report = selector.run_selection(sel_attach)
            report.servant_name = sel_report.servant_name
            report.selection_status = sel_report.status
            report.identity_verified = sel_report.identity_verified
            report.identity_source = sel_report.identity_source
            report.screenshots = sel_report.screenshots
            report.reselect_clicks = sel_report.reselect_clicks
            report.candidate_clicks = sel_report.candidate_clicks
            if not sel_report.succeeded or not sel_report.identity_verified:
                report.status = sel_report.status
                report.reason = sel_report.reason
                report.elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 3)
                return report

            detail_img = selector.verified_detail_image
            if selector._stopping():
                report.status, report.reason = "stopped", "任务已取消"
                report.elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 3)
                return report
            if detail_img is None:
                report.status = "unverified_levels"
                report.reason = "缺少已核验身份的详情帧，无法在同一帧读取三槽技能等级"
                report.elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 3)
                return report

            slot_states, actual_nums, raws = read_skill_slots_readonly(
                self._context, detail_img, sx=selector.sx, sy=selector.sy, stop_check=selector._stopping
            )
            report.slot_states = slot_states
            report.raw_level_texts = raws
            if selector._stopping():
                report.status, report.reason = "stopped", "任务已取消"
                report.elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 3)
                return report

            resolved = []
            unreadable_slots = []
            for slot_idx, (state, num) in enumerate(zip(slot_states, actual_nums), 1):
                if state == "level" and num is not None:
                    resolved.append(num)
                elif state == "locked":
                    resolved.append("locked")
                else:
                    resolved.append(None)
                    unreadable_slots.append((slot_idx, state))

            report.actual_levels = tuple(resolved)
            if unreadable_slots:
                desc = "、".join(f"技能{i}({st})" for i, st in unreadable_slots)
                report.status = "unverified_levels"
                report.reason = f"{desc}未能可信读取等级或未解锁状态，已标记未核实"
                report.elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 3)
                return report

            report.levels_verified = True
            report.status = "queried"
            levels_str = "/".join("未解锁" if v == "locked" else str(v) for v in resolved)
            report.reason = (
                f"已查询 {report.servant_name}({report.servant_id}) 三技能等级：{levels_str}（零强化、零消耗，停留在详情页）"
            )
            report.elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 3)
            return report
        except Exception as exc:
            report.status = "error"
            report.reason = f"F2 技能等级查询未预期异常: {exc}"
            mfaalog.error(f"[技能查询] {report.reason}\n{traceback.format_exc()}")
            report.elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 3)
            return report


@AgentServer.custom_action("query_skill_servant_levels")
class QuerySkillServantLevels(CustomAction):
    """CustomAction wrapper for the F2 read-only 3-slot skill level query (zero consumption)."""

    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        node = context.get_node_data(argv.node_name) or {}
        attach = node.get("attach") or {}
        querier = SkillLevelQuerier(context.clone())
        report = querier.run_query(attach)
        def _fmt_slot(v):
            if v == "locked":
                return "未解锁"
            return "未核实" if v is None else str(v)

        levels_text = "/".join(_fmt_slot(v) for v in report.actual_levels) if report.actual_levels else "未读取"
        mfaalog.progress(
            f"[技能查询] {report.servant_name or '未知'}({report.servant_id}) "
            f"status={report.status} levels={levels_text} "
            f"id_ok={report.identity_verified} lvl_ok={report.levels_verified}"
        )
        mfaalog.info(
            f"[技能查询] status={report.status} id={report.servant_id} name={report.servant_name} "
            f"levels={report.actual_levels} states={report.slot_states} "
            f"id_ok={report.identity_verified}({report.identity_source}) lvl_ok={report.levels_verified} "
            f"shots={report.screenshots} reselect={report.reselect_clicks} clicks={report.candidate_clicks} "
            f"total={report.elapsed_ms}ms model={report.model_calls} uploads={report.image_uploads} "
            f"reason={report.reason}"
        )
        return CustomAction.RunResult(success=report.succeeded)
