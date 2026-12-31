"""Isolated F1 live verification CLI for CN active-skill servant selection.

Reuses official MaaFramework binaries (via MAAFW_BINARY_PATH) and loads ONLY
the Fork's resource/base + resource/cn bundles without touching any installed
MXU directory. Structurally registers NO upgrade, confirmation, or consumption
actions.

Modes:
  --dry-check               Verify Fork base+cn resource loading offline (no ADB).
  --list-devices            List ADB devices discovered by MaaToolkit (no input).
  --probe-only              Take 1 screenshot, run read-only page/OCR/portrait probes
                            (zero clicks, zero swipes). Requires --confirm-live.
  --run --servant-id <ID>   Run F1 SkillServantSelector (zero consumption, requires
                            calibrated CN skill list layout and --confirm-live).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time

import cv2

ROOT = Path(__file__).resolve().parents[1]
for rel in ("agent", "agent/custom"):
    p = str(ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

import maa
from maa.controller import AdbController
from maa.define import LoggingLevelEnum
from maa.library import Library
from maa.resource import Resource
from maa.tasker import Tasker
from maa.toolkit import Toolkit

import servant_identity as si
import skill_select_action as sa

PROBE_NODES = (
    "强化从者-入口亮起",
    "技能选人-主动技能标题",
    "技能选人-误入其他页标志",
    "技能选人-持有从者标志",
    "强化从者-重新选择从者",
    "技能选人-选人列表就绪",
    "技能选人-详情页就绪",
    "技能选人-列表在顶部",
)


def _open_maafw():
    bin_dir = Path(os.environ.get("MAAFW_BINARY_PATH", Path(maa.__file__).parent / "bin"))
    Library.open(bin_dir)
    Tasker.set_log_dir("")
    Tasker.set_stdout_level(LoggingLevelEnum.Off)


def _load_fork_cn_resource() -> Resource:
    resource = Resource()
    for layer in ("base", "cn"):
        bundle = ROOT / "assets" / "resource" / layer
        if not resource.post_bundle(bundle).wait().succeeded:
            raise RuntimeError(f"Failed to load resource bundle: {bundle}")
    return resource


def _pick_device(address: str | None):
    devices = Toolkit.find_adb_devices()
    if not devices:
        raise RuntimeError("未发现可用 ADB 设备")
    if address:
        for dev in devices:
            if dev.address == address:
                return dev
        raise RuntimeError(f"未找到指定 ADB 设备 {address!r}，当前发现：{[d.address for d in devices]}")
    if len(devices) > 1:
        raise RuntimeError(f"发现多个 ADB 设备，请使用 --address 指定：{[d.address for d in devices]}")
    return devices[0]


def _connect(device) -> AdbController:
    controller = AdbController(
        adb_path=device.adb_path,
        address=device.address,
        screencap_methods=device.screencap_methods,
        input_methods=device.input_methods,
        config=device.config,
    )
    if not controller.post_connection().wait().succeeded:
        raise RuntimeError(f"无法连接 ADB 设备: {device.address}")
    return controller


def _is_layout_calibrated() -> bool:
    pipeline_path = ROOT / "assets" / "resource" / "base" / "pipeline" / "技能选人验证.json"
    nodes = json.loads(pipeline_path.read_text(encoding="utf-8"))
    ok, _ = sa.is_list_layout_calibrated(nodes.get(sa.LIST_READY_NODE), nodes.get(sa.LIST_TOP_NODE))
    return ok


def _probe_screen(
    tasker: Tasker,
    resource: Resource,
    controller: AdbController,
    servant_id: str | None,
    save_frame: str | None,
):
    t0 = time.perf_counter()
    raw = controller.post_screencap().wait().get()
    img = si.norm_img(raw)
    if img is None:
        raise RuntimeError("截图失败")
    h, w = img.shape[:2]
    sx, sy = w / 1280.0, h / 720.0

    if save_frame:
        out_path = Path(save_frame)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(".png", img)
        if ok:
            out_path.write_bytes(buf.tobytes())

    node_hits = {}
    card_ocr = []

    class ProbeAction(maa.custom_action.CustomAction):
        def run(self, context, argv):
            for name in PROBE_NODES:
                if name == sa.LIST_TOP_NODE:
                    top_data = context.get_node_data(name) or {}
                    if top_data.get("enabled", True) is not True or not sa._has_real_recognition(top_data):
                        node_hits[name] = {
                            "hit": False,
                            "uncalibrated": True,
                            "reason": "顶部占位节点未启用或缺少实质识别规则",
                        }
                        continue
                res = context.run_recognition(name, img)
                if res and res.hit:
                    b = res.box
                    node_hits[name] = {
                        "hit": True,
                        "box": [int(b.x), int(b.y), int(b.w), int(b.h)] if b else None,
                    }
                else:
                    node_hits[name] = {"hit": False}
            ocr_res = context.run_recognition_direct("OCR", maa.pipeline.JOCR(roi=(125, 622, 150, 24)), img)
            if ocr_res and ocr_res.all_results:
                card_ocr.extend(getattr(item, "text", "") for item in ocr_res.all_results)
            return maa.custom_action.CustomAction.RunResult(success=True)

    probe_action = ProbeAction()
    if not resource.register_custom_action("_f1_live_probe", probe_action):
        raise RuntimeError("注册只读探针回调失败")
    job = tasker.post_task("_f1_live_probe_entry", {
        "_f1_live_probe_entry": {
            "action": {"type": "Custom", "param": {"custom_action": "_f1_live_probe"}},
            "next": [],
            "on_error": [],
        }
    }).wait()
    # Keep probe_action strongly referenced until after wait().
    _ = probe_action
    if not job.succeeded or len(node_hits) != len(PROBE_NODES):
        raise RuntimeError(
            f"只读探针执行不完整: job_succeeded={job.succeeded}, nodes={len(node_hits)}/{len(PROBE_NODES)}"
        )

    portrait_info = None
    if servant_id:
        catalog = si.load_servant_catalog()
        servant = si.resolve_servant(servant_id, catalog=catalog)
        if servant is None:
            portrait_info = {"error": f"目录未找到内部 ID={servant_id}"}
        else:
            cn_dir = str(ROOT / "assets/resource/cn/image/servant_face")
            base_dir = str(ROOT / "assets/resource/base/image/servant_face")
            card_scale, zoom_mode = si.detect_list_card_scale(img, sx, sy)
            owned, excluded = si.collect_unique_servant_face_files(servant, cn_dir, base_dir, catalog=catalog)
            tpls, skipped = si.load_scaled_portraits(owned, cn_dir, base_dir, sx * card_scale, sy * card_scale)
            cluster_r = max(16, int(round(48 * card_scale)))
            res_narrow = si.find_portrait_candidates(
                img, tpls, roi=(60, 171, 935, 549), sx=sx, sy=sy,
                cluster_radius_px=cluster_r, mask_fn=si.skill_portrait_mask,
            )
            res_wide = si.find_portrait_candidates(
                img, tpls, roi=(60, 171, 1150, 549), sx=sx, sy=sy,
                cluster_radius_px=cluster_r, mask_fn=si.skill_portrait_mask,
            )
            res_detail = si.find_portrait_candidates(
                img, tpls, roi=sa.DEFAULT_DETAIL_PORTRAIT_ROI, sx=sx, sy=sy,
                cluster_radius_px=cluster_r, mask_fn=si.portrait_mask,
            )
            portrait_info = {
                "servant_id": servant["id"],
                "name": servant["name"],
                "class": servant["class"],
                "zoom_mode": zoom_mode,
                "card_scale": round(card_scale, 4),
                "templates_loaded": len(tpls),
                "templates_skipped": skipped,
                "excluded_conflicting": excluded,
                "narrow_roi_hits": [asdict(c) for c in res_narrow.candidates],
                "narrow_best_score": round(res_narrow.best_score, 4),
                "wide_roi_hits": [asdict(c) for c in res_wide.candidates],
                "wide_best_score": round(res_wide.best_score, 4),
                "detail_roi_hits": [asdict(c) for c in res_detail.candidates],
                "detail_best_score": round(res_detail.best_score, 4),
            }

    return {
        "mode": "probe_only",
        "business_succeeded": True,
        "framework_job_succeeded": bool(job.succeeded),
        "resolution": [w, h],
        "scale": [round(sx, 4), round(sy, 4)],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "nodes": node_hits,
        "card_name_roi_ocr": card_ocr,
        "portrait_probe": portrait_info,
        "model_calls": 0,
        "image_uploads": 0,
    }


def _run_live_selection(tasker: Tasker, resource: Resource, attach: dict):
    holder = {}

    class LiveF1Action(maa.custom_action.CustomAction):
        def run(self, context, argv):
            selector = sa.SkillServantSelector(context.clone())
            report = selector.run_selection(attach)
            holder["report"] = report
            return maa.custom_action.CustomAction.RunResult(success=report.succeeded)

    live_action = LiveF1Action()
    if not resource.register_custom_action("verify_skill_servant_selection", live_action):
        raise RuntimeError("注册 F1 选人回调失败")
    job = tasker.post_task("技能选人-入口", {
        "技能选人-入口": {"attach": attach},
    }).wait()
    # Keep live_action strongly referenced until after wait().
    _ = live_action
    report = holder.get("report")
    if report is None:
        raise RuntimeError("F1 选人回调未产生业务报告，拒绝判定成功")
    business_succeeded = bool(report.succeeded and report.identity_verified)
    return {
        "mode": "run",
        "framework_job_succeeded": bool(job.succeeded),
        "business_succeeded": business_succeeded,
        "selector_screenshots": report.screenshots,
        "report": asdict(report),
    }


def _build_f2_official_override(servant_id: str, expected_raw: str, target_raw: str, max_pages: int, allow_all_ten: bool):
    """Build production pipeline_override strictly from official option definitions."""
    from copy import deepcopy
    exp_parts = [p.strip().lower() for p in expected_raw.split(",")]
    tgt_parts = [p.strip() for p in target_raw.split(",")]
    if len(exp_parts) != 3 or len(tgt_parts) != 3:
        raise ValueError("--expected-levels 与 --target-levels 均须为逗号分隔的 3 项，如 8,2,2 与 9,3,2")
    spec_opts = json.loads((ROOT / "assets/options/从者技能强化-指定目标.json").read_text(encoding="utf-8"))["option"]
    goal_opts = json.loads((ROOT / "assets/options/从者技能强化.json").read_text(encoding="utf-8"))["option"]
    mode_case = next(c for c in spec_opts["从者技能强化-目标模式"]["cases"] if c["name"] == "by_id_verify")
    override = deepcopy(mode_case["pipeline_override"])
    attach = {
        "servant_id": int(servant_id) if str(servant_id).isdigit() else servant_id,
        "allow_all_ten": bool(allow_all_ten),
        "apply_filter": False,
        "reset_to_top": True,
        "verify_cross_page_duplicates": True,
        "max_pages": max_pages,
    }
    for idx, (e, t) in enumerate(zip(exp_parts, tgt_parts), 1):
        e_case = next(c for c in spec_opts[f"从者技能强化-预期技能{idx}起点"]["cases"] if c["name"] == e)
        attach.update(e_case["pipeline_override"]["技能强化核验-入口"]["attach"])
        t_case = next(c for c in goal_opts[f"技能{idx}等级"]["cases"] if c["name"] == t)
        override.update(deepcopy(t_case["pipeline_override"]))
    override["技能强化核验-入口"] = {"attach": attach}
    return override


def _run_live_f2_precheck(tasker: Tasker, resource: Resource, override: dict):
    holder = {}

    class LiveF2Action(maa.custom_action.CustomAction):
        def run(self, context, argv):
            node = context.get_node_data(argv.node_name) or {}
            attach = node.get("attach") or {}
            prechecker = sa.SkillUpgradePrechecker(context.clone())
            report = prechecker.run_precheck(attach)
            holder["report"] = report
            return maa.custom_action.CustomAction.RunResult(success=report.succeeded)

    live_action = LiveF2Action()
    if not resource.register_custom_action("verify_skill_upgrade_precheck", live_action):
        raise RuntimeError("注册 F2 消费前核验回调失败")
    job = tasker.post_task("自动强化从者技能", override).wait()
    _ = live_action
    report = holder.get("report")
    if report is None:
        raise RuntimeError("F2 核验回调未产生业务报告，拒绝判定成功")
    business_succeeded = bool(report.succeeded and report.identity_verified and report.levels_verified)
    return {
        "mode": "f2_precheck",
        "framework_job_succeeded": bool(job.succeeded),
        "business_succeeded": business_succeeded,
        "selector_screenshots": report.screenshots,
        "report": asdict(report),
    }


def _build_f2_query_official_override(servant_id: str, max_pages: int):
    """Build production query pipeline_override strictly from official option definitions (only servant_id)."""
    from copy import deepcopy
    spec_opts = json.loads((ROOT / "assets/options/从者技能强化-指定目标.json").read_text(encoding="utf-8"))["option"]
    mode_case = next(c for c in spec_opts["从者技能强化-目标模式"]["cases"] if c["name"] == "by_id_query")
    override = deepcopy(mode_case["pipeline_override"])
    override["技能等级查询-入口"] = {
        "attach": {
            "servant_id": int(servant_id) if str(servant_id).isdigit() else servant_id,
            "allow_reselect_from_detail": True,
            "apply_filter": False,
            "reset_to_top": True,
            "verify_cross_page_duplicates": True,
            "max_pages": max_pages,
        }
    }
    return override


def _run_live_f2_query(tasker: Tasker, resource: Resource, override: dict):
    holder = {}

    class LiveF2QueryAction(maa.custom_action.CustomAction):
        def run(self, context, argv):
            node = context.get_node_data(argv.node_name) or {}
            attach = node.get("attach") or {}
            querier = sa.SkillLevelQuerier(context.clone())
            report = querier.run_query(attach)
            holder["report"] = report
            return maa.custom_action.CustomAction.RunResult(success=report.succeeded)

    live_action = LiveF2QueryAction()
    if not resource.register_custom_action("query_skill_servant_levels", live_action):
        raise RuntimeError("注册 F2 技能等级查询回调失败")
    job = tasker.post_task("自动强化从者技能", override).wait()
    _ = live_action
    report = holder.get("report")
    if report is None:
        raise RuntimeError("F2 技能等级查询回调未产生业务报告，拒绝判定成功")
    business_succeeded = bool(report.succeeded and report.identity_verified and report.levels_verified)
    return {
        "mode": "f2_query",
        "framework_job_succeeded": bool(job.succeeded),
        "business_succeeded": business_succeeded,
        "selector_screenshots": report.screenshots,
        "report": asdict(report),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-check", action="store_true")
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--f2-precheck", action="store_true")
    parser.add_argument("--f2-query", action="store_true")
    parser.add_argument(
        "--confirm-live", action="store_true", help="required for --probe-only, --run, --f2-precheck, and --f2-query live ADB access"
    )
    parser.add_argument("--address", default=None)
    parser.add_argument("--servant-id", default=None)
    parser.add_argument("--expected-levels", default=None, help="comma-separated 3 start levels for --f2-precheck, e.g. 8,2,2 or 1,locked,locked")
    parser.add_argument("--target-levels", default=None, help="comma-separated 3 target levels for --f2-precheck, e.g. 9,3,2")
    parser.add_argument("--allow-all-ten", action="store_true")
    parser.add_argument("--max-pages", type=int, default=12)
    parser.add_argument("--save-frame", default=None)
    args = parser.parse_args()

    _open_maafw()
    if args.dry_check:
        res = _load_fork_cn_resource()
        print(json.dumps({"dry_check": "ok", "loaded_layers": ["base", "cn"], "resource": bool(res)}, ensure_ascii=False))
        return
    if args.list_devices:
        devs = Toolkit.find_adb_devices()
        print(json.dumps([{"name": d.name, "address": d.address, "adb_path": str(d.adb_path)} for d in devs], ensure_ascii=False))
        return
    if not (args.probe_only or args.run or args.f2_precheck or args.f2_query):
        parser.error("请指定 --dry-check / --list-devices / --probe-only / --run / --f2-precheck / --f2-query 之一")
    if not args.confirm_live:
        parser.error("实机访问必须显式传入 --confirm-live")
    if args.run or args.f2_precheck or args.f2_query:
        if not args.servant_id:
            parser.error("--run / --f2-precheck / --f2-query 需要 --servant-id")
        if args.f2_precheck and (not args.expected_levels or not args.target_levels):
            parser.error("--f2-precheck 需要 --expected-levels 与 --target-levels")
        if not _is_layout_calibrated():
            print(json.dumps({
                "mode": "f2_precheck" if args.f2_precheck else ("f2_query" if args.f2_query else "run"),
                "framework_job_succeeded": False,
                "business_succeeded": False,
                "reason": "国服技能选人列表与顶部特征尚未标定（layout_calibrated=false），禁止直接运行实机选人；请先使用 --probe-only 采集并标定。",
            }, ensure_ascii=False, indent=2))
            sys.exit(2)

    device = _pick_device(args.address)
    resource = _load_fork_cn_resource()
    controller = _connect(device)
    tasker = Tasker()
    if not tasker.bind(resource, controller):
        raise RuntimeError("Tasker 绑定失败")
    try:
        if args.probe_only:
            out = _probe_screen(tasker, resource, controller, args.servant_id, args.save_frame)
        elif args.f2_precheck:
            override = _build_f2_official_override(
                args.servant_id, args.expected_levels, args.target_levels, args.max_pages, args.allow_all_ten
            )
            out = _run_live_f2_precheck(tasker, resource, override)
        elif args.f2_query:
            override = _build_f2_query_official_override(args.servant_id, args.max_pages)
            out = _run_live_f2_query(tasker, resource, override)
        else:
            attach = {
                "servant_id": args.servant_id,
                "apply_filter": False,
                "reset_to_top": True,
                "verify_cross_page_duplicates": True,
                "max_pages": args.max_pages,
            }
            out = _run_live_selection(tasker, resource, attach)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        if not (out.get("business_succeeded") and out.get("framework_job_succeeded")):
            sys.exit(2)
    finally:
        tasker.post_stop().wait()


if __name__ == "__main__":
    main()
