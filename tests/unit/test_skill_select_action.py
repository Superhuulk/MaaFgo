"""Unit tests for shared servant_identity helpers and F1 SkillServantSelector."""
import ast
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from maa.agent.agent_server import AgentServer

ROOT = Path(__file__).resolve().parents[2]
AGENT_DIR = ROOT / "agent"
CUSTOM_DIR = AGENT_DIR / "custom"
for _path in (str(AGENT_DIR), str(CUSTOM_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import servant_identity as si

with patch.object(AgentServer, "custom_action", lambda *args: lambda cls: cls):
    import skill_select_action as ssa


def _make_card(size=158, seed=1):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (size, size, 3), dtype=np.uint8)


def _make_list_page(cards=(), *, bg_seed=0, bg_shift=0):
    """Build a synthetic 1280x720 servant list frame with textured scrollable background."""
    rng = np.random.default_rng(bg_seed)
    # Use textured vertical bands so scroll-shift estimation works reliably on synthetic frames.
    page = np.zeros((720, 1280, 3), dtype=np.uint8)
    for y in range(170, 720, 20):
        src_y = (y + bg_shift) % 1000
        color = ((src_y * 37) % 180 + 20, (src_y * 53) % 180 + 20, (src_y * 71) % 180 + 20)
        page[y:min(720, y + 20), 60:995] = color
        noise = rng.integers(0, 15, (min(20, 720 - y), 935, 3), dtype=np.uint8)
        page[y:min(720, y + 20), 60:995] = cv2.add(page[y:min(720, y + 20), 60:995], noise)
    for x, y, img in cards:
        h, w = img.shape[:2]
        page[y:y + h, x:x + w] = img
    return page


def _detail_ok():
    return NS(status=NS(succeeded=True), nodes=[NS(name="ok", completed=True)])


class ServantIdentityTests(unittest.TestCase):
    def test_exact_id_takes_priority_over_alias_and_never_matches_name(self):
        catalog = si.load_servant_catalog()
        # 1002100 is both a standalone entry and an alias of 1002000.
        exact = si.resolve_servant("1002100", catalog=catalog)
        self.assertIsNotNone(exact)
        self.assertEqual(exact["id"], "1002100")
        # Same-name same-class same-rarity pair: Hakuno Kishinami (2300700 vs 2300800).
        s1 = si.resolve_servant("2300700", catalog=catalog)
        s2 = si.resolve_servant("2300800", catalog=catalog)
        self.assertEqual((s1["name"], s1["class"], s1["rarity"]), (s2["name"], s2["class"], s2["rarity"]))
        self.assertNotEqual(s1["id"], s2["id"])
        self.assertNotEqual(s1["collection_no"], s2["collection_no"])
        # Name or collection_no must NOT resolve silently.
        self.assertIsNone(si.resolve_servant("岸波白野", catalog=catalog))
        self.assertIsNone(si.resolve_servant("424", catalog=catalog))

    def test_on_demand_collection_loads_only_target_servant_templates(self):
        catalog = si.load_servant_catalog()
        bb = si.resolve_servant("2300100", catalog=catalog)
        base_dir = str(ROOT / "assets/resource/base/image/servant_face")
        cn_dir = str(ROOT / "assets/resource/cn/image/servant_face")
        files = si.collect_servant_face_files(bb, cn_dir, base_dir)
        self.assertGreater(len(files), 0)
        self.assertTrue(all(name.startswith("servant_face/f_23001") for name in files))
        templates_raw, skipped_raw = si.load_scaled_portraits(files, cn_dir, base_dir, 1.0, 1.0, deduplicate=False)
        templates_dedup, skipped = si.load_scaled_portraits(files, cn_dir, base_dir, 1.0, 1.0, deduplicate=True)
        self.assertEqual(len(templates_raw), len(files))
        self.assertEqual((skipped_raw, skipped), (0, 0))
        self.assertLess(len(templates_dedup), len(templates_raw))

    def test_square_and_partial_cn_override_on_same_frame_both_detected(self):
        base_dir = str(ROOT / "assets/resource/base/image/servant_face")
        cn_dir = str(ROOT / "assets/resource/cn/image/servant_face")
        catalog = si.load_servant_catalog()
        david = si.resolve_servant("200600", catalog=catalog)
        files, _ = si.collect_unique_servant_face_files(david, cn_dir, base_dir, catalog=catalog)
        templates, _ = si.load_scaled_portraits(files, cn_dir, base_dir, 1.0, 1.0)
        square = si.read_tpl(si.resolve_face_path("servant_face/f_2006000.png", cn_dir, base_dir))
        partial = si.read_tpl(si.resolve_face_path("servant_face/f_2006002.png", cn_dir, base_dir))
        page = _make_list_page([(100, 230, square), (500, 250, partial)])
        res = si.find_portrait_candidates(page, templates)
        self.assertEqual(len(res.candidates), 2)

    def test_unique_face_ownership_excludes_conflicting_standalone_alias(self):
        base_dir = str(ROOT / "assets/resource/base/image/servant_face")
        cn_dir = str(ROOT / "assets/resource/cn/image/servant_face")
        catalog = si.load_servant_catalog()
        s_main = si.resolve_servant("1002000", catalog=catalog)
        owned, excluded = si.collect_unique_servant_face_files(s_main, cn_dir, base_dir, catalog=catalog)
        self.assertTrue(all("1002100" not in f for f in owned))
        self.assertTrue(any("1002100" in f for f in excluded))
        peers = si.find_confusable_servants(s_main, catalog)
        self.assertIn("1002100", [p["id"] for p in peers])

    def test_cn_partial_override_works_without_scanning_other_servants(self):
        base_dir = str(ROOT / "assets/resource/base/image/servant_face")
        cn_dir = str(ROOT / "assets/resource/cn/image/servant_face")
        # f_2006002.png is the existing non-square partial CN override (65x119).
        servant = {"id": "200600", "images": ["f_2006002.png"]}
        files = si.collect_servant_face_files(servant, cn_dir, base_dir)
        self.assertIn("servant_face/f_2006002.png", files)
        templates, _ = si.load_scaled_portraits(["servant_face/f_2006002.png"], cn_dir, base_dir)
        self.assertEqual(templates[0][1].shape[:2], (65, 119))
        page = _make_list_page([(120, 220, templates[0][1])])
        res = si.find_portrait_candidates(page, templates)
        self.assertEqual(len(res.candidates), 1)
        self.assertFalse(res.candidates[0].masked)
        self.assertEqual((res.candidates[0].x, res.candidates[0].y), (120 + 119 // 2, 220 + 65 // 2))

    def test_real_cropped_card_fixture_matches_with_overlay_mask(self):
        fixture = ROOT / "tests/fixtures/servant_list/jp_last_two_cards.png"
        crop = cv2.imdecode(np.fromfile(str(fixture), dtype=np.uint8), cv2.IMREAD_COLOR)
        # Paste crop at a known offset inside list ROI.
        page = np.zeros((720, 1280, 3), dtype=np.uint8)
        page[300:300 + crop.shape[0], 100:100 + crop.shape[1]] = crop
        base_dir = str(ROOT / "assets/resource/base/image/servant_face")
        # f_5026003.png is Elizabeth (Halloween) with 'はずす' overlay in the fixture.
        templates, _ = si.load_scaled_portraits(["servant_face/f_5026003.png"], base_dir, base_dir)
        res = si.find_portrait_candidates(page, templates)
        self.assertEqual(len(res.candidates), 1)
        self.assertTrue(res.candidates[0].masked)
        self.assertGreater(res.candidates[0].score, 0.90)

    def test_find_portrait_candidates_detects_duplicates_and_close_lookalikes(self):
        target = _make_card(158, seed=101)
        # Exact duplicate copies on same frame -> 2 candidates.
        dup_page = _make_list_page([(90, 200, target), (480, 200, target)])
        res_dup = si.find_portrait_candidates(dup_page, [("target", target)])
        self.assertEqual(len(res_dup.candidates), 2)

        # Lookalike copy slightly modified -> runner-up close in score -> ambiguous_similarity.
        lookalike = target.copy()
        lookalike[50:78, 50:78] = 255
        sim_page = _make_list_page([(90, 200, target), (480, 200, lookalike)])
        res_sim = si.find_portrait_candidates(
            sim_page, [("target", target)], masked_threshold=0.815, min_score_margin=0.25
        )
        # Either 2 above threshold or 1 above with ambiguous_similarity=True.
        self.assertTrue(len(res_sim.candidates) > 1 or res_sim.ambiguous_similarity)


class SkillSelectActionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.face_dir = Path(tmp.name)
        self.target_img = _make_card(158, seed=7)
        self.other_img = _make_card(158, seed=99)
        (self.face_dir / "f_23001000.png").write_bytes(cv2.imencode(".png", self.target_img)[1].tobytes())
        (self.face_dir / "f_23002000.png").write_bytes(cv2.imencode(".png", self.other_img)[1].tobytes())
        self.catalog = {
            "servants": [
                {"id": "2300100", "collection_no": 166, "name": "BB", "name_jp": "BB",
                 "class": "moonCancer", "rarity": 4, "images": ["f_23001000.png"]},
                {"id": "2300200", "collection_no": 220, "name": "BB", "name_jp": "BB",
                 "class": "moonCancer", "rarity": 5, "images": ["f_23002000.png"]},
                {"id": "1700100", "collection_no": None, "name": "所罗门", "name_jp": "ソロモン",
                 "class": "loreGrandCaster", "rarity": 0, "images": []},
            ]
        }

    def _make_selector(
        self,
        frames,
        *,
        wrong_pages=(),
        not_list_frames=(),
        detail_frames=None,
        card_name_ok=True,
        profile_name_ok=False,
        already_selected_at=(),
        stop_on_shot=None,
    ):
        state = {"shot": 0, "clicks": [], "swipes": 0, "steps": []}
        frames = list(frames)

        class FakeController:
            def post_screencap(self):
                idx = state["shot"]
                state["shot"] += 1
                if stop_on_shot is not None and idx == stop_on_shot:
                    ctx.tasker.stopping = True
                img = frames[min(idx, len(frames) - 1)]
                return NS(wait=lambda: NS(get=lambda: img))

        def get_node_data(name):
            if name == ssa.LIST_READY_NODE:
                return {"attach": {"list_roi": [60, 171, 935, 549], "layout_calibrated": True}}
            if name == ssa.LIST_TOP_NODE:
                return {"enabled": True, "recognition": {"type": "TemplateMatch", "param": {"template": ["synthetic.png"]}}}
            return {}

        def run_recognition(node, image, pipeline_override=None):
            idx = max(0, state["shot"] - 1)
            if node == ssa.WRONG_PAGE_NODE:
                return NS(hit=True) if idx in wrong_pages else NS(hit=False)
            if node == ssa.LIST_READY_NODE:
                if idx in not_list_frames or (detail_frames and idx in detail_frames):
                    return NS(hit=False)
                return NS(hit=True)
            if node == ssa.LIST_TOP_NODE:
                return NS(hit=True)
            if node == ssa.DETAIL_READY_NODE:
                return NS(hit=bool(detail_frames and idx in detail_frames))
            if node == ssa.ALREADY_SELECTED_NODE:
                return NS(hit=any(idx == f for f in already_selected_at))
            if node == ssa.CARD_NAME_NODE:
                return NS(hit=card_name_ok)
            if node == ssa.PROFILE_NAME_NODE:
                return NS(hit=profile_name_ok)
            return NS(hit=False)

        def run_task(entry, pipeline_override=None):
            state["steps"].append(entry)
            if entry == "技能选人-点击候选":
                target = pipeline_override["技能选人-点击候选执行"]["action"]["param"]["target"]
                state["clicks"].append(tuple(target[:2]))
                return NS(status=NS(succeeded=True), nodes=[NS(name="技能选人-点击候选执行", completed=True)])
            if entry == "技能选人-关闭列表":
                state["clicks"].append(("close_list",))
                return NS(status=NS(succeeded=True), nodes=[NS(name="技能选人-关闭列表执行", completed=True)])
            if entry == "技能选人-列表回顶":
                return NS(status=NS(succeeded=True), nodes=[NS(name="技能选人-列表回顶完成", completed=True)])
            if entry in ("技能选人-列表下滑", "技能选人-列表上滑"):
                state["swipes"] += 1
                node = f"{entry}执行"
                return NS(status=NS(succeeded=True), nodes=[NS(name=node, completed=True)])
            if entry == "搓丸子网络-等待恢复":
                return NS(status=NS(succeeded=True), nodes=[NS(name="搓丸子网络-界面无通信弹窗", completed=True)])
            if entry == "技能选人-打开从者资料":
                return NS(status=NS(succeeded=True), nodes=[NS(name="技能选人-从者资料就绪", completed=True)])
            if entry == "技能选人-关闭从者资料":
                return NS(status=NS(succeeded=True), nodes=[NS(name="技能选人-从者资料已关闭", completed=True)])
            if entry == "强化从者-筛选准备":
                return NS(status=NS(succeeded=True), nodes=[NS(name="强化从者-筛选完成", completed=True)])
            raise AssertionError(f"Unexpected task entry called: {entry}")

        ctx = NS(
            tasker=NS(stopping=False, controller=FakeController()),
            get_node_data=get_node_data,
            run_recognition=run_recognition,
            run_task=run_task,
            clear_hit_count=Mock(),
            get_hit_count=lambda _: 0,
        )
        selector = ssa.SkillServantSelector(
            ctx, catalog=self.catalog, face_dir=str(self.face_dir), face_base_dir=str(self.face_dir)
        )
        return selector, state, ctx

    def test_structural_isolation_no_enhancement_imports(self):
        source = (CUSTOM_DIR / "skill_select_action.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
        for forbidden in ("servant_up_action", "expball_action", "formation_action"):
            self.assertNotIn(forbidden, imported)

    def test_case1_unique_same_screen_hit_and_card_verification(self):
        page = _make_list_page([(100, 200, self.target_img), (480, 200, self.other_img)])
        # Single-page list: frame stays identical across bottom-confirmation swipes, then detail opens.
        selector, state, _ = self._make_selector(
            [page, page, page, page, page, page, page],
            detail_frames={6},
        )
        with patch("skill_select_action.time.sleep"):
            report = selector.run_selection({"servant_id": "2300100"})
        self.assertEqual(report.status, "selected", report.reason)
        self.assertTrue(report.identity_verified)
        self.assertEqual(report.identity_source, "card_name+detail_portrait")
        self.assertEqual(report.candidate_clicks, 1)
        self.assertEqual(state["clicks"], [(179, 279)])
        self.assertEqual(report.templates_loaded, 1)
        self.assertEqual((report.model_calls, report.image_uploads), (0, 0))

    def test_case2_not_on_first_page_found_after_scroll_and_overlap_dedup(self):
        p0 = _make_list_page([(480, 200, self.other_img)], bg_shift=0)
        # Card enters near bottom of p1 and scrolls up by 240px on p2 (same physical copy!).
        p1 = _make_list_page([(100, 480, self.target_img)], bg_shift=240)
        p2 = _make_list_page([(100, 240, self.target_img)], bg_shift=480)
        selector, state, _ = self._make_selector(
            [p0, p1, p2, p2, p2, p2, p2, p2],
            detail_frames={7},
        )
        with patch("skill_select_action.time.sleep"):
            report = selector.run_selection({"servant_id": "2300100"})
        self.assertEqual(report.status, "selected", report.reason)
        self.assertEqual(report.candidate_clicks, 1)
        self.assertEqual(state["clicks"], [(179, 319)])

    def test_case3_not_found_after_reaching_bottom(self):
        p0 = _make_list_page([(100, 200, self.other_img)], bg_shift=0)
        p1 = _make_list_page([], bg_shift=200)
        selector, state, _ = self._make_selector([p0, p1, p1, p1, p1])
        with patch("skill_select_action.time.sleep"):
            report = selector.run_selection({"servant_id": "2300100"})
        self.assertEqual(report.status, "not_found")
        self.assertIn("列表底部", report.reason)
        self.assertEqual(state["clicks"], [])

    def test_case3b_max_pages_exhausted_with_hit_rejects_unverified_uniqueness(self):
        p0 = _make_list_page([(100, 200, self.target_img)], bg_shift=0)
        p1 = _make_list_page([], bg_shift=220)
        p2 = _make_list_page([], bg_shift=440)
        # Shot 0 verifies entry page; reset_to_top=True causes shots 1,2,3 to be scanned.
        selector, state, _ = self._make_selector([p0, p0, p1, p2])
        with patch("skill_select_action.time.sleep"):
            report = selector.run_selection({"servant_id": "2300100", "max_pages": 3})
        self.assertEqual(report.status, "ambiguous")
        self.assertIn("无法排除后续页存在多副本", report.reason)
        self.assertEqual(state["clicks"], [])

    def test_case4_same_screen_duplicate_copies_and_cross_page_copies_rejected(self):
        # Same screen duplicate copies.
        dup_same = _make_list_page([(100, 200, self.target_img), (500, 200, self.target_img)])
        selector, state, _ = self._make_selector([dup_same])
        report = selector.run_selection({"servant_id": "2300100"})
        self.assertEqual(report.status, "ambiguous")
        self.assertEqual(state["clicks"], [])

        # Cross-page duplicate copies (different positions, not scroll overlap).
        # Shot 0 verifies entry; shots 1..5 scan after reset_to_top.
        p0 = _make_list_page([(100, 200, self.target_img)], bg_shift=0)
        p1 = _make_list_page([(500, 420, self.target_img)], bg_shift=220)
        selector2, state2, _ = self._make_selector([p0, p0, p1, p1, p1, p1])
        report2 = selector2.run_selection({"servant_id": "2300100"})
        self.assertEqual(report2.status, "ambiguous")
        self.assertIn("跨页", report2.reason)
        self.assertEqual(state2["clicks"], [])

    def test_case4b_collection_number_rejected_with_hint(self):
        selector, state, _ = self._make_selector([_make_list_page()])
        report = selector.run_selection({"servant_id": "166"})
        self.assertEqual(report.status, "invalid_target")
        self.assertIn("图鉴号=166", report.reason)
        self.assertIn("2300100", report.reason)
        self.assertEqual(state["clicks"], [])

    def test_case5_already_selected_closes_list_without_clicking_card(self):
        page = _make_list_page([(100, 200, self.target_img)])
        # Shot 0 verifies entry; shots 1..4 scan & confirm bottom; shot 5 rechecks before close; shot 6 is detail.
        selector, state, _ = self._make_selector(
            [page, page, page, page, page, page, page],
            already_selected_at={1, 5},
            detail_frames={6},
        )
        with patch("skill_select_action.time.sleep"):
            report = selector.run_selection({"servant_id": "2300100"})
        self.assertEqual(report.status, "already_selected", report.reason)
        self.assertEqual(report.candidate_clicks, 0)
        self.assertEqual(state["clicks"], [("close_list",)])
        self.assertTrue(report.identity_verified)

    def test_case6_wrong_page_and_detail_page_stop_without_fallback(self):
        page = _make_list_page([(100, 200, self.target_img)])
        # Wrong page (e.g. ordinary enhancement / append skill / CE enhancement).
        selector, state, _ = self._make_selector([page], wrong_pages={0})
        report = selector.run_selection({"servant_id": "2300100"})
        self.assertEqual(report.status, "wrong_page")
        self.assertEqual(state["clicks"], [])
        self.assertEqual(state["swipes"], 0)

        # Skill detail page instead of list -> must NOT reuse current servant.
        selector2, state2, _ = self._make_selector([page], detail_frames={0})
        report2 = selector2.run_selection({"servant_id": "2300100"})
        self.assertEqual(report2.status, "wrong_page")
        self.assertEqual(state2["clicks"], [])

    def test_case7_page_switch_unverified_identity_and_cancellation(self):
        page = _make_list_page([(100, 200, self.target_img)])
        # Occluded / switched page mid-scan.
        selector, state, _ = self._make_selector([page, page], not_list_frames={1})
        report = selector.run_selection({"servant_id": "2300100"})
        self.assertEqual(report.status, "wrong_page")
        self.assertEqual(state["clicks"], [])

        # Card name unreadable, profile fallback mismatches -> stops without closing profile.
        selector2, state2, _ = self._make_selector(
            [page, page, page, page, page, page, page],
            detail_frames={6},
            card_name_ok=False,
            profile_name_ok=False,
        )
        with patch("skill_select_action.time.sleep"):
            report2 = selector2.run_selection({"servant_id": "2300100"})
        self.assertEqual(report2.status, "unverified_identity")
        self.assertIn("技能选人-打开从者资料", state2["steps"])
        self.assertNotIn("技能选人-关闭从者资料", state2["steps"])

        # Card name unreadable, profile fallback succeeds -> verified via profile_name.
        selector3, state3, _ = self._make_selector(
            [page, page, page, page, page, page, page, page, page],
            detail_frames={6, 8},
            card_name_ok=False,
            profile_name_ok=True,
        )
        with patch("skill_select_action.time.sleep"):
            report3 = selector3.run_selection({"servant_id": "2300100"})
        self.assertEqual(report3.status, "selected")
        self.assertEqual(report3.identity_source, "profile_name+detail_portrait")
        self.assertIn("技能选人-关闭从者资料", state3["steps"])

        # Cancellation mid-run stops immediately.
        selector4, state4, _ = self._make_selector([page, page], stop_on_shot=1)
        report4 = selector4.run_selection({"servant_id": "2300100"})
        self.assertEqual(report4.status, "stopped")
        self.assertEqual(state4["clicks"], [])

    def test_review_p1a_same_name_wrong_class_and_alias_collision_zero_clicks(self):
        base_dir = str(ROOT / "assets/resource/base/image/servant_face")
        cn_dir = str(ROOT / "assets/resource/cn/image/servant_face")
        catalog = si.load_servant_catalog()
        for target_id, shown_id, face_idx, expect_selected in (
            ("501200", "501200", 0, True),
            ("602800", "602800", 2, True),
            ("501200", "602800", 2, False),
            ("602800", "501200", 0, False),
            ("1002000", "1002100", 0, False),
        ):
            with self.subTest(target=target_id, shown=shown_id):
                shown = si.resolve_servant(shown_id, catalog=catalog)
                img = si.read_tpl(si.resolve_face_path(shown["images"][face_idx], cn_dir, base_dir))
                page = _make_list_page([(100, 200, img)])
                selector, state, _ = self._make_selector([page] * 7, detail_frames={6})
                selector._catalog = catalog
                selector._face_dir = cn_dir
                selector._face_base_dir = base_dir
                with patch("skill_select_action.time.sleep"):
                    report = selector.run_selection({"servant_id": target_id})
                self.assertEqual(report.succeeded, expect_selected, report.reason)
                self.assertEqual(len(state["clicks"]), int(expect_selected))

    def test_review_p1b_static_local_duplicate_blank_gap_and_disabled_verify(self):
        # Local change adding a 2nd copy (< 0.012 mean diff) on already_selected branch must reject.
        one = _make_list_page([(100, 200, self.target_img)])
        two = _make_list_page([(100, 200, self.target_img), (500, 200, self.target_img)])
        selector, state, _ = self._make_selector(
            [one, one, two, two, two, one], already_selected_at={1, 2, 3, 4}, detail_frames={5}
        )
        with patch("skill_select_action.time.sleep"):
            report = selector.run_selection({"servant_id": "2300100"})
        self.assertEqual(report.status, "ambiguous")
        self.assertEqual(state["clicks"], [])

        # Two hits separated by a blank page must NOT merge as scroll overlap.
        p1 = _make_list_page([(100, 480, self.target_img)], bg_shift=240)
        gap = _make_list_page([], bg_shift=320)
        p2 = _make_list_page([(100, 240, self.target_img)], bg_shift=480)
        selector2, state2, _ = self._make_selector([p1, p1, gap, p2, p2, p2, p2, p2, p2], detail_frames={8})
        with patch("skill_select_action.time.sleep"):
            report2 = selector2.run_selection({"servant_id": "2300100"})
        self.assertEqual(report2.status, "ambiguous")
        self.assertEqual(state2["clicks"], [])

        # Disabling cross-page verification or reset_to_top is forbidden.
        selector3, state3, _ = self._make_selector([one, one, one, two], detail_frames={2})
        report3 = selector3.run_selection({"servant_id": "2300100", "verify_cross_page_duplicates": False})
        self.assertEqual(report3.status, "invalid_target")
        self.assertFalse(report3.identity_verified)
        self.assertEqual(state3["clicks"], [])

        selector4, state4, _ = self._make_selector([one, one, one], detail_frames={2})
        report4 = selector4.run_selection({"servant_id": "2300100", "reset_to_top": False})
        self.assertEqual(report4.status, "invalid_target")
        self.assertFalse(report4.identity_verified)
        self.assertEqual(state4["clicks"], [])

        # Uncalibrated layout or missing/placeholder top node must stop in execution layer with zero actions.
        for bad_list, bad_top in (
            ({"attach": {"list_roi": [60, 171, 935, 549], "layout_calibrated": False}},
             {"enabled": True, "recognition": {"type": "TemplateMatch"}}),
            ({"attach": {"list_roi": [60, 171, 935, 549], "layout_calibrated": "false"}},
             {"enabled": True, "recognition": {"type": "TemplateMatch"}}),
            ({"attach": {"list_roi": [60, 171, 935, 549], "layout_calibrated": True}},
             {"enabled": False, "recognition": {"type": "TemplateMatch"}}),
            ({"attach": {"list_roi": [60, 171, 935, 549], "layout_calibrated": True}},
             {"enabled": True, "recognition": {"type": "DirectHit"}}),
            ({"attach": {"list_roi": [60, 171, 935, 549], "layout_calibrated": True}}, {}),
        ):
            sel_bad, st_bad, ctx_bad = self._make_selector([one] * 5, detail_frames={4})
            ctx_bad.get_node_data = lambda name, bl=bad_list, bt=bad_top: (
                bl if name == ssa.LIST_READY_NODE else bt if name == ssa.LIST_TOP_NODE else {}
            )
            rep_bad = sel_bad.run_selection({"servant_id": "2300100"})
            self.assertEqual(rep_bad.status, "ambiguous")
            self.assertFalse(rep_bad.identity_verified)
            self.assertEqual(st_bad["clicks"], [])
            self.assertEqual(st_bad["steps"], [])

    def test_review2_p1a_detail_same_name_mismatch_and_visual_lookalikes(self):
        base_dir = str(ROOT / "assets/resource/base/image/servant_face")
        cn_dir = str(ROOT / "assets/resource/cn/image/servant_face")
        catalog = si.load_servant_catalog()

        # Post-selection detail shows wrong same-name servant (e.g. 501200 list -> 602800 detail, or 2300100 -> 2300200).
        for sid, detail_sid, expect_ok in (("501200", "602800", False), ("2300100", "2300200", False), ("501200", "501200", True)):
            with self.subTest(after=(sid, detail_sid)):
                p_list = si.read_tpl(si.resolve_face_path(si.resolve_servant(sid, catalog=catalog)["images"][0], cn_dir, base_dir))
                p_det = si.read_tpl(si.resolve_face_path(
                    si.resolve_servant(detail_sid, catalog=catalog)["images"][2 if detail_sid == "602800" else 0],
                    cn_dir, base_dir,
                ))
                page = _make_list_page([(100, 200, p_list)])
                detail_page = _make_list_page([(100, 200, p_det)])
                selector, _state, _ = self._make_selector([page] * 6 + [detail_page] * 2, detail_frames={6, 7})
                selector._catalog = catalog
                selector._face_dir = cn_dir
                selector._face_base_dir = base_dir
                with patch("skill_select_action.time.sleep"):
                    report = selector.run_selection({"servant_id": sid})
                self.assertEqual(report.succeeded, expect_ok, report.reason)
                self.assertEqual(report.identity_verified, expect_ok)

        # Visually similar different-name servants (604300 vs 604500, 200300 vs 103200): zero clicks on wrong servant.
        for target_id, wrong_img in (("604300", "f_6045300.png"), ("604500", "f_6043300.png"),
                                     ("200300", "f_1032002.png"), ("103200", "f_2003001.png")):
            with self.subTest(lookalike=(target_id, wrong_img)):
                img = si.read_tpl(si.resolve_face_path(wrong_img, cn_dir, base_dir))
                page = _make_list_page([(100, 200, img)])
                selector, state, _ = self._make_selector([page] * 7, detail_frames={6})
                selector._catalog = catalog
                selector._face_dir = cn_dir
                selector._face_base_dir = base_dir
                with patch("skill_select_action.time.sleep"):
                    report = selector.run_selection({"servant_id": target_id})
                self.assertFalse(report.succeeded)
                self.assertEqual(state["clicks"], [])

    def test_review2_p1b_mixed_channels_low_diff_gap_moved_and_gone_selected(self):
        # Mixed square masked + center-banner-occluded card under skill_portrait_mask must detect both,
        # and mixed square masked + non-square partial crop (e.g. cn/f_2006002.png) must also detect both.
        occluded = self.target_img.copy()
        occluded[66:101, 24:136] = 255
        mixed = _make_list_page([(100, 200, self.target_img), (500, 200, occluded)])
        res = si.find_portrait_candidates(mixed, [("target", self.target_img)], mask_fn=si.skill_portrait_mask)
        self.assertEqual(len(res.candidates), 2)

        partial_tpl = self.target_img[20:139, 46:111].copy()
        other_card = _make_card(seed=88)
        other_card[20:139, 46:111] = partial_tpl
        mixed_partial = _make_list_page([(100, 200, self.target_img), (500, 200, other_card)])
        res_partial = si.find_portrait_candidates(
            mixed_partial, [("square", self.target_img), ("partial", partial_tpl)]
        )
        self.assertEqual(len(res_partial.candidates), 2)

        # Unmasked low-score blend (~0.60 corr, previously above 0.55 plain threshold)
        # must NOT create a false candidate on square templates.
        blended = cv2.addWeighted(self.target_img, 0.45, _make_card(seed=99), 0.55, 0)
        blended_page = _make_list_page([(100, 200, blended)])
        res_blended = si.find_portrait_candidates(
            blended_page, [("target", self.target_img)], mask_fn=si.skill_portrait_mask
        )
        self.assertEqual(res_blended.candidates, ())

        # Low-diff gap frame (same bg_shift as p1) breaks continuity -> ambiguous.
        p1 = _make_list_page([(100, 480, self.target_img)], bg_shift=240)
        gap_same_bg = _make_list_page([], bg_shift=240)
        p2 = _make_list_page([(100, 240, self.target_img)], bg_shift=480)
        selector, state, _ = self._make_selector([p1, p1, gap_same_bg, p2, p2, p2, p2, p2, p2], detail_frames={8})
        with patch("skill_select_action.time.sleep"):
            report = selector.run_selection({"servant_id": "2300100"})
        self.assertEqual(report.status, "ambiguous")
        self.assertEqual(state["clicks"], [])

        # Card teleports from x=179 to x=579 on confirm_frame without scroll -> ambiguous, 0 clicks.
        one = _make_list_page([(100, 200, self.target_img)])
        moved = _make_list_page([(500, 200, self.target_img)])
        selector2, state2, _ = self._make_selector([one] * 5 + [moved, moved], detail_frames={6})
        with patch("skill_select_action.time.sleep"):
            report2 = selector2.run_selection({"servant_id": "2300100"})
        self.assertEqual(report2.status, "ambiguous")
        self.assertEqual(state2["clicks"], [])

        # Already-selected card disappears before closing list -> must NOT report already_selected.
        empty = _make_list_page([])
        selector3, state3, _ = self._make_selector(
            [one, one, empty, empty, empty, empty], already_selected_at={1, 2, 3, 4}, detail_frames={5}
        )
        with patch("skill_select_action.time.sleep"):
            report3 = selector3.run_selection({"servant_id": "2300100"})
        self.assertFalse(report3.succeeded)
        self.assertEqual(state3["clicks"], [])

    def test_review3_p1a_lookalike_generator_matches_opencv_per_channel_math(self):
        tools_dir = str(ROOT / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import generate_servant_lookalikes as gsl

        base_dir = str(ROOT / "assets/resource/base/image/servant_face")
        cn_dir = str(ROOT / "assets/resource/cn/image/servant_face")
        lookalikes = si.load_servant_lookalikes()
        mask158 = si.portrait_mask(158, 158)
        mask_bool = (mask158 > 0).reshape(-1)

        for sid_a, sid_b, file_a, file_b in (
            ("403700", "2500100", "f_4037002.png", "f_25001000.png"),
            ("700300", "700200", "f_7003002.png", "f_7002000.png"),
            ("200300", "205400", "f_2003001.png", "f_2054003.png"),
        ):
            with self.subTest(pair=(sid_a, sid_b)):
                img_a = si.read_tpl(si.resolve_face_path(file_a, cn_dir, base_dir))
                img_b = si.read_tpl(si.resolve_face_path(file_b, cn_dir, base_dir))
                # Differential check: generator per-channel unit vector vs OpenCV TM_CCOEFF_NORMED.
                gen_plain = float(np.dot(
                    gsl._per_channel_unit_vector(img_a.reshape(-1, 3)),
                    gsl._per_channel_unit_vector(img_b.reshape(-1, 3)),
                ))
                cv_plain = float(cv2.matchTemplate(img_a, img_b, cv2.TM_CCOEFF_NORMED)[0, 0])
                self.assertAlmostEqual(gen_plain, cv_plain, places=4)

                gen_masked = float(np.dot(
                    gsl._per_channel_unit_vector(img_a.reshape(-1, 3)[mask_bool]),
                    gsl._per_channel_unit_vector(img_b.reshape(-1, 3)[mask_bool]),
                ))
                cv_masked = float(cv2.matchTemplate(img_a, img_b, cv2.TM_CCOEFF_NORMED, mask=mask158)[0, 0])
                self.assertAlmostEqual(gen_masked, cv_masked, places=4)

                self.assertIn(sid_b, lookalikes.get(sid_a, []))
                self.assertIn(sid_a, lookalikes.get(sid_b, []))

    def test_review3_p1b_scrollback_continuity_unified_and_pixel_equiv_allowed(self):
        base_dir = str(ROOT / "assets/resource/base/image/servant_face")
        cn_dir = str(ROOT / "assets/resource/cn/image/servant_face")
        catalog = si.load_servant_catalog()
        a = si.read_tpl(si.resolve_face_path("f_2006000.png", cn_dir, base_dir))
        b = si.read_tpl(si.resolve_face_path("f_2006001.png", cn_dir, base_dir))
        origin = _make_list_page([(100, 200, a)])
        empty = _make_list_page([], bg_shift=310)

        for tag, x, y, img, expect_ok, is_current in (
            ("stationary", 100, 200, a, True, False),
            ("vertical", 100, 255, a, True, False),
            ("different-column", 500, 200, a, False, False),
            ("different-card", 100, 200, b, False, False),
            ("different-both", 500, 200, b, False, False),
            ("current-vertical", 100, 255, a, True, True),
            ("current-different-card", 100, 200, b, False, True),
            ("current-different-column", 500, 200, a, False, True),
        ):
            with self.subTest(tag=tag):
                back = _make_list_page([(x, y, img)])
                detail = _make_list_page([(100, 200, img)])
                frames = [origin, origin, empty, empty, empty, empty, back, detail]
                already = {1, 6} if is_current else ()
                selector, state, _ = self._make_selector(frames, detail_frames={7}, already_selected_at=already)
                selector._catalog = catalog
                selector._face_dir = cn_dir
                selector._face_base_dir = base_dir
                with patch("skill_select_action.time.sleep"):
                    report = selector.run_selection({"servant_id": "200600"})
                self.assertEqual(report.succeeded, expect_ok, report.reason)
                self.assertEqual(len(state["clicks"]), int(expect_ok))

        # Pixel-equivalent templates under different names must still pass continuity.
        selector, _, _ = self._make_selector([origin])
        last_rec = ssa.CandidateRecord(page=0, score=1.0, x=179, y=279, template="tpl_a", masked=True)
        curr_cand = si.PortraitCandidate(score=1.0, x=179, y=334, template="tpl_b", masked=True)
        shifted = _make_list_page([(100, 255, a)])
        ok, reason = selector._verify_same_card_continuity(
            origin, last_rec, shifted, curr_cand, [("tpl_a", a), ("tpl_b", a.copy())], scrolled=True
        )
        self.assertTrue(ok, reason)

    def test_review4_p1b_scan_merge_rejects_card_swap_on_stationary_and_adjacent(self):
        base_dir = str(ROOT / "assets/resource/base/image/servant_face")
        cn_dir = str(ROOT / "assets/resource/cn/image/servant_face")
        catalog = si.load_servant_catalog()
        a = si.read_tpl(si.resolve_face_path("f_2006000.png", cn_dir, base_dir))
        b = si.read_tpl(si.resolve_face_path("f_2006001.png", cn_dir, base_dir))

        for mode in ("adjacent", "stationary"):
            for changed in (False, True):
                for selected in (False, True):
                    with self.subTest(mode=mode, changed=changed, selected=selected):
                        first = _make_list_page([(100, 480, a)], bg_shift=240)
                        empty = _make_list_page([], bg_shift=280)
                        if mode == "adjacent":
                            second = _make_list_page([(100, 240, b if changed else a)], bg_shift=480)
                            frames = [first, first, second, empty, empty, empty, empty, second, second]
                        else:
                            second = _make_list_page([(100, 480, b if changed else a)], bg_shift=240)
                            frames = [first, first, second, second, second, second, second]
                        end = len(frames) - 1
                        already = set(range(1, end)) if selected else set()
                        selector, state, _ = self._make_selector(
                            frames, detail_frames={end}, already_selected_at=already
                        )
                        selector._catalog = catalog
                        selector._face_dir = cn_dir
                        selector._face_base_dir = base_dir
                        with patch("skill_select_action.time.sleep"):
                            report = selector.run_selection({"servant_id": "200600"})
                        if changed:
                            self.assertFalse(report.succeeded, report.reason)
                            self.assertFalse(report.identity_verified)
                            self.assertEqual(state["clicks"], [])
                        else:
                            self.assertTrue(report.succeeded, report.reason)
                            self.assertTrue(report.identity_verified)
                            self.assertEqual(report.status, "already_selected" if selected else "selected")
                            self.assertEqual(len(state["clicks"]), 1)

    def test_p1a_same_name_detail_rejects_wrong_peer_at_different_position_and_scale(self):
        base_dir = str(ROOT / "assets/resource/base/image/servant_face")
        cn_dir = str(ROOT / "assets/resource/cn/image/servant_face")
        catalog = si.load_servant_catalog()
        caster_img = si.read_tpl(si.resolve_face_path("f_5012000.png", cn_dir, base_dir))
        assassin_img = si.read_tpl(si.resolve_face_path("f_6028004.png", cn_dir, base_dir))
        list_frame = _make_list_page([(100, 200, caster_img)])
        # Low-texture detail page containing only 0.60x Assassin Nitocris (same name, wrong ID).
        detail_wrong = np.full((720, 1280, 3), 120, dtype=np.uint8)
        scaled_ass = cv2.resize(assassin_img, (95, 95), interpolation=cv2.INTER_AREA)
        detail_wrong[195:290, 130:225] = scaled_ass
        frames = [list_frame, list_frame, list_frame, list_frame, list_frame, list_frame, detail_wrong]
        selector, state, _ = self._make_selector(frames, detail_frames={6})
        selector._catalog = catalog
        selector._face_dir = cn_dir
        selector._face_base_dir = base_dir
        with patch("skill_select_action.time.sleep"):
            report = selector.run_selection({"servant_id": "501200"})
        self.assertEqual(report.status, "unverified_identity")
        self.assertFalse(report.identity_verified)

    def test_p1b_network_wait_failure_stops_immediately_without_swipes_or_clicks(self):
        page = _make_list_page([(100, 200, self.target_img)])
        selector, state, ctx = self._make_selector([page] * 7, detail_frames={6})
        orig_run = ctx.run_task

        def fail_wait(entry, pipeline_override=None):
            out = orig_run(entry, pipeline_override)
            if entry == "搓丸子网络-等待恢复":
                out.status.succeeded = False
                out.nodes = []
            return out

        ctx.run_task = fail_wait
        with patch("skill_select_action.time.sleep"):
            report = selector.run_selection({"servant_id": "2300100"})
        self.assertEqual(report.status, "error")
        self.assertFalse(report.succeeded)
        self.assertEqual(state["swipes"], 0)
        self.assertEqual(state["clicks"], [])

    def test_p1b_network_retry_revalidates_top_on_page0_and_aborts_on_later_pages(self):
        page = _make_list_page([(100, 200, self.target_img)])
        # 1. Page-0 retry followed by off-top fresh frame -> ambiguous, 0 clicks.
        selector, state, ctx = self._make_selector([page] * 8, detail_frames={7})
        retries = {"n": 0}
        orig_run = ctx.run_task
        orig_reco = ctx.run_recognition

        def bump_on_first_wait(entry, pipeline_override=None):
            if entry == "搓丸子网络-等待恢复" and retries["n"] == 0:
                retries["n"] = 1
            return orig_run(entry, pipeline_override)

        def off_top_after_retry(node, image, pipeline_override=None):
            if node == ssa.LIST_TOP_NODE and state["shot"] >= 3:
                return NS(hit=False)
            return orig_reco(node, image, pipeline_override)

        ctx.run_task = bump_on_first_wait
        ctx.run_recognition = off_top_after_retry
        ctx.get_hit_count = lambda n: retries["n"] if n == "搓丸子网络-重试" else 0
        with patch("skill_select_action.time.sleep"):
            report = selector.run_selection({"servant_id": "2300100"})
        self.assertEqual(report.status, "ambiguous")
        self.assertEqual(state["clicks"], [])

        # 2. Mid-scan (page > 0) network retry -> stops as ambiguous, 0 clicks.
        empty = _make_list_page([], bg_shift=200)
        selector2, state2, ctx2 = self._make_selector([page, page, empty, empty, empty, empty, page, page], detail_frames={7})
        retries2 = {"n": 0}
        waits2 = {"n": 0}
        orig_run2 = ctx2.run_task

        def bump_on_second_wait(entry, pipeline_override=None):
            if entry == "搓丸子网络-等待恢复":
                waits2["n"] += 1
                if waits2["n"] == 2:
                    retries2["n"] = 1
            return orig_run2(entry, pipeline_override)

        ctx2.run_task = bump_on_second_wait
        ctx2.get_hit_count = lambda n: retries2["n"] if n == "搓丸子网络-重试" else 0
        with patch("skill_select_action.time.sleep"):
            report2 = selector2.run_selection({"servant_id": "2300100"})
        self.assertEqual(report2.status, "ambiguous")
        self.assertEqual(state2["clicks"], [])

    def test_page0_scrollback_reuses_top_reset_without_upward_swipes(self):
        origin = _make_list_page([(100, 200, self.target_img)])
        empty = _make_list_page([], bg_shift=310)
        frames = [origin, origin, empty, empty, empty, empty, origin, origin]
        selector, state, _ = self._make_selector(frames, detail_frames={7})
        with patch("skill_select_action.time.sleep"):
            report = selector.run_selection({"servant_id": "2300100"})
        self.assertTrue(report.succeeded, report.reason)
        self.assertTrue(report.identity_verified)
        self.assertNotIn("技能选人-列表上滑", state["steps"])
        self.assertEqual(state["steps"].count("技能选人-列表回顶"), 2)

    def test_f2_parse_skill_level_text_readonly(self):
        self.assertEqual(ssa.parse_skill_level_text("等级 4/10"), 4)
        self.assertEqual(ssa.parse_skill_level_text("等级10/10"), 10)
        self.assertEqual(ssa.parse_skill_level_text("Lv.1/10"), 1)
        self.assertIsNone(ssa.parse_skill_level_text(""))
        self.assertIsNone(ssa.parse_skill_level_text("等级 0/10"))
        self.assertIsNone(ssa.parse_skill_level_text("等级 11/10"))
        self.assertIsNone(ssa.parse_skill_level_text("可以强化"))
        self.assertIsNone(ssa.parse_skill_level_text("等级 4/10 等级 7/10"))
        self.assertIsNone(ssa.parse_skill_level_text("等级4/10等级7/10"))
        self.assertIsNone(ssa.parse_skill_level_text("等级7/10等级4/10"))
        self.assertIsNone(ssa.parse_skill_level_text("等级4/10 残片"))
        self.assertEqual(ssa.parse_skill_level_text("等 级 4 / 10"), 4)
        self.assertEqual(ssa.parse_skill_level_text("等级 1 0/10"), 10)

    def test_f2_read_skill_levels_readonly_confidence_and_uniqueness_contract(self):
        def make_ocr(*labels, hit=True, score=0.98):
            rows = [NS(text=t, score=score) for t in labels]
            return NS(hit=hit, all_results=rows, filtered_results=rows if hit else [])

        cases = [
            ("normal", make_ocr("等级 4/10"), 4),
            ("split", make_ocr("等级", "4/10"), 4),
            ("empty", None, None),
            ("locked", make_ocr("-"), None),
            ("invalid", make_ocr("等级 11/10"), None),
            ("conflict", make_ocr("等级 4/10", "等级 7/10"), None),
            ("reversed", make_ocr("等级 7/10", "等级 4/10"), None),
            ("split_conflict_after", make_ocr("等级 4/10", "等级", "7/10"), None),
            ("split_conflict_before", make_ocr("等级", "4/10", "等级 7/10"), None),
            ("two_in_one", make_ocr("等级 4/10 等级 7/10"), None),
            ("below_filter", make_ocr("等级 4/10", hit=False, score=0.02), None),
            (
                "low_and_good",
                NS(
                    hit=True,
                    all_results=[NS(text="等级 1/10", score=0.02), NS(text="等级 4/10", score=0.99)],
                    filtered_results=[NS(text="等级 4/10", score=0.99)],
                ),
                4,
            ),
        ]
        for label, first_res, expected in cases:
            with self.subTest(label=label):
                seq = [first_res, make_ocr("等级 6/10"), make_ocr("等级 10/10")]
                idx = {"i": 0}

                def direct(method, param, frame):
                    out = seq[idx["i"]]
                    idx["i"] += 1
                    return out

                states, levels, _ = ssa.read_skill_slots_readonly(NS(run_recognition_direct=direct), object())
                self.assertEqual(levels, (expected, 6, 10))
                if label == "locked":
                    self.assertEqual(states[0], "locked")
                elif expected is None:
                    self.assertEqual(states[0], "unreadable")
                else:
                    self.assertEqual(states[0], "level")

    def test_p1_entry_wait_failure_and_action_internal_retry_abort(self):
        page = _make_list_page([(100, 200, self.target_img)])
        empty = _make_list_page([], bg_shift=310)
        # 1. _wait_for_skill_list must stop if 搓丸子网络-等待恢复 fails.
        selector, state, ctx = self._make_selector([empty, page, page, page], not_list_frames={0}, detail_frames={3})
        orig_run = ctx.run_task

        def fail_wait(entry, pipeline_override=None):
            if entry == "搓丸子网络-等待恢复":
                return NS(status=NS(succeeded=False), nodes=[])
            return orig_run(entry, pipeline_override)

        ctx.run_task = fail_wait
        with patch("skill_select_action.time.sleep"):
            report = selector.run_selection({"servant_id": "2300100"})
        self.assertEqual(report.status, "error")
        self.assertEqual(state["swipes"], 0)
        self.assertEqual(state["clicks"], [])

        # 2. _run_step must return False if 搓丸子网络-重试 fired inside an action step.
        selector2, state2, ctx2 = self._make_selector([page, page, empty, empty, empty, empty, page, page], detail_frames={7})
        retries = {"n": 0}
        orig_run2 = ctx2.run_task

        def retry_in_swipe(entry, pipeline_override=None):
            if entry == "技能选人-列表下滑" and retries["n"] == 0:
                retries["n"] = 1
            return orig_run2(entry, pipeline_override)

        ctx2.run_task = retry_in_swipe
        ctx2.get_hit_count = lambda n: retries["n"] if n == "搓丸子网络-重试" else 0
        with patch("skill_select_action.time.sleep"):
            report2 = selector2.run_selection({"servant_id": "2300100"})
        self.assertEqual(report2.status, "error")
        self.assertEqual(state2["clicks"], [])

    def test_f2_precheck_plan_validation_and_official_target_resolution(self):
        def make_nodes(t1, t2, t3):
            out = {}
            for idx, k in enumerate((t1, t2, t3), 1):
                out[f"自动强化-等级识别{idx}-1"] = {"recognition": {"param": {"expected": [str(v) for v in range(k, 11)]}}}
                out[f"自动强化-等级识别{idx}-2"] = {
                    "recognition": {"param": {"expected": [f"Lv. {k}/10", *[f"{v}/10" for v in range(k, 11)]]}}
                }
            return out

        nodes = make_nodes(6, 9, 1)
        fake_ctx = NS(get_node_data=lambda n: nodes.get(n, {}))
        plan = ssa.parse_precheck_plan(
            {"servant_id": "800100", "expected_skill_1": 4, "expected_skill_2": 4, "expected_skill_3": "locked"},
            context=fake_ctx,
        )
        self.assertEqual(plan.expected_levels, (4, 4, "locked"))
        self.assertEqual(plan.target_levels, (6, 9, 1))
        self.assertEqual(plan.planned_upgrades, ((1, 4, 6), (2, 4, 9)))

        # Placeholder servant_id=0 -> invalid_plan
        with self.assertRaisesRegex(ValueError, "invalid_plan"):
            ssa.parse_precheck_plan(
                {"servant_id": "0", "expected_skill_1": 4, "expected_skill_2": 4, "expected_skill_3": 4},
                context=fake_ctx,
            )
        # Side-channel target_skill_* bypass -> invalid_plan
        with self.assertRaisesRegex(ValueError, "invalid_plan"):
            ssa.parse_precheck_plan(
                {"servant_id": "800100", "expected_skill_1": 4, "expected_skill_2": 4, "expected_skill_3": 4, "target_skill_1": 8},
                context=fake_ctx,
            )
        # Disagreement between -1 and -2 OCR nodes -> invalid_plan
        bad_pair = make_nodes(6, 9, 1)
        bad_pair["自动强化-等级识别1-2"]["recognition"]["param"]["expected"] = ["Lv. 10/10", "10/10"]
        with self.assertRaisesRegex(ValueError, "invalid_plan"):
            ssa.parse_precheck_plan(
                {"servant_id": "800100", "expected_skill_1": 4, "expected_skill_2": 4, "expected_skill_3": 4},
                context=NS(get_node_data=lambda n: bad_pair.get(n, {})),
            )
        # Gaps in expected set -> invalid_plan
        gapped = make_nodes(6, 9, 1)
        gapped["自动强化-等级识别1-1"]["recognition"]["param"]["expected"] = ["6", "10"]
        with self.assertRaisesRegex(ValueError, "invalid_plan"):
            ssa.parse_precheck_plan(
                {"servant_id": "800100", "expected_skill_1": 4, "expected_skill_2": 4, "expected_skill_3": 4},
                context=NS(get_node_data=lambda n: gapped.get(n, {})),
            )
        # Default 10/10/10 without allow_all_ten=True -> invalid_plan; with allow_all_ten=True -> accepted
        all_ten_ctx = NS(get_node_data=lambda n: make_nodes(10, 10, 10).get(n, {}))
        with self.assertRaisesRegex(ValueError, "invalid_plan"):
            ssa.parse_precheck_plan(
                {"servant_id": "800100", "expected_skill_1": 4, "expected_skill_2": 4, "expected_skill_3": 4},
                context=all_ten_ctx,
            )
        plan_ten = ssa.parse_precheck_plan(
            {"servant_id": "800100", "expected_skill_1": 4, "expected_skill_2": 4, "expected_skill_3": 4, "allow_all_ten": True},
            context=all_ten_ctx,
        )
        self.assertEqual(plan_ten.target_levels, (10, 10, 10))
        # Unset expected level -> invalid_plan
        with self.assertRaisesRegex(ValueError, "invalid_plan"):
            ssa.parse_precheck_plan(
                {"servant_id": "800100", "expected_skill_1": "unset", "expected_skill_2": 4, "expected_skill_3": 4},
                context=fake_ctx,
            )
        # Locked slot with target > 1 -> plan_mismatch
        with self.assertRaisesRegex(ValueError, "plan_mismatch"):
            ssa.parse_precheck_plan(
                {"servant_id": "800100", "expected_skill_1": "locked", "expected_skill_2": 4, "expected_skill_3": 4},
                context=fake_ctx,
            )
        # Target lower than expected -> plan_mismatch
        with self.assertRaisesRegex(ValueError, "plan_mismatch"):
            ssa.parse_precheck_plan(
                {"servant_id": "800100", "expected_skill_1": 8, "expected_skill_2": 4, "expected_skill_3": 4},
                context=fake_ctx,
            )
        # All slots already at target or 1 -> no_upgrade_needed
        with self.assertRaisesRegex(ValueError, "no_upgrade_needed"):
            ssa.parse_precheck_plan(
                {"servant_id": "800100", "expected_skill_1": 6, "expected_skill_2": 9, "expected_skill_3": 5},
                context=fake_ctx,
            )

    def test_f2_prechecker_end_to_end_pass_mismatch_and_unreadable(self):
        page = _make_list_page([(100, 200, self.target_img)])
        detail = _make_list_page([(100, 200, self.target_img)])

        def target_nodes(t1, t2, t3):
            out = {}
            for idx, k in enumerate((t1, t2, t3), 1):
                out[f"自动强化-等级识别{idx}-1"] = {"recognition": {"param": {"expected": [str(v) for v in range(k, 11)]}}}
                out[f"自动强化-等级识别{idx}-2"] = {
                    "recognition": {"param": {"expected": [f"Lv. {k}/10", *[f"{v}/10" for v in range(k, 11)]]}}
                }
            return out

        def run_case(ocr_texts, expected_slots, target_slots=(6, 9, 1), *, stop_on_last_slot=False):
            frames = [page, page, page, page, page, page, detail]
            _, state, ctx = self._make_selector(frames, detail_frames={6})
            t_nodes = target_nodes(*target_slots)
            orig_get = ctx.get_node_data
            ctx.get_node_data = lambda n: t_nodes.get(n) or orig_get(n)
            idx = {"i": 0}

            def direct(method, param, frame):
                slot = idx["i"]
                t = ocr_texts[slot]
                idx["i"] += 1
                if stop_on_last_slot and slot == 2:
                    ctx.tasker.stopping = True
                if t is None:
                    return NS(hit=False, all_results=[], filtered_results=[])
                row = NS(text=t, score=0.98)
                return NS(hit=True, all_results=[row], filtered_results=[row])

            ctx.run_recognition_direct = direct
            prechecker = ssa.SkillUpgradePrechecker(
                ctx, catalog=self.catalog, face_dir=str(self.face_dir), face_base_dir=str(self.face_dir)
            )
            attach = {
                "servant_id": "2300100",
                "expected_skill_1": expected_slots[0],
                "expected_skill_2": expected_slots[1],
                "expected_skill_3": expected_slots[2],
            }
            with patch("skill_select_action.time.sleep"):
                return prechecker.run_precheck(attach), state

        rep_ok, _ = run_case(["等级 4/10", "等级 4/10", "-"], (4, 4, "locked"))
        self.assertTrue(rep_ok.succeeded, rep_ok.reason)
        self.assertEqual(rep_ok.status, "precheck_passed")
        self.assertEqual(rep_ok.actual_levels, (4, 4, None))
        self.assertEqual(rep_ok.screenshots, 7)  # Reuses verified detail frame (0 extra shot)
        self.assertTrue(rep_ok.levels_verified)
        self.assertEqual((rep_ok.model_calls, rep_ok.image_uploads), (0, 0))

        # Expected locked must reject missing/garbage/conflict (never treat unreadable as locked)
        for bad_lock in (None, "无法识别", "等级4/10 等级7/10"):
            rep_bad_lock, _ = run_case(["等级 4/10", "等级 4/10", bad_lock], (4, 4, "locked"))
            self.assertFalse(rep_bad_lock.succeeded, f"expected locked must reject {bad_lock!r}")
            self.assertEqual(rep_bad_lock.status, "unverified_levels")

        # Cancellation during last slot OCR must stop and never return ready_for_consumption
        rep_stop, _ = run_case(["等级 4/10", "等级 4/10", "等级 4/10"], (4, 4, 4), stop_on_last_slot=True)
        self.assertFalse(rep_stop.succeeded)
        self.assertEqual(rep_stop.status, "stopped")

        rep_mis, _ = run_case(["等级 5/10", "等级 4/10", "-"], (4, 4, "locked"))
        self.assertFalse(rep_mis.succeeded)
        self.assertEqual(rep_mis.status, "level_mismatch")

        rep_unr, _ = run_case([None, "等级 4/10", "-"], (4, 4, "locked"))
        self.assertFalse(rep_unr.succeeded)
        self.assertEqual(rep_unr.status, "unverified_levels")

        # Invalid plan must fail closed with 0 screenshots and 0 clicks.
        rep_bad, state_bad = run_case(["等级 4/10", "等级 4/10", "-"], ("unset", 4, 4))
        self.assertFalse(rep_bad.succeeded)
        self.assertEqual(rep_bad.status, "invalid_plan")
        self.assertEqual(rep_bad.screenshots, 0)
        self.assertEqual(state_bad["clicks"], [])

    def test_f2_profile_fallback_binds_post_profile_detail_frame_not_stale_detail(self):
        page = _make_list_page([(100, 200, self.target_img)])
        frame_a = _make_list_page([(100, 200, self.target_img)])  # target inside detail_portrait_roi
        frame_b = _make_list_page([(500, 200, self.other_img)])   # other outside detail_portrait_roi
        frame_a[0, 0] = 10
        frame_b[0, 0] = 20

        def who(img):
            return "A" if int(img[0, 0, 0]) == 10 else "B"

        t_nodes = {}
        for idx, k in enumerate((6, 9, 1), 1):
            t_nodes[f"自动强化-等级识别{idx}-1"] = {"recognition": {"param": {"expected": [str(v) for v in range(k, 11)]}}}
            t_nodes[f"自动强化-等级识别{idx}-2"] = {
                "recognition": {"param": {"expected": [f"Lv. {k}/10", *[f"{v}/10" for v in range(k, 11)]]}}
            }

        def run_profile_case(detail_before, profile_img, detail_after, expect_lvl):
            frames = [page] * 6 + [detail_before, profile_img, detail_after]
            _, _, ctx = self._make_selector(frames, detail_frames={6, 8})
            orig_get = ctx.get_node_data
            orig_reco = ctx.run_recognition
            ctx.get_node_data = lambda n: t_nodes.get(n) or orig_get(n)
            reads = []

            def reco(node, image, pipeline_override=None):
                if node == ssa.CARD_NAME_NODE:
                    return NS(hit=False)
                if node == ssa.PROFILE_NAME_NODE:
                    return NS(hit=(who(image) == "A"))
                return orig_reco(node, image, pipeline_override=pipeline_override)

            def direct(method, param, image):
                reads.append(who(image))
                lvl = 5 if who(image) == "A" else 4
                row = NS(text=f"等级{lvl}/10", score=0.99)
                return NS(hit=True, all_results=[row], filtered_results=[row])

            ctx.run_recognition = reco
            ctx.run_recognition_direct = direct
            pre = ssa.SkillUpgradePrechecker(
                ctx, catalog=self.catalog, face_dir=str(self.face_dir), face_base_dir=str(self.face_dir)
            )
            attach = {
                "servant_id": "2300100",
                "expected_skill_1": expect_lvl,
                "expected_skill_2": expect_lvl,
                "expected_skill_3": expect_lvl,
            }
            with patch("skill_select_action.time.sleep"):
                return pre.run_precheck(attach), reads

        # Stale detail B, profile A, post-profile A: reads A (5/5/5), rejects expect=4, passes expect=5.
        rep1, reads1 = run_profile_case(frame_b, frame_a, frame_a, 4)
        self.assertEqual(rep1.status, "level_mismatch")
        self.assertFalse(rep1.ready_for_consumption)
        self.assertEqual(reads1, ["A", "A", "A"])

        rep2, reads2 = run_profile_case(frame_b, frame_a, frame_a, 5)
        self.assertEqual(rep2.status, "precheck_passed")
        self.assertTrue(rep2.ready_for_consumption)
        self.assertEqual(reads2, ["A", "A", "A"])

        # Post-profile still shows B (cannot bind to target) -> rejected (0 OCR reads on B).
        rep3, reads3 = run_profile_case(frame_b, frame_a, frame_b, 4)
        self.assertIn(rep3.status, ("unverified_identity", "unverified_levels"))
        self.assertFalse(rep3.ready_for_consumption)
        self.assertEqual(reads3, [])

    def test_f2_post_profile_lookalike_and_missing_or_corrupted_peer_evidence_rejected(self):
        import shutil
        base_dir = Path(si.resolve_resource_subdir("base", "servant_face"))
        cn_dir = Path(si.resolve_resource_subdir("cn", "servant_face"))
        catalog = si.load_servant_catalog()
        ort = si.resolve_servant("604300", catalog=catalog)
        thr = si.resolve_servant("604500", catalog=catalog)
        peers = si.find_confusable_servants(ort, catalog)
        needed_servants = [ort, *peers]
        ort_img = si.read_tpl(si.resolve_face_path("f_6043300.png", str(cn_dir), str(base_dir)))
        thr_img = si.read_tpl(si.resolve_face_path("f_6045300.png", str(cn_dir), str(base_dir)))
        page = _make_list_page([(100, 200, ort_img)])
        wrong_detail = _make_list_page([(100, 200, thr_img)])

        t_nodes = {}
        for idx, k in enumerate((6, 9, 1), 1):
            t_nodes[f"自动强化-等级识别{idx}-1"] = {"recognition": {"param": {"expected": [str(v) for v in range(k, 11)]}}}
            t_nodes[f"自动强化-等级识别{idx}-2"] = {
                "recognition": {"param": {"expected": [f"Lv. {k}/10", *[f"{v}/10" for v in range(k, 11)]]}}
            }

        for mode in ("complete", "missing_one", "corrupt_one", "missing_peer"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                for s in needed_servants:
                    if mode == "missing_peer" and str(s["id"]) == str(thr["id"]):
                        continue
                    for rel in si.collect_servant_face_files(s, str(cn_dir), str(base_dir)):
                        src = si.resolve_face_path(rel, str(cn_dir), str(base_dir))
                        if src:
                            dst = tmp_dir / Path(rel).name
                            if not dst.exists():
                                shutil.copy2(src, dst)
                key_file = tmp_dir / "f_6045300.png"
                if mode == "missing_one" and key_file.exists():
                    key_file.unlink()
                elif mode == "corrupt_one":
                    key_file.write_bytes(b"not-a-valid-png")

                frames = [page] * 8 + [wrong_detail]
                _, _, ctx = self._make_selector(frames, detail_frames={6, 8})
                orig_get = ctx.get_node_data
                orig_reco = ctx.run_recognition
                ctx.get_node_data = lambda n: t_nodes.get(n) or orig_get(n)
                reads = []

                def reco(node, image, pipeline_override=None):
                    if node == ssa.CARD_NAME_NODE:
                        return NS(hit=False)
                    if node == ssa.PROFILE_NAME_NODE:
                        return NS(hit=True)
                    return orig_reco(node, image, pipeline_override=pipeline_override)

                def direct(method, param, image):
                    reads.append(1)
                    row = NS(text="等级4/10", score=0.99)
                    return NS(hit=True, all_results=[row], filtered_results=[row])

                ctx.run_recognition = reco
                ctx.run_recognition_direct = direct
                pre = ssa.SkillUpgradePrechecker(
                    ctx, catalog=catalog, face_dir=str(tmp_dir), face_base_dir=str(tmp_dir)
                )
                with patch("skill_select_action.time.sleep"):
                    rep = pre.run_precheck(
                        {"servant_id": "604300", "expected_skill_1": 4, "expected_skill_2": 4, "expected_skill_3": 4}
                    )
                self.assertFalse(rep.ready_for_consumption, f"{mode} must reject")
                expected_status = "unverified_levels" if mode == "complete" else "error"
                self.assertEqual(rep.status, expected_status)
                self.assertEqual(reads, [], f"{mode} must not enter level OCR")

    def test_lookalike_index_missing_or_malformed_fails_fast_before_screenshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing_path = str(Path(tmp) / "missing_lookalikes.json")
            with self.assertRaises(FileNotFoundError):
                si.load_servant_lookalikes(missing_path)

            bad_json = Path(tmp) / "bad.json"
            bad_json.write_text("{not-json", encoding="utf-8")
            with self.assertRaises(ValueError):
                si.load_servant_lookalikes(str(bad_json))

            bad_schema = Path(tmp) / "bad_schema.json"
            bad_schema.write_text('{"schema": 2, "lookalikes": {}}', encoding="utf-8")
            with self.assertRaises(ValueError):
                si.load_servant_lookalikes(str(bad_schema))

            empty_index = Path(tmp) / "empty.json"
            empty_index.write_text('{"schema": 1, "lookalikes": {}}', encoding="utf-8")
            with self.assertRaises(ValueError):
                si.load_servant_lookalikes(str(empty_index))

            valid_index = Path(tmp) / "valid.json"
            valid_index.write_text('{"schema": 1, "lookalikes": {"604300": ["604500"]}}', encoding="utf-8")
            loaded = si.load_servant_lookalikes(str(valid_index))
            self.assertEqual(loaded, {"604300": ["604500"]})
            self.assertNotIn("2300100", loaded)

            # Missing index during run_selection must fail fast with 0 screenshots and 0 clicks.
            page = _make_list_page([(100, 200, self.target_img)])
            selector, state, _ = self._make_selector([page] * 3)
            with patch.object(si, "default_lookalikes_path", return_value=missing_path):
                rep = selector.run_selection({"servant_id": "2300100"})
            self.assertEqual(rep.status, "error")
            self.assertEqual(rep.screenshots, 0)
            self.assertEqual(state["clicks"], [])

    def test_f2_official_mcp_catalog_and_offline_preview_support_all_f2_options(self):
        import maafgo_mcp

        tasks, options = maafgo_mcp._public_catalog()
        self.assertIn("技能升级", tasks)
        self.assertIn("从者技能强化-目标模式", tasks["技能升级"].get("option", []))

        inspected, err = maafgo_mcp._offline(
            "inspect", {"instanceId": "offline", "catalog": {"task": "技能升级"}}, "tok"
        )
        self.assertIsNone(err)
        by_key = {item["key"]: item for item in inspected["items"]}
        for required_key in (
            "从者技能强化-目标模式",
            "从者技能强化-目标从者ID",
            "从者技能强化-预期技能1起点",
            "从者技能强化-预期技能2起点",
            "从者技能强化-预期技能3起点",
            "从者技能强化模式",
            "技能1等级",
            "技能2等级",
            "技能3等级",
        ):
            self.assertIn(required_key, by_key)
            self.assertFalse(by_key[required_key]["localOnly"], f"{required_key} must not be localOnly")

        preview, err = maafgo_mcp._offline(
            "preview",
            {
                "instanceId": "offline",
                "tasks": [
                    {
                        "name": "技能升级",
                        "options": {
                            "从者技能强化-目标模式": "by_id_verify",
                            "从者技能强化-目标从者ID": 800100,
                            "从者技能强化-预期技能1起点": "4",
                            "从者技能强化-预期技能2起点": "4",
                            "从者技能强化-预期技能3起点": "locked",
                            "从者技能强化模式": "custom",
                            "技能1等级": "6",
                            "技能2等级": "9",
                            "技能3等级": "1",
                        },
                    }
                ],
            },
            "tok",
        )
        self.assertIsNone(err)
        self.assertEqual(preview["mode"], "offline")
        self.assertEqual(len(preview["draft"]), 1)

        # Unknown option must still be rejected by official MCP validation.
        _, bad_err = maafgo_mcp._offline(
            "preview",
            {"instanceId": "offline", "tasks": [{"name": "技能升级", "options": {"未知选项": "x"}}]},
            "tok",
        )
        self.assertEqual(bad_err, "unknown_option")

        # F2 by_id_query: preview requires ONLY servant_id (no expected start levels or target levels).
        mode_opt, err_mode = maafgo_mcp._offline(
            "inspect",
            {"instanceId": "offline", "catalog": {"task": "技能升级", "option": "从者技能强化-目标模式"}},
            "tok",
        )
        self.assertIsNone(err_mode)
        by_case = {item["name"]: item for item in mode_opt["items"]}
        self.assertEqual(tasks["技能升级"].get("option"), ["从者技能强化-目标模式"])
        self.assertIn("从者技能强化模式", by_case["current"]["options"])
        self.assertIn("从者技能强化模式", by_case["by_id_verify"]["options"])
        self.assertIn("by_id_query", by_case)
        self.assertEqual(by_case["by_id_query"]["options"], ["从者技能强化-目标从者ID"])

        q_preview, q_err = maafgo_mcp._offline(
            "preview",
            {
                "instanceId": "offline",
                "tasks": [
                    {
                        "name": "技能升级",
                        "options": {
                            "从者技能强化-目标模式": "by_id_query",
                            "从者技能强化-目标从者ID": 800100,
                        },
                    }
                ],
            },
            "tok",
        )
        self.assertIsNone(q_err)
        self.assertEqual(q_preview["mode"], "offline")
        self.assertEqual(len(q_preview["draft"]), 1)

    def test_f2_query_only_and_reselect_from_detail_page(self):
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        sa = ssa

        def _hit_result(text=None):
            items = [SimpleNamespace(text=text)] if text is not None else []
            return SimpleNamespace(
                hit=True,
                box=SimpleNamespace(x=0, y=0, w=10, h=10),
                best_result=SimpleNamespace(text=text or ""),
                filtered_results=items,
                all_results=items,
            )
        # 1. Start from skill list -> query 3 slots with ONLY servant_id (zero reselect clicks).
        list_page = _make_list_page([(100, 200, self.target_img)])
        detail_new = _make_list_page([(100, 200, self.target_img)], bg_shift=60)
        # Frames: [0]=entry list, [1]=top check/p0, [2..4]=bottom confirm, [5]=confirm, [6]=new detail
        selector_frames = [list_page] * 6 + [detail_new]
        ctx_list = MagicMock()
        ctx_list.tasker.stopping = False
        idx_l = {"i": 0}

        def next_frame_l():
            cur = selector_frames[min(idx_l["i"], len(selector_frames) - 1)]
            idx_l["i"] += 1
            return cur

        ctrl_l = MagicMock()
        ctrl_l.post_screencap.side_effect = lambda: SimpleNamespace(wait=lambda: SimpleNamespace(get=next_frame_l))
        ctx_list.get_node_data.side_effect = lambda n: {
            sa.LIST_READY_NODE: {"attach": {"list_roi": [82, 171, 935, 549], "layout_calibrated": True}},
            sa.LIST_TOP_NODE: {"enabled": True, "recognition": {"type": "ColorMatch", "param": {"roi": [1, 1, 1, 1]}}},
            sa.DETAIL_READY_NODE: {"attach": {"detail_portrait_roi": [40, 120, 335, 480], "layout_calibrated": True}},
        }.get(n, {})

        def run_reco_l(name, img, pipeline_override=None):
            frame_idx = max(0, idx_l["i"] - 1)
            if name == sa.WRONG_PAGE_NODE:
                return None
            if name == sa.LIST_READY_NODE:
                return _hit_result() if frame_idx < 6 else None
            if name == sa.LIST_TOP_NODE:
                return _hit_result() if frame_idx <= 1 else None
            if name == sa.DETAIL_READY_NODE:
                return _hit_result() if frame_idx >= 6 else None
            if name == sa.SERVANT_COUNT_NODE:
                return _hit_result() if frame_idx < 6 else None
            if name == sa.CARD_NAME_NODE:
                return _hit_result("ＢＢ") if frame_idx >= 6 else None
            return None

        ctx_list.run_recognition.side_effect = run_reco_l
        slot_texts = ["等级 8/10", "等级 2/10", "-"]
        slot_call = {"k": 0}

        def direct_ocr_l(rec_type, param, img):
            txt = slot_texts[slot_call["k"] % 3]
            slot_call["k"] += 1
            return _hit_result(txt)

        ctx_list.run_recognition_direct.side_effect = direct_ocr_l
        ctx_list.run_task.side_effect = lambda entry, pipeline_override=None: SimpleNamespace(
            status=SimpleNamespace(succeeded=True),
            nodes=[SimpleNamespace(name={
                "技能选人-列表回顶": "技能选人-列表回顶完成",
                "技能选人-列表下滑": "技能选人-列表下滑执行",
                "技能选人-点击候选": "技能选人-点击候选执行",
                "搓丸子网络-等待恢复": "搓丸子网络-界面无通信弹窗",
            }.get(entry, entry), completed=True)]
        )
        ctx_list.get_hit_count.return_value = 0
        ctx_list.clone.return_value = ctx_list

        querier = sa.SkillLevelQuerier(ctx_list, controller=ctrl_l, catalog=self.catalog,
                                       face_dir=str(self.face_dir), face_base_dir=str(self.face_dir))
        with patch("skill_select_action.time.sleep"):
            rep = querier.run_query({"servant_id": "2300100"})
        self.assertTrue(rep.succeeded, rep.reason)
        self.assertEqual(rep.status, "queried")
        self.assertEqual(rep.actual_levels, (8, 2, "locked"))
        self.assertEqual(rep.reselect_clicks, 0)
        self.assertEqual(rep.candidate_clicks, 1)

        # 2. Start from ANOTHER servant's detail page -> must click return ONCE, re-verify list,
        #    select target, and read levels from the NEW detail frame (never stale detail frame).
        stale_detail = _make_list_page([], bg_shift=15)
        frames_d = [stale_detail, list_page, list_page, list_page, list_page, list_page, list_page, detail_new]
        ctx_d = MagicMock()
        ctx_d.tasker.stopping = False
        idx_d = {"i": 0}
        reselect_calls = []

        def next_frame_d():
            cur = frames_d[min(idx_d["i"], len(frames_d) - 1)]
            idx_d["i"] += 1
            return cur

        ctrl_d = MagicMock()
        ctrl_d.post_screencap.side_effect = lambda: SimpleNamespace(wait=lambda: SimpleNamespace(get=next_frame_d))
        ctx_d.get_node_data.side_effect = ctx_list.get_node_data.side_effect

        def run_reco_d(name, img, pipeline_override=None):
            frame_idx = max(0, idx_d["i"] - 1)
            if name == sa.WRONG_PAGE_NODE:
                return None
            if name == sa.DETAIL_READY_NODE:
                return _hit_result() if frame_idx in (0, 7) else None
            if name == sa.LIST_READY_NODE:
                return _hit_result() if 1 <= frame_idx <= 6 else None
            if name == sa.SERVANT_COUNT_NODE:
                return _hit_result() if 1 <= frame_idx <= 6 else None
            if name == sa.LIST_TOP_NODE:
                return _hit_result() if frame_idx <= 2 else None
            if name == sa.CARD_NAME_NODE:
                return _hit_result("ＢＢ") if frame_idx == 7 else None
            return None

        ctx_d.run_recognition.side_effect = run_reco_d
        # Return different levels if stale_detail were ever read!
        def direct_ocr_d(rec_type, param, img):
            if np.array_equal(img, stale_detail):
                return _hit_result("等级 1/10")
            txt = ["等级 6/10", "等级 9/10", "等级 10/10"][slot_call["k"] % 3]
            slot_call["k"] += 1
            return _hit_result(txt)

        slot_call["k"] = 0
        ctx_d.run_recognition_direct.side_effect = direct_ocr_d

        def run_task_d(entry, pipeline_override=None):
            if entry == "技能选人-返回选人列表":
                reselect_calls.append(entry)
                return SimpleNamespace(
                    status=SimpleNamespace(succeeded=True),
                    nodes=[
                        SimpleNamespace(name="技能选人-返回选人列表执行", completed=True),
                        SimpleNamespace(name="技能选人-返回选人列表完成", completed=True),
                    ],
                )
            return SimpleNamespace(
                status=SimpleNamespace(succeeded=True),
                nodes=[SimpleNamespace(name={
                    "技能选人-列表回顶": "技能选人-列表回顶完成",
                    "技能选人-列表下滑": "技能选人-列表下滑执行",
                    "技能选人-点击候选": "技能选人-点击候选执行",
                    "搓丸子网络-等待恢复": "搓丸子网络-界面无通信弹窗",
                }.get(entry, entry), completed=True)],
            )

        ctx_d.run_task.side_effect = run_task_d
        ctx_d.get_hit_count.return_value = 0
        ctx_d.clone.return_value = ctx_d

        querier_d = sa.SkillLevelQuerier(ctx_d, controller=ctrl_d, catalog=self.catalog,
                                         face_dir=str(self.face_dir), face_base_dir=str(self.face_dir))
        with patch("skill_select_action.time.sleep"):
            rep_d = querier_d.run_query({"servant_id": "2300100"})
        self.assertTrue(rep_d.succeeded, rep_d.reason)
        self.assertEqual(rep_d.reselect_clicks, 1)
        self.assertEqual(len(reselect_calls), 1)
        self.assertEqual(rep_d.actual_levels, (6, 9, 10))

        # 3. Switch from detail page fails to reach list -> fail closed wrong_page, 0 candidate clicks.
        ctx_fail = MagicMock()
        ctx_fail.tasker.stopping = False
        ctrl_fail = MagicMock()
        ctrl_fail.post_screencap.side_effect = lambda: SimpleNamespace(wait=lambda: SimpleNamespace(get=lambda: stale_detail))
        ctx_fail.get_node_data.side_effect = ctx_list.get_node_data.side_effect
        ctx_fail.run_recognition.side_effect = lambda name, img, pipeline_override=None: _hit_result() if name == sa.DETAIL_READY_NODE else None
        ctx_fail.run_task.return_value = SimpleNamespace(status=SimpleNamespace(succeeded=False), nodes=[])
        ctx_fail.get_hit_count.return_value = 0
        ctx_fail.clone.return_value = ctx_fail
        querier_fail = sa.SkillLevelQuerier(ctx_fail, controller=ctrl_fail, catalog=self.catalog,
                                            face_dir=str(self.face_dir), face_base_dir=str(self.face_dir))
        with patch("skill_select_action.time.sleep"):
            rep_fail = querier_fail.run_query({"servant_id": "2300100"})
        self.assertFalse(rep_fail.succeeded)
        self.assertEqual(rep_fail.status, "wrong_page")
        # P3: execution click node never ran -> reselect_clicks must be 0, not 1.
        self.assertEqual(rep_fail.reselect_clicks, 0)
        self.assertEqual(rep_fail.candidate_clicks, 0)

        # 4. Placeholder servant_id=0 rejected before any screenshot.
        rep_zero = querier_fail.run_query({"servant_id": 0})
        self.assertFalse(rep_zero.succeeded)
        self.assertEqual(rep_zero.status, "invalid_target")
        self.assertEqual(rep_zero.screenshots, 0)

        # 5. P2-2: slot 2 unreadable must still preserve slot 1 (8) and slot 3 (2), and emit 1 progress msg.
        idx_l["i"] = 0
        partial_texts = ["等级 8/10", "???", "等级 2/10"]
        partial_k = {"k": 0}

        def direct_ocr_partial(rec_type, param, img):
            txt = partial_texts[partial_k["k"] % 3]
            partial_k["k"] += 1
            return _hit_result(txt)

        ctx_list.run_recognition_direct.side_effect = direct_ocr_partial
        querier_partial = sa.SkillLevelQuerier(ctx_list, controller=ctrl_l, catalog=self.catalog,
                                               face_dir=str(self.face_dir), face_base_dir=str(self.face_dir))
        with patch("skill_select_action.time.sleep"):
            rep_partial = querier_partial.run_query({"servant_id": "2300100"})
        self.assertFalse(rep_partial.succeeded)
        self.assertEqual(rep_partial.status, "unverified_levels")
        self.assertEqual(rep_partial.actual_levels, (8, None, 2))
        self.assertEqual(rep_partial.slot_states, ("level", "unreadable", "level"))

        # Verify QuerySkillServantLevels.run() emits exactly 1 mfaalog.progress() summary line.
        action = sa.QuerySkillServantLevels()
        ctx_act = MagicMock()
        ctx_act.get_node_data.return_value = {"attach": {"servant_id": "2300100"}}
        ctx_act.clone.return_value = ctx_list
        with patch.object(sa.SkillLevelQuerier, "run_query", return_value=rep_partial), \
                patch.object(sa.mfaalog, "progress") as mock_progress:
            res = action.run(ctx_act, SimpleNamespace(node_name="技能等级查询-入口"))
        self.assertFalse(res.success)
        mock_progress.assert_called_once()
        self.assertIn("levels=8/未核实/2", mock_progress.call_args[0][0])

    def test_coarse_to_fine_masked_matches_exact_full_res_on_real_portraits(self):
        base_dir = si.resolve_resource_subdir("base", "servant_face")
        cn_dir = si.resolve_resource_subdir("cn", "servant_face")
        mash_path = si.resolve_face_path("f_8001600.png", cn_dir, base_dir)
        david_partial_path = si.resolve_face_path("f_2006002.png", cn_dir, base_dir)
        self.assertIsNotNone(mash_path)
        self.assertIsNotNone(david_partial_path)

        mash_raw = si.read_tpl(mash_path)
        # 7-column scale (~0.70x -> 111x111) with centered "可以强化" banner occlusion
        sc = 111.0 / 158.0
        mash_scaled = cv2.resize(mash_raw, (int(158 * sc), int(158 * sc)))
        occluded = mash_scaled.copy()
        h, w = occluded.shape[:2]
        occluded[round(66 * h / 158):round(101 * h / 158), round(24 * w / 158):round(136 * w / 158)] = (20, 20, 20)
        page_dup = _make_list_page([(120, 210, occluded), (420, 350, occluded)])

        res = si.find_portrait_candidates(
            page_dup,
            [("servant_face/f_8001600.png", mash_scaled)],
            mask_fn=si.skill_portrait_mask,
            cluster_radius_px=int(round(48 * sc)),
        )
        self.assertEqual(len(res.candidates), 2)
        self.assertGreater(res.candidates[0].score, 0.95)
        self.assertGreater(res.candidates[1].score, 0.95)

        # Non-square partial CN override (f_2006002.png) still matches via plain channel
        partial_raw = si.read_tpl(david_partial_path)
        self.assertNotEqual(partial_raw.shape[0], partial_raw.shape[1])
        page_part = _make_list_page([(200, 230, partial_raw)])
        res_part = si.find_portrait_candidates(
            page_part,
            [("servant_face/f_2006002.png", partial_raw)],
            mask_fn=si.skill_portrait_mask,
        )
        self.assertEqual(len(res_part.candidates), 1)
        self.assertFalse(res_part.candidates[0].masked)
        self.assertGreater(res_part.candidates[0].score, 0.99)


if __name__ == "__main__":
    unittest.main()
