"""Component tests and structural zero-consumption proof for F1 skill selection pipeline."""
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

import maa
import numpy as np
from maa.agent.agent_server import AgentServer
from maa.controller import CustomController
from maa.custom_action import CustomAction
from maa.custom_recognition import CustomRecognition
from maa.define import LoggingLevelEnum
from maa.library import Library
from maa.resource import Resource
from maa.tasker import Tasker

ROOT = Path(__file__).resolve().parents[2]
AGENT_DIR = ROOT / "agent"
CUSTOM_DIR = AGENT_DIR / "custom"
for _path in (str(AGENT_DIR), str(CUSTOM_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

with patch.object(AgentServer, "custom_action", lambda *args: lambda cls: cls):
    from skill_select_action import ALLOWED_NODE_NAMES


FORBIDDEN_NODE_SUBSTRINGS = (
    "自动强化-",
    "自动强化从者技能",
    "追加强化-",
    "自动强化从者追加技能",
    "强化从者-强化",
    "强化从者-突破",
    "强化从者-执行自动填充",
    "强化从者-开启自动填充",
    "强化从者-点喂狗粮决定",
    "强化从者-点突破",
    "强化从者-限时从者强化确认",
    "搓丸子-提交",
    "搓丸子-选择素材",
    "搓丸子-确认素材",
    "友情召唤-",
)

FORBIDDEN_TEMPLATES = (
    "决定.png",
    "强化按钮.png",
    "强化按钮2.png",
    "实行按钮.png",
    "自动加载",
)


def _strip_edge(edge):
    name = edge if isinstance(edge, str) else edge["name"]
    return re.sub(r"^\[[^]]+\]", "", name)


def _collect_refs(node):
    """Collect all node references from next, on_error, and recognition all_of/any_of."""
    refs = set()
    for field in ("next", "on_error"):
        for edge in node.get(field) or []:
            refs.add(_strip_edge(edge))

    def walk_rec(rec):
        if not isinstance(rec, dict):
            return
        param = rec.get("param") or {}
        for key in ("all_of", "any_of"):
            for item in param.get(key) or []:
                if isinstance(item, str):
                    refs.add(item)
                elif isinstance(item, dict):
                    walk_rec(item.get("recognition"))

    walk_rec(node.get("recognition"))
    return refs


def _collect_templates(node):
    templates = []

    def walk_rec(rec):
        if not isinstance(rec, dict):
            return
        param = rec.get("param") or {}
        tpl = param.get("template")
        if isinstance(tpl, str):
            templates.append(tpl)
        elif isinstance(tpl, list):
            templates.extend(t for t in tpl if isinstance(t, str))
        for key in ("all_of", "any_of"):
            for item in param.get(key) or []:
                if isinstance(item, dict):
                    walk_rec(item.get("recognition"))

    walk_rec(node.get("recognition"))
    return templates


class MemoryController(CustomController):
    def __init__(self):
        super().__init__()
        self.inputs = []

    def connect(self): return True
    def request_uuid(self): return "f1-skill-select-memory-only"
    def get_features(self): return 0
    def screencap(self): return np.zeros((720, 1280, 3), dtype=np.uint8)
    def reject(self, *args):
        self.inputs.append(args)
        return False
    start_app = stop_app = click = swipe = touch_down = touch_move = touch_up = reject
    click_key = input_text = key_down = key_up = reject


class SkillSelectPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        Library.open(Path(os.environ.get("MAAFW_BINARY_PATH", Path(maa.__file__).parent / "bin")))
        Tasker.set_log_dir("")
        Tasker.set_stdout_level(LoggingLevelEnum.Off)
        cls.all_base = {}
        for path in sorted((ROOT / "assets/resource/base/pipeline").glob("*.json")):
            cls.all_base.update(json.loads(path.read_text(encoding="utf-8")))
        cls.skill_nodes = json.loads(
            (ROOT / "assets/resource/base/pipeline/技能选人验证.json").read_text(encoding="utf-8")
        )

    def _reachable_closure(self, roots):
        visited = set()
        stack = list(roots)
        while stack:
            name = stack.pop()
            if name in visited:
                continue
            visited.add(name)
            node = self.all_base.get(name)
            if node is None:
                continue
            stack.extend(_collect_refs(node))
        return visited

    def test_case8_structural_zero_consumption_graph_closure(self):
        roots = ["技能选人-入口", "技能强化核验-入口", "技能等级查询-入口", *ALLOWED_NODE_NAMES]
        reachable = self._reachable_closure(roots)
        self.assertIn("技能选人-完成", reachable)
        self.assertIn("技能强化核验-通过", reachable)
        self.assertIn("技能等级查询-完成", reachable)
        self.assertIn("技能选人-返回选人列表", reachable)
        self.assertEqual(self.skill_nodes["技能选人-入口"].get("on_error"), [])
        self.assertEqual(self.skill_nodes["技能强化核验-入口"].get("on_error"), [])
        self.assertEqual(self.skill_nodes["技能等级查询-入口"].get("on_error"), [])

        for name in sorted(reachable):
            self.assertIn(name, self.all_base, f"Dangling node reference: {name}")
            for forbidden in FORBIDDEN_NODE_SUBSTRINGS:
                self.assertNotIn(forbidden, name, f"Forbidden node reachable from F1: {name}")
            templates = _collect_templates(self.all_base[name])
            for tpl in templates:
                for forbidden_tpl in FORBIDDEN_TEMPLATES:
                    self.assertNotIn(
                        forbidden_tpl, tpl,
                        f"Forbidden template {tpl!r} reachable via node {name}",
                    )
        # Ensure entry node is not referenced by any production upgrade pipeline.
        upgrade_roots = ["自动强化从者技能", "自动强化从者追加技能", "强化从者"]
        upgrade_closure = self._reachable_closure(upgrade_roots)
        for node in self.skill_nodes:
            self.assertNotIn(node, upgrade_closure, f"F1 node leaked into upgrade graph: {node}")

    def test_all_cn_pipeline_overrides_preserve_zero_consumption(self):
        merged = deepcopy(self.all_base)
        for path in sorted((ROOT / "assets/resource/cn/pipeline").glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            for key, value in data.items():
                if key in merged:
                    merged[key] = {**merged[key], **value}
                else:
                    merged[key] = value
        visited, stack = set(), ["技能选人-入口", *ALLOWED_NODE_NAMES]
        while stack:
            name = stack.pop()
            if name in visited or name not in merged:
                continue
            visited.add(name)
            stack.extend(_collect_refs(merged[name]))
        for name in sorted(visited):
            for forbidden in FORBIDDEN_NODE_SUBSTRINGS:
                self.assertNotIn(forbidden, name, f"CN override leaked forbidden node: {name}")

    def test_skill_list_and_detail_page_guards_reject_wrong_pages(self):
        folder = ROOT / "assets/resource/base/pipeline"
        nodes = {}
        for file in ("强化从者.json", "搓丸子从者.json", "搓丸子网络.json", "技能选人验证.json"):
            nodes.update(json.loads((folder / file).read_text(encoding="utf-8")))

        # Map each virtual scene to which leaf recognizers fire.
        state = {"scene": "skill_list"}
        actions = []
        scene_rules = {
            "skill_list": {"bright", "skill_title", "servant_count"},
            "skill_detail": {"bright", "skill_title", "reselect"},
            "append_skill_list": {"bright", "skill_title", "wrong_title", "servant_count"},
            "ordinary_enh_list": {"bright", "wrong_title", "servant_count"},
            "ce_enh_list": {"bright", "wrong_title"},
            "occluded": set(),
        }

        class Screen(CustomRecognition):
            def analyze(self, context, argv):
                flags = scene_rules[state["scene"]]
                tag = json.loads(argv.custom_recognition_param)["tag"]
                return (0, 0, 10, 10) if tag in flags else None

        class RecordAction(CustomAction):
            def run(self, context, argv):
                actions.append(argv.node_name)
                return True

        def replace_leaf(node_name, tag):
            nodes[node_name]["recognition"] = {
                "type": "Custom",
                "param": {"custom_recognition": "mock", "custom_recognition_param": {"tag": tag}},
            }

        replace_leaf("强化从者-入口亮起", "bright")
        replace_leaf("技能选人-主动技能标题", "skill_title")
        replace_leaf("技能选人-误入其他页标志", "wrong_title")
        replace_leaf("技能选人-持有从者标志", "servant_count")
        replace_leaf("强化从者-重新选择从者", "reselect")
        replace_leaf("搓丸子网络-重试", "network_popup")
        replace_leaf("搓丸子网络-重试耗尽", "network_popup")
        for action_node in ("技能选人-列表回顶执行", "技能选人-点击候选执行", "技能选人-关闭列表执行",
                            "技能选人-列表下滑执行", "技能选人-长按从者资料"):
            nodes[action_node]["action"] = {"type": "Custom", "param": {"custom_action": "record"}}
        for node in nodes.values():
            node.update(pre_delay=0, post_delay=0, timeout=150, rate_limit=1)

        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory)
            (bundle / "pipeline").mkdir()
            (bundle / "pipeline/test.json").write_text(json.dumps(nodes, ensure_ascii=False), encoding="utf-8")
            resource = Resource()
            self.assertTrue(resource.post_bundle(bundle).wait().succeeded)
            resource.register_custom_recognition("mock", Screen())
            resource.register_custom_action("record", RecordAction())
            controller = MemoryController()
            self.assertTrue(controller.post_connection().wait().succeeded)
            tasker = Tasker()
            self.assertTrue(tasker.bind(resource, controller))
            try:
                # Positive predicates fire only on their matching page (caller pairs with wrong-page check).
                expected = {
                    "skill_list": (True, False, False),
                    "skill_detail": (False, True, False),
                    "append_skill_list": (True, False, True),
                    "ordinary_enh_list": (False, False, True),
                    "ce_enh_list": (False, False, True),
                    "occluded": (False, False, False),
                }
                for scene, (want_list, want_detail, want_wrong) in expected.items():
                    with self.subTest(scene=scene):
                        state["scene"] = scene
                        j_list = tasker.post_task("技能选人-选人列表就绪").wait()
                        j_detail = tasker.post_task("技能选人-详情页就绪").wait()
                        j_wrong = tasker.post_task("技能选人-误入其他页标志").wait()
                        self.assertEqual(j_list.succeeded, want_list)
                        self.assertEqual(j_detail.succeeded, want_detail)
                        self.assertEqual(j_wrong.succeeded, want_wrong)

                # Crucial: on append_skill_list (where '技能强化' substring could match),
                # EVERY action entry MUST hit 技能选人-误入其他页停止 and execute ZERO actions!
                actions.clear()
                state["scene"] = "append_skill_list"
                for entry in ("技能选人-列表回顶", "技能选人-点击候选",
                              "技能选人-关闭列表", "技能选人-列表下滑", "技能选人-打开从者资料"):
                    with self.subTest(intercept=entry):
                        job = tasker.post_task(entry).wait()
                        detail = tasker.get_task_detail(job.job_id)
                        self.assertTrue(
                            any(step.name == "技能选人-误入其他页停止" and step.completed for step in detail.nodes),
                            f"Expected wrong-page stop for {entry}",
                        )
                self.assertEqual(actions, [])
                self.assertEqual(controller.inputs, [])
            finally:
                tasker.post_stop().wait()

    def test_profile_close_and_click_guards_never_fire_on_wrong_page(self):
        folder = ROOT / "assets/resource/base/pipeline"
        nodes = {}
        for file in ("强化从者.json", "搓丸子从者.json", "搓丸子网络.json", "技能选人验证.json"):
            nodes.update(json.loads((folder / file).read_text(encoding="utf-8")))

        actions = []

        class NeverHit(CustomRecognition):
            def analyze(self, context, argv):
                return None

        class RecordAction(CustomAction):
            def run(self, context, argv):
                actions.append(argv.node_name)
                return True

        for name in ("强化从者-入口亮起", "技能选人-主动技能标题", "技能选人-误入其他页标志",
                     "技能选人-持有从者标志", "强化从者-重新选择从者",
                     "搓丸子网络-重试", "搓丸子网络-重试耗尽"):
            nodes[name]["recognition"] = {"type": "Custom", "param": {"custom_recognition": "never"}}
        for name in ("技能选人-列表回顶执行", "技能选人-点击候选执行",
                     "技能选人-关闭列表执行", "技能选人-列表下滑执行",
                     "技能选人-长按从者资料"):
            nodes[name]["action"] = {"type": "Custom", "param": {"custom_action": "record"}}
        for node in nodes.values():
            node.update(pre_delay=0, post_delay=0, timeout=100, rate_limit=1)

        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory)
            (bundle / "pipeline").mkdir()
            (bundle / "pipeline/test.json").write_text(json.dumps(nodes, ensure_ascii=False), encoding="utf-8")
            resource = Resource()
            self.assertTrue(resource.post_bundle(bundle).wait().succeeded)
            resource.register_custom_recognition("never", NeverHit())
            resource.register_custom_action("record", RecordAction())
            controller = MemoryController()
            self.assertTrue(controller.post_connection().wait().succeeded)
            tasker = Tasker()
            self.assertTrue(tasker.bind(resource, controller))
            try:
                for entry in ("技能选人-列表回顶", "技能选人-点击候选",
                              "技能选人-关闭列表", "技能选人-列表下滑", "技能选人-打开从者资料"):
                    with self.subTest(entry=entry):
                        job = tasker.post_task(entry).wait()
                        self.assertFalse(job.succeeded)
                self.assertEqual(actions, [])
                self.assertEqual(controller.inputs, [])
            finally:
                tasker.post_stop().wait()

    def test_live_cli_callback_lifetime_and_business_status_separation(self):
        import gc
        tools_dir = str(ROOT / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import verify_f1_live as cli

        resource = cli._load_fork_cn_resource()
        controller = MemoryController()
        self.assertTrue(controller.post_connection().wait().succeeded)
        tasker = Tasker()
        self.assertTrue(tasker.bind(resource, controller))
        orig_post = tasker.post_task

        def post_after_gc(*args, **kwargs):
            gc.collect()
            return orig_post(*args, **kwargs)

        tasker.post_task = post_after_gc
        try:
            probe = cli._probe_screen(tasker, resource, controller, "200600", None)
            self.assertTrue(probe["business_succeeded"])
            self.assertEqual(set(probe["nodes"]), set(cli.PROBE_NODES))
            self.assertFalse(probe["nodes"]["技能选人-列表在顶部"]["hit"])
            self.assertNotIn("uncalibrated", probe["nodes"]["技能选人-列表在顶部"])
            self.assertEqual(controller.inputs, [])

            run_out = cli._run_live_selection(tasker, resource, {
                "servant_id": "200600",
                "entry_timeout_s": 0.1,
                "apply_filter": False,
                "reset_to_top": True,
                "verify_cross_page_duplicates": True,
                "max_pages": 4,
            })
            self.assertFalse(run_out["business_succeeded"])
            # Calibrated pipeline on a blank frame must reject as wrong_page with zero inputs.
            self.assertEqual(run_out["report"]["status"], "wrong_page")
            self.assertGreaterEqual(run_out["selector_screenshots"], 1)
            self.assertEqual(controller.inputs, [])
        finally:
            tasker.post_stop().wait()

    def test_pipeline_network_retry_aborts_stale_action_without_jumpback(self):
        import maa.custom_action as mca

        tools_dir = str(ROOT / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import verify_f1_live as cli

        resource = cli._load_fork_cn_resource()
        controller = MemoryController()
        self.assertTrue(controller.post_connection().wait().succeeded)
        tasker = Tasker()
        self.assertTrue(tasker.bind(resource, controller))
        sa = cli.sa
        retry_node = "搓丸子网络-重试"
        results = {}
        current_op = {"name": ""}

        class SimAction(mca.CustomAction):
            def run(self, context, argv):
                context.clear_hit_count(retry_node)
                sel = sa.SkillServantSelector(context)
                op = current_op["name"]
                entry = f"技能选人-{op}"
                terminal = f"{entry}执行"
                override = {terminal: {"action": {"param": {"target": [155, 255, 1, 1]}}}} if op == "点击候选" else {}
                ok = sel._run_step(entry, terminal, reset=(terminal,), override=override)
                results[op] = (ok, context.get_hit_count(retry_node), list(controller.inputs))
                return mca.CustomAction.RunResult(success=True)

        action = SimAction()
        self.assertTrue(resource.register_custom_action("_f1_net_sim", action))
        try:
            for op in ("点击候选", "关闭列表", "列表下滑"):
                current_op["name"] = op
                controller.inputs.clear()
                override = {
                    "_f1_net_sim": {
                        "action": {"type": "Custom", "param": {"custom_action": "_f1_net_sim"}},
                        "next": [],
                        "on_error": [],
                    },
                    retry_node: {
                        "recognition": {"type": "DirectHit"},
                        "enabled": True,
                        "max_hit": 1,
                        "post_delay": 0,
                        "action": {"type": "Click", "param": {"target": [888, 555, 1, 1]}},
                    },
                    sa.NETWORK_EXHAUSTED_NODE: {"enabled": False},
                    "技能选人-误入其他页停止": {"enabled": False},
                    sa.LIST_READY_NODE: {"recognition": {"type": "DirectHit"}},
                }
                self.assertTrue(tasker.post_task("_f1_net_sim", override).wait().succeeded)
                ok, hits, inputs = results[op]
                self.assertFalse(ok, f"{op} must abort when network retry fires")
                self.assertEqual(hits, 1)
                self.assertEqual(inputs, [(888, 555)], f"{op} must not execute stale action after retry")
        finally:
            tasker.post_stop().wait()

    def test_f2_precheck_entry_is_structurally_unreachable_from_consumption_nodes(self):
        pipeline_dir = ROOT / "assets/resource/base/pipeline"
        nodes = {}
        for path in pipeline_dir.glob("*.json"):
            nodes.update(json.loads(path.read_text(encoding="utf-8")))
        self.assertIn("技能强化核验-入口", nodes)
        self.assertIn("技能强化核验-通过", nodes)

        visited = set()
        stack = ["技能强化核验-入口"]
        while stack:
            name = stack.pop()
            if name in visited or name not in nodes:
                continue
            visited.add(name)
            node = nodes[name]
            for key in ("next", "on_error"):
                for target in node.get(key) or []:
                    clean = target.split("]", 1)[1] if target.startswith("[") and "]" in target else target
                    stack.append(clean)

        forbidden_prefixes = ("自动强化-", "强化从者-执行强化", "强化从者-点击强化")
        for node_name in visited:
            self.assertFalse(
                any(node_name.startswith(p) for p in forbidden_prefixes),
                f"F2 precheck entry must not reach consumption node {node_name}",
            )
        # P1-B: F2 entry must propagate failure natively (no StopTask on_error swallowing failure).
        self.assertEqual(nodes["技能强化核验-入口"].get("on_error"), [])

    def test_f2_precheck_failure_propagates_as_framework_job_failure(self):
        tools_dir = str(ROOT / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import verify_f1_live as cli

        resource = cli._load_fork_cn_resource()
        controller = MemoryController()
        self.assertTrue(controller.post_connection().wait().succeeded)
        tasker = Tasker()
        self.assertTrue(tasker.bind(resource, controller))
        action = cli.sa.VerifySkillUpgradePrecheck()
        self.assertTrue(resource.register_custom_action("verify_skill_upgrade_precheck", action))
        try:
            job = tasker.post_task(
                "自动强化从者技能",
                {
                    "自动强化从者技能": {"next": ["技能强化核验-入口"], "on_error": []},
                    "技能强化核验-入口": {
                        "attach": {
                            "servant_id": 800100,
                            "expected_skill_1": "unset",
                            "expected_skill_2": 4,
                            "expected_skill_3": 4,
                        }
                    },
                },
            ).wait()
            _ = action
            self.assertFalse(job.succeeded)
            self.assertEqual(controller.inputs, [])

            # F1 entry and F2 query entry must also propagate business failure natively as job.succeeded == False.
            sel_action = cli.sa.VerifySkillServantSelection()
            self.assertTrue(resource.register_custom_action("verify_skill_servant_selection", sel_action))
            job_f1 = tasker.post_task("技能选人-入口", {"技能选人-入口": {"attach": {"servant_id": ""}}}).wait()
            _ = sel_action
            self.assertFalse(job_f1.succeeded)

            qry_action = cli.sa.QuerySkillServantLevels()
            self.assertTrue(resource.register_custom_action("query_skill_servant_levels", qry_action))
            job_q = tasker.post_task(
                "自动强化从者技能",
                cli._build_f2_query_official_override("0", max_pages=3),
            ).wait()
            _ = qry_action
            self.assertFalse(job_q.succeeded)
            self.assertEqual(controller.inputs, [])
        finally:
            tasker.post_stop().wait()


if __name__ == "__main__":
    unittest.main()
