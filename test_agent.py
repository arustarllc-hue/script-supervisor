import importlib.util
import json
import subprocess
import types
import unittest
import tempfile
import os

import sentry_sdk
from openai.types.chat import ChatCompletion

from agent import VERSIONS, Supervisor
from evaluate import cases, jump_score, kind_of, right_kind, score, split_of, tale_of
from frames import KINDS, LOOKS_LIKE, Clip, Fault


class FakeModel:
    """Plays back a list of tool calls, one a turn, and keeps what it was sent."""
    def __init__(self, turns):
        self.turns, self.seen, self.settings = list(turns), [], []
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))

    def create(self, messages, **kw):
        self.seen.append(list(messages))
        self.settings.append(kw)
        turn = self.turns.pop(0)
        if turn is None:
            return ChatCompletion.model_validate({
                "id": "x", "object": "chat.completion", "created": 0, "model": "fake",
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                "choices": [{"index": 0, "finish_reason": "length", "message": {"role": "assistant", "content": ""}}]})
        name, args = turn
        if kw.get("response_format"):  # those versions get the call as JSON text
            return ChatCompletion.model_validate({
                "id": "x", "object": "chat.completion", "created": 0, "model": "fake",
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                "choices": [{"index": 0, "finish_reason": "stop", "message": {
                    "role": "assistant", "content": json.dumps({"name": name, "arguments": args})}}]})
        return ChatCompletion.model_validate({
            "id": "x", "object": "chat.completion", "created": 0, "model": "fake",
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [
                {"id": "c", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}}]})


class AgentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.video = os.path.join(cls.tmp.name, "v.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=540x960:r=30:d=6",
                        "-pix_fmt", "yuv420p", cls.video], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_reports_and_sends_pictures(self):
        fake = FakeModel([("look_across", {"start": 0, "end": 99, "count": 4}), ("report", {"time": 2, "what": "x"}),
                          ("finish", {})])
        agent = Supervisor(fake, Clip(self.video))
        self.assertEqual(agent.run(), [{"time": 2.0, "what": "x"}])
        self.assertTrue(agent.finished)
        self.assertEqual(fake.seen[1][-1]["content"][1]["type"], "image_url")
        self.assertEqual(agent.usage["input"], 30)
        self.assertEqual([x["tool"] for x in agent.log if "tool" in x], ["look_across", "report", "finish"])
        self.assertNotIn("base64", json.dumps(agent.log))
        self.assertEqual((agent.log[0]["input"], agent.log[0]["output"]), (10, 2))

    def test_bad_calls_are_counted_and_survived(self):
        fake = FakeModel([("look_closer", {"time": 99}), ("look_closer", {"when": 1}), ("run", {}), ("finish", {})])
        agent = Supervisor(fake, Clip(self.video))
        agent.run()
        self.assertEqual(agent.usage["tool_errors"], 3)
        self.assertIn("Error", fake.seen[1][-1]["content"])

    def test_stops_after_the_turn_limit(self):
        agent = Supervisor(FakeModel([("look_closer", {"time": 1})] * 50), Clip(self.video))
        agent.run()
        self.assertEqual(agent.usage["calls"], VERSIONS["v1"].max_turns)
        self.assertFalse(agent.finished)

    def test_empty_answers_are_sent_back(self):
        fake = FakeModel([None, None, ("finish", {})])
        agent = Supervisor(fake, Clip(self.video), version="v2")
        agent.run()
        self.assertTrue(agent.finished)
        self.assertIn("calling a tool", fake.seen[1][-1]["content"])
        agent = Supervisor(FakeModel([None]), Clip(self.video))  # v1 stops there
        agent.run()
        self.assertFalse(agent.finished)

    def test_cannot_finish_before_everything_was_seen(self):
        looks = [("look_across", {"start": 0, "end": 5, "count": 6}), ("finish", {})]
        fake = FakeModel([("finish", {}), *looks])
        agent = Supervisor(fake, Clip(self.video), version="v3")
        agent.run()
        self.assertIn("between 0.0 and 6.0", fake.seen[1][-1]["content"])
        self.assertTrue(agent.finished)

    def test_fixed_shape_answers_become_tool_calls(self):
        answers = ['{"name": "look_across", "arguments": {"start": 0, "end": 5, "count": 6}}', '{"name": "repo',
                   '{"name": "report", "arguments": {"time": 2, "what": "x"}}', '{"name": "finish", "arguments": {}}']
        asked = []

        def create(messages, **kw):
            asked.append((list(messages), kw))
            return ChatCompletion.model_validate({
                "id": "x", "object": "chat.completion", "created": 0, "model": "fake",
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": answers[len(asked) - 1]}}]})
        client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
        agent = Supervisor(client, Clip(self.video), version="v4")
        self.assertEqual(agent.run(), [{"time": 2.0, "what": "x"}])
        self.assertTrue(agent.finished)
        self.assertEqual(agent.usage["tool_errors"], 0)
        self.assertIn("calling a tool", asked[2][0][-1]["content"])  # the cut-off answer was sent back
        names = [c["properties"]["name"]["enum"][0] for c in asked[0][1]["response_format"]["json_schema"]["schema"]["anyOf"]]
        self.assertEqual(names, ["look_across", "look_closer", "report", "finish"])

    def still(self):
        """A picture that never moves, so that only the planted fault can jump."""
        path = os.path.join(self.tmp.name, "still.mp4")
        if not os.path.exists(path):
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=540x960:r=30:d=0.04", "-vf",
                            "loop=loop=-1:size=1,trim=duration=6,setpts=N/30/TB", "-pix_fmt", "yuv420p", path], check=True)
        return path

    def test_jumps_are_where_the_fault_begins_and_ends(self):
        self.assertEqual(Clip(self.still()).jumps(), ([], []))
        self.assertEqual(set(LOOKS_LIKE), set(KINDS))
        for kind in KINDS:
            fault = Fault(kind, 1.9, 3.9)
            found = Clip(self.still(), fault).jumps()
            self.assertEqual(found, ([], [2.0, 4.0]) if kind == "blank" else ([2.0, 4.0], []), kind)
            self.assertTrue(jump_score(found, fault, ([], []))["listed_whole" if kind == "blank" else "listed_partial"])
        fault = Fault("vanish", 1.9, 3.9)
        self.assertFalse(jump_score(([3.0], []), fault, ([], []))["listed_partial"])
        self.assertFalse(jump_score(([], [2.0]), fault, ([], [2.0]))["listed_whole"])  # a real cut, there by chance

    def test_every_jump_is_judged_before_finishing(self):
        seen = {"difference": "a second piece", "verdict": "mistake", "what": "twice"}
        fake = FakeModel([("finish", {}), ("find_jumps", {}), ("report", {"time": 5, "what": "x"}), ("compare", {"time": 2.0}),
                          ("judge", seen), ("finish", {}), ("compare", {"time": 2.0}), ("compare", {"time": 4.0}),
                          ("judge", {"difference": "it went away", "verdict": "normal movement"}), ("finish", {})])
        agent = Supervisor(fake, Clip(self.still(), Fault("duplicate", 1.9, 3.9)), version="v6")
        self.assertEqual(agent.run(), [{"time": 2.0, "what": "twice"}])
        self.assertTrue(agent.finished)
        self.assertEqual(agent.usage["tool_errors"], 0)
        results = [e["result"] for e in agent.log if "tool" in e]
        self.assertIn("find_jumps first", results[0])
        self.assertIn("Compare 2.0 next", results[1])
        self.assertIn("not looked at", results[2])
        self.assertIn("Compare 4.0 next", results[5])
        self.assertIn("Already compared", results[6])

        def allowed(turn):
            shape = fake.settings[turn]["response_format"]["json_schema"]["schema"]["anyOf"]
            return {c["properties"]["name"]["enum"][0] for c in shape}
        self.assertEqual(allowed(4), {"judge"})
        self.assertNotIn("judge", allowed(5))

    def test_captions_changing_in_their_place_are_ignored(self):
        path = os.path.join(self.tmp.name, "caption.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-i", self.still(), "-vf",
                        "drawbox=x=60:y=650:w=400:h=90:color=white:t=fill:enable='gte(t,1.9)',"
                        "drawbox=x=60:y=800:w=400:h=90:color=white:t=fill:enable='gte(t,3.9)'", path], check=True)
        self.assertEqual(Clip(path).jumps(), ([2.0, 4.0], []))
        self.assertEqual(Clip(path).jumps(20, skip_captions=True), ([4.0], []))

    def test_two_yeses_make_a_report(self):
        def said(**yes):
            return json.dumps({k: {"what_and_where": yes.get(k, "nothing"), "answer": "yes" if k in yes else "no"} for k in KINDS})
        answers = [said(duplicate="can twice", blank="black"), said(duplicate="can twice"), said(), said(vanish="patch"), said()]
        asked = []

        def create(messages, **kw):
            asked.append((messages, kw))
            return ChatCompletion.model_validate({
                "id": "x", "object": "chat.completion", "created": 0, "model": "fake",
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": answers[len(asked) - 1]}}]})
        client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
        agent = Supervisor(client, Clip(self.still(), Fault("duplicate", 1.9, 3.9)), version="v7")
        self.assertEqual(agent.run(), [{"time": 2.0, "what": "can twice", "kind": "duplicate"}])
        self.assertTrue(agent.finished)
        self.assertEqual([len(m) for m, _ in asked], [2] * 5)  # nothing from an earlier question
        self.assertNotIn("tools", asked[0][1])
        self.assertIn("twice", asked[1][0][1]["content"][2]["text"])
        self.assertNotIn("black", asked[1][0][1]["content"][2]["text"])
        self.assertEqual(set(VERSIONS["v8"].reworded), {"caption_low"})

    def test_v8_1_asks_exactly_what_v8_asks(self):
        """Same requests in the same order and the same reports, also against the frozen file itself."""
        frozen_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frozen", "agent.py")
        spec = importlib.util.spec_from_file_location("frozen_agent", frozen_path)
        frozen = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(frozen)

        def run(module, version, mode, fault):
            asked = []

            def create(**kw):
                asked.append(json.dumps(kw, sort_keys=True))
                kinds = kw["response_format"]["json_schema"]["schema"]["required"]
                n = len(asked)
                text = json.dumps({k: {"what_and_where": f"words {n} {k}", "answer": "yes" if mode == "yes" or (
                    mode == "mixed" and (n + i) % 2) else "no"} for i, k in enumerate(kinds)})
                if mode == "broken" and n == 2:
                    text = text[:20]
                return ChatCompletion.model_validate({
                    "id": "x", "object": "chat.completion", "created": 0, "model": "fake",
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}]})
            client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
            agent = module.Supervisor(client, Clip(self.still(), fault), version=version)
            agent.run()
            return asked, agent
        import agent as ours
        for mode in ("yes", "no", "mixed", "broken"):
            for kind in KINDS:
                fault = Fault(kind, 1.9, 3.9)
                asked, old = run(frozen, "v8", mode, fault)
                self.assertGreaterEqual(len(asked), 2)
                for module, version in ((ours, "v8"), (ours, "v8.1"), (ours, "v8.2")):
                    again, new = run(module, version, mode, fault)
                    self.assertEqual(asked, again, (mode, kind, version))
                    self.assertEqual((old.reports, old.usage, old.finished), (new.reports, new.usage, new.finished))
                judged = [e for e in new.log if "compared" in e]
                self.assertEqual(len(judged), 2)
                if mode != "broken":
                    self.assertTrue(all(set(e["first_answers"]) == set(KINDS) for e in judged))
                if mode == "no":
                    self.assertEqual(judged[0]["first_answers"]["blank"], "no: words 1 blank")
                    self.assertEqual(judged[0]["second_answers"], {})

    def judge(self, version, fault, first, second):
        """Runs with a model that says yes to first in the pair and, about one frame, yes when second(kind, picture) is true."""
        asked = []

        def create(messages, response_format, **kw):
            kinds = response_format["json_schema"]["schema"]["required"]
            about, picture = messages[1]["content"][0]["text"], messages[1]["content"][1]["image_url"]["url"]
            asked.append((about, picture, kinds))
            yes = first if len(kinds) > 1 else [k for k in kinds if second(k, picture)]
            text = json.dumps({k: {"what_and_where": f"about {k}", "answer": "yes" if k in yes else "no"} for k in kinds})
            return ChatCompletion.model_validate({
                "id": "x", "object": "chat.completion", "created": 0, "model": "fake",
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}]})
        client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
        agent = Supervisor(client, Clip(self.still(), fault), version=version)
        agent.run()
        return agent, asked

    def test_v9_asks_about_black_in_both_frames(self):
        import agent as ours
        fault = Fault("blank", 1.9, 3.9)  # changes at 2.0 (black after) and 4.0 (black before)
        black = ours._image(Clip(self.still(), fault).frame(3))["image_url"]["url"]

        def is_black(kind, picture):
            return kind == "blank" and picture == black
        old, _ = self.judge("v8.2", fault, ["blank"], is_black)
        self.assertEqual([r["time"] for r in old.reports], [2.0])  # the bug: the end of the black picture is thrown away
        new, asked = self.judge("v9", fault, ["blank"], is_black)
        self.assertEqual([(r["time"], r["kind"]) for r in new.reports], [(2.0, "blank"), (4.0, "blank")])
        singles = [a for a in asked if len(a[2]) == 1]
        self.assertEqual([a[1] == black for a in singles], [False, True, True, False])  # before, after; before, after
        self.assertEqual({a[0] for a in singles}, {"One frame of the video."})
        judged = [e["second_answers"] for e in new.log if "compared" in e]
        self.assertEqual(judged, [{"blank, frame before": "no: about blank", "blank, frame after": "yes: about blank"},
                                  {"blank, frame before": "yes: about blank", "blank, frame after": "no: about blank"}])
        # no in both frames is still no, and black at the very start or end is still normal
        self.assertEqual(self.judge("v9", fault, ["blank"], lambda k, p: False)[0].reports, [])
        for start, end in ((0, 1.1), (4.9, 6)):
            self.assertEqual(self.judge("v9", Fault("blank", start, end), ["blank"], is_black)[0].reports, [])

    def test_v9_changes_nothing_for_the_other_kinds(self):
        for kind in ("duplicate", "vanish", "caption_low"):
            fault = Fault(kind, 1.9, 3.9)
            others = ["duplicate", "caption_low", "vanish"]
            old, asked_old = self.judge("v8.2", fault, others, lambda k, p: k == kind)
            new, asked_new = self.judge("v9", fault, others, lambda k, p: k == kind)
            self.assertEqual(asked_old, asked_new)
            self.assertEqual((old.reports, old.usage), (new.reports, new.usage))
            self.assertEqual(set([e for e in new.log if "compared" in e][0]["second_answers"]), {f"{k}, frame after" for k in others})

    def test_every_v8_2_run_has_its_own_trace(self):
        class Nowhere(sentry_sdk.transport.Transport):
            def capture_envelope(self, envelope):
                pass
        answer = json.dumps({k: {"what_and_where": "x", "answer": "no"} for k in KINDS})
        client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(
            create=lambda **kw: ChatCompletion.model_validate({
                "id": "x", "object": "chat.completion", "created": 0, "model": "fake",
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": answer}}]}))))
        sentry_sdk.init(dsn="http://public@127.0.0.1:9/1", transport=Nowhere, traces_sample_rate=1.0)
        try:
            for version, different in (("v8.1", 1), ("v8.2", 2)):
                runs = [Supervisor(client, Clip(self.still(), Fault("blank", 1.9, 3.9)), version=version) for _ in range(2)]
                for run in runs:
                    run.run()
                self.assertEqual(len({r.trace_id for r in runs}), different, version)
                self.assertEqual(len({r.conversation_id for r in runs}), 2)
        finally:
            sentry_sdk.init()

    def test_black_at_the_very_end_is_normal(self):
        answer = json.dumps({k: {"what_and_where": "all black", "answer": "yes" if k == "blank" else "no"} for k in KINDS})
        client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(
            create=lambda **kw: ChatCompletion.model_validate({
                "id": "x", "object": "chat.completion", "created": 0, "model": "fake",
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": answer}}]}))))
        agent = Supervisor(client, Clip(self.still(), Fault("blank", 2.9, 5.1)), version="v7")
        self.assertEqual([r["time"] for r in agent.run()], [3.0])

    def test_right_kind(self):
        self.assertEqual(kind_of({"what": "Text pushed into the bottom fifth of the picture."}), "caption_low")
        self.assertEqual(kind_of({"what": "The text 'One day, you're sitting in its shade.' appears in the bottom fifth of the picture."}), "caption_low")
        self.assertEqual(kind_of({"what": "empty picture (black screen) in the middle of the clip."}), "blank")
        self.assertEqual(kind_of({"what": "The boy appears twice in the same frame."}), "duplicate")
        self.assertIsNone(kind_of({"what": "A hand or object appears twice, something vanishes and comes back, text pushed "
                                           "into the bottom fifth of the picture, or an empty picture."}))
        self.assertIsNone(kind_of({"what": "The sun is now a cloud"}))
        fault = Fault("vanish", 2, 4)
        self.assertTrue(right_kind([{"time": 2, "what": "", "kind": "duplicate"}], fault))
        self.assertFalse(right_kind([{"time": 2, "what": "", "kind": "blank"}, {"time": 9, "what": "", "kind": "vanish"}], fault))
        self.assertIsNone(right_kind([{"time": 2, "what": "odd"}], fault))
        self.assertIs(right_kind([], fault), False)
        self.assertIsNone(right_kind([], None))

    def test_old_pictures_are_dropped(self):
        fake = FakeModel([("look_closer", {"time": t}) for t in range(6)] + [("finish", {})])
        agent = Supervisor(fake, Clip(self.video), version="v3")
        agent.run()
        self.assertTrue(agent.finished)
        pictures = [m for m in fake.seen[-1] if isinstance(m.get("content"), list)]
        self.assertEqual(len(pictures), 3)

    def test_every_fault_changes_only_its_own_time(self):
        clean = Clip(self.video)
        for kind in KINDS:
            bad = Clip(self.video, Fault(kind, 1, 2))
            self.assertNotEqual(bad.frame(1.5).tobytes(), clean.frame(1.5).tobytes(), kind)
            self.assertEqual(bad.frame(3).tobytes(), clean.frame(3).tobytes(), kind)

    def test_last_moment_has_a_frame(self):
        clip = Clip(self.video)
        self.assertEqual(clip.frame(clip.length - 0.01).size, (540, 960))

    def test_copies_of_a_tale_stay_together(self):
        copies = ["The_Shade.mp4", "2026-12-26_1200_The_Shade.mp4", "x/The_Shade_under10MB.mp4", "The-Shade-corrected.mp4"]
        self.assertEqual({tale_of(c) for c in copies}, {"the shade"})
        self.assertEqual(len({split_of(c) for c in copies}), 1)

    def test_no_tale_changes_sides(self):
        for tale in ("the shade", "half a loaf", "something to dig by", "the doorframe", "the empty buckets",
                     "the pebble that kept leaving", "the snail who delivered the mail"):
            self.assertEqual(split_of(tale + ".mp4"), "tune", tale)
        for tale in ("the mouse and the tiger", "page nine", "one heart too many"):
            self.assertEqual(split_of(tale + ".mp4"), "held", tale)

    def test_score(self):
        fault = Fault("blank", 2, 4)
        self.assertEqual(score([{"time": 4.5}, {"time": 0}], fault), {"found": True, "false_alarms": 1})
        self.assertEqual(score([{"time": 3}], None), {"found": False, "false_alarms": 1})
        self.assertEqual(len(list(cases(self.video))), 1 + len(KINDS))


class EnvFile(unittest.TestCase):
    def test_env_file_fills_gaps_only(self):
        import os
        import tempfile
        from unittest.mock import patch

        from agent import load_env
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {"KEPT": "old"}):
            path = os.path.join(d, ".env")
            with open(path, "w", encoding="utf-8-sig") as f:
                f.write("# note\nKEPT=new\nADDED=\"a=b\"\n")
            load_env(path)
            self.assertEqual((os.environ["KEPT"], os.environ["ADDED"]), ("old", "a=b"))


if __name__ == "__main__":
    unittest.main()
