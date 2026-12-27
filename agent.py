"""A script supervisor: looks through a clip with tools and reports continuity faults."""
import base64
import io
import json
import os
import uuid
from dataclasses import dataclass, field, replace

import sentry_sdk
from sentry_sdk.integrations.argv import ArgvIntegration
from sentry_sdk.integrations.openai import OpenAIIntegration
from sentry_sdk.integrations.stdlib import StdlibIntegration

MODEL = os.environ.get("MODEL", "qwen3-vl:8b")


@dataclass(frozen=True)
class Version:
    """What changed between versions, so any of them can be run again."""
    max_turns: int = 12
    request: dict = field(default_factory=dict)  # extra settings for each model call
    nudges: int = 0  # how often an empty answer is sent back instead of ending the run
    max_gap: float | None = None  # finish is refused while a longer stretch, in seconds, has not been seen
    keep_pictures: int | None = None  # only this many of the latest picture messages stay in the conversation
    model: str = MODEL
    fixed_shape: bool = False  # the server lets the model write nothing but one tool call as JSON
    jumps: bool = False  # ordinary code lists sudden changes, and the model has to judge each one before it can finish
    questions: bool = False  # code goes through the list; the model answers yes or no in a fresh conversation each time
    reworded: dict = field(default_factory=dict)  # questions that differ from QUESTIONS
    more_tracing: bool = False  # every answer, also each no, and the IDs go into the trace; no effect on any decision
    own_trace: bool = False  # every run starts a new trace; before, all runs of a batch shared one
    second_on_both: tuple = ()  # kinds whose second question is asked about the frame before and the frame after


SHORT = {"max_tokens": 1024, "reasoning_effort": "none"}
VERSIONS = {
    "v1": Version(),
    # The v1 traces show one look, then an answer that thinks until the memory is full and comes back empty.
    "v2": Version(request=SHORT, nudges=2),
    # Never run: it relies on the same ignored setting as v2.
    "v3": Version(max_turns=60, request=SHORT, nudges=2, max_gap=1.0, keep_pictures=3),
    # The v2 traces show that the model ignores "none" and thinks until it is cut off. It cannot think inside a fixed
    # shape, but that needs the same weights with the plain template (see Modelfile).
    "v4": Version(request=SHORT, nudges=2, model="qwen3-vl-nothink", fixed_shape=True),
    # Looking once leaves gaps longer than a fault, so finishing depends on what was seen, not on the model's word.
    "v5": Version(max_turns=60, request=SHORT, nudges=2, model="qwen3-vl-nothink", fixed_shape=True,
                  max_gap=1.0, keep_pictures=3),
    # The v4 traces show mistakes in frames it was given, passed over without a word. So the code says where to look, and
    # every place gets one question about two frames. No coverage rule.
    "v6": Version(max_turns=60, request=SHORT, nudges=2, model="qwen3-vl-nothink", fixed_shape=True,
                  keep_pictures=3, jumps=True),
    # The v6 traces show the model describing a black screen and calling it a fade, copying our list as its reason, and
    # repeating an earlier answer later. So: no shared conversation, one plain question for each kind, a second look
    # before anything is reported, and cuts and fades are checked too.
    "v7": Version(request=SHORT, model="qwen3-vl-nothink", questions=True),
    # In the v7 traces most false alarms are a yes to "a second caption" with only the normal one described.
    "v8": Version(request=SHORT, model="qwen3-vl-nothink", questions=True, reworded={
        "caption_low": "Are the same caption words there twice inside one frame, in two different places?"}),
}
# Made after the freeze and after the held-out runs. The v8 traces keep only the words behind a yes, so a black frame that
# was described and then answered with no could not be seen in Sentry. Same requests, same decisions.
VERSIONS["v8.1"] = replace(VERSIONS["v8"], more_tracing=True)
VERSIONS["v8.2"] = replace(VERSIONS["v8.1"], own_trace=True)
# A follow-up after the held-out result. The traces show a black picture that ends: the black frame is the one before the
# change, the second question looked only at the one after, and a correct yes was thrown away.
VERSIONS["v9"] = replace(VERSIONS["v8.2"], second_on_both=("blank",))

SYSTEM = """You are the script supervisor for a short animated video. Find mistakes a viewer would notice:
a hand or object that appears twice, something that vanishes and comes back, text pushed into the bottom
fifth of the picture, or an empty picture. Cuts between scenes, fades and cartoon style are not mistakes.
Look at the whole clip first, then look closer where something seems wrong. Report only what you saw in a
frame you asked for. When you have finished, call finish."""

SYSTEM_JUMPS = """You are the script supervisor for a short animated video. Find mistakes a viewer would notice:
a hand or object that appears twice, something that vanishes and comes back, text pushed into the bottom
fifth of the picture, or an empty picture. Cuts between scenes, fades and cartoon style are not mistakes.
Call find_jumps first. Then compare every time where part of the picture changes, and judge what you see.
You may also look at other times. Report only what you saw. When you have finished, call finish."""
QUESTION = "What is different between before and after? Is it normal movement, a cut, or a mistake from the list?"
VERDICTS = ["normal movement", "cut or fade", "mistake"]

JUDGE = """You check frames of a short clay-style animated video for mistakes made by the computer that drew it.
Most frames are fine. Answer only from what you can see. For each question first write what you see and where,
in a few words, then yes or no."""
# The kind of mistake each question is about, by the short names in frames.py.
QUESTIONS = {
    "duplicate": "Is the same character, hand or object there twice inside one frame?",
    "caption_low": "Is there a second caption inside one frame, besides the normal one?",
    "vanish": "Does a flat or copied patch with straight edges cover part of a frame?",
    "blank": "Is a whole frame black?",
}
ENDS = 1.5  # seconds at the start and end of a clip where a black picture is a normal fade


def _tool(name, description, **props):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": props, "required": list(props)}}}


NUM = {"type": "number"}
TOOLS = [
    _tool("look_across", "Up to 6 frames spread evenly from start to end, in seconds.", start=NUM, end=NUM,
          count={"type": "integer"}),
    _tool("look_closer", "One large frame at a time in seconds.", time=NUM),
    _tool("report", "Report one mistake at a time in seconds.", time=NUM, what={"type": "string"}),
    _tool("finish", "Say that the whole clip has been checked."),
]

TEXT = {"type": "string"}
JUMP_TOOLS = [
    _tool("find_jumps", "List the times where the picture changes suddenly."),
    _tool("compare", "Two large frames, just before and just after a time in seconds.", time=NUM),
    _tool("judge", "Say what is different in the two frames you just compared, then what it is. Say what the mistake is "
          "only if it is one.", difference=TEXT, verdict={"type": "string", "enum": VERDICTS}, what=TEXT),
    *TOOLS]


def _shape(tools):
    """One tool call: a tool's name with exactly the arguments that tool takes."""
    calls = []

    def add(name, props):
        props = {k: {**v, "maxLength": 200} if v == TEXT else v for k, v in props.items()}
        calls.append({"type": "object", "required": ["name", "arguments"], "properties": {
            "name": {"type": "string", "enum": [name]},
            "arguments": {"type": "object", "properties": props, "required": list(props)}}})
    for tool in (t["function"] for t in tools):
        if tool["name"] == "judge":  # the mistake is described only when the verdict says there is one
            add("judge", {"difference": TEXT, "verdict": {"type": "string", "enum": VERDICTS[:-1]}})
            add("judge", {"difference": TEXT, "verdict": {"type": "string", "enum": VERDICTS[-1:]}, "what": TEXT})
        else:
            add(tool["name"], tool["parameters"]["properties"])
    return {"type": "json_schema", "json_schema": {"name": "tool_call", "schema": {"anyOf": calls}}}


def _answers_shape(kinds):
    """For every question what and where first, then yes or no."""
    answer = {"type": "object", "required": ["what_and_where", "answer"], "properties": {
        "what_and_where": {"type": "string", "maxLength": 120}, "answer": {"type": "string", "enum": ["yes", "no"]}}}
    return {"type": "json_schema", "json_schema": {"name": "answers", "schema": {
        "type": "object", "properties": {k: answer for k in kinds}, "required": list(kinds)}}}


def _as_tool_call(message, number):
    """Turn a fixed-shape answer into an ordinary tool call; one that was cut off counts as an empty answer."""
    try:
        call = json.loads(message.content or "")
        call = {"id": f"call_{number}", "type": "function",
                "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])}}
    except (ValueError, KeyError, TypeError):
        return message.model_copy(update={"content": ""})
    return type(message).model_validate({"role": "assistant", "tool_calls": [call]})


def load_env(path=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")):
    """Read KEY=value lines; variables that are already set win."""
    if os.path.exists(path):
        with open(path, encoding="utf-8-sig") as f:
            for line in f:
                key, eq, value = line.strip().partition("=")
                if eq and not key.startswith("#"):
                    os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def _without_paths(span, hint):
    """The library adds the full command line to every root span, whatever the settings."""
    attributes = span.get("attributes") or {}
    if "process.command_args" in attributes:
        attributes["process.command_args"] = ["evaluate.py"]
    return span


def init_sentry(version):
    """Tracing is on only when SENTRY_DSN is set. Frames are not sent, only the text."""
    load_env()
    if os.environ.get("SENTRY_DSN"):
        # We write the spans ourselves; the automatic OpenAI ones would count each call twice.
        # The standard library ones, server_name and local variables would send file paths and the PC's name,
        # and so would crash reports, which stay in the console.
        sentry_sdk.init(dsn=os.environ["SENTRY_DSN"], traces_sample_rate=1.0, server_name="studio-pc",
                        disabled_integrations=[OpenAIIntegration(), StdlibIntegration(), ArgvIntegration()],
                        before_send_span=_without_paths, before_send=lambda event, hint: None,
                        data_collection={"user_info": False, "http_bodies": [], "stack_frame_variables": False},
                        release=f"script-supervisor@{version}")


def _image(img):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}}


class Supervisor:
    def __init__(self, client, clip, version="v1"):
        self.version, self.rules = version, VERSIONS[version]
        self.client, self.clip, self.model = client, clip, self.rules.model
        self.reports, self.finished = [], False
        self.tools = JUMP_TOOLS if self.rules.jumps else TOOLS
        self.listed = None  # times from find_jumps where part of the picture changes
        self.compared, self.open = [], None  # times that were compared, and the one still to be judged
        self.seen = set()  # times of every frame the model was given
        self.log = []  # what was said and done, without the pictures
        self.trace_id, self.conversation_id = None, uuid.uuid4().hex  # one conversation ID for each video run
        self.answers = {}  # question: "yes: words" or "no: words", from the latest request
        self.usage = {"input": 0, "output": 0, "calls": 0, "tool_errors": 0}

    def _ids(self):
        """Extra attributes for agent and chat spans."""
        if not self.rules.more_tracing:
            return {}
        return {"gen_ai.provider.name": "ollama", "gen_ai.conversation.id": self.conversation_id}

    # Each tool returns (text for the model, picture or None).
    def look_across(self, start, end, count):
        count = max(2, min(int(count), 6))
        end = min(end, self.clip.length - 0.05)
        img, times = self.clip.sheet(max(0, start), end, count)
        self.seen.update(times)
        return "Left to right, seconds: " + ", ".join(f"{t:.1f}" for t in times), img

    def look_closer(self, time):
        img = self.clip.frame(time)
        self.seen.add(time)
        return f"Frame at {time:.1f} seconds", img

    def find_jumps(self):
        partial, whole = self.clip.jumps()
        self.listed = partial
        return ("Part of the picture changes at: " + (", ".join(f"{t:.1f}" for t in partial) or "no time")
                + ". Cut or fade, nearly all of it changes, at: " + (", ".join(f"{t:.1f}" for t in whole) or "no time")
                + ". " + self._next_jump()), None

    def _left(self):
        return [t for t in self.listed if not any(abs(t - c) < 0.25 for c in self.compared)]

    def _next_jump(self):
        return f"Compare {self._left()[0]:.1f} next." if self._left() else "Every partial change has been compared."

    def compare(self, time):
        if any(abs(time - c) < 0.05 for c in self.compared):
            return "Already compared. " + (self._next_jump() if self.listed is not None else "Call find_jumps."), None
        before, after = max(0, time - 0.3), min(time + 0.3, self.clip.length - 0.05)
        img = self.clip.pair(before, after)
        self.seen.update((before, after))
        self.compared.append(time)
        self.open = time
        return f"Before is {before:.1f} seconds, after is {after:.1f} seconds. {QUESTION}", img

    def judge(self, difference, verdict, what=""):
        if self.open is None:
            raise ValueError("compare a time first")
        time, self.open = self.open, None
        noted = self.report(time, what or difference)[0] + ". " if verdict == VERDICTS[-1] else ""
        return noted + (self._next_jump() if self.listed is not None else "Call find_jumps."), None

    def report(self, time, what):
        if self.rules.jumps:
            if not any(abs(time - t) <= 0.35 for t in self.seen):
                return f"Not noted: you have not looked at {time:.1f} seconds", None
            if any(abs(time - r["time"]) < 1 for r in self.reports):
                return "Not noted: you already reported a mistake at that moment", None
        self.reports.append({"time": float(time), "what": what})
        return "Noted", None

    def largest_gap(self):
        """The longest stretch without a frame, as (start, end)."""
        marks = [0.0, *sorted(self.seen), self.clip.length]
        return max(zip(marks, marks[1:]), key=lambda g: g[1] - g[0])

    def finish(self):
        if self.rules.jumps:
            if self.listed is None:
                return "Not finished: call find_jumps first.", None
            if self._left():
                return "Not finished: " + self._next_jump(), None
        start, end = self.largest_gap()
        # A little slack, because the model rounds the times it asks for.
        if self.rules.max_gap and end - start > self.rules.max_gap + 0.1:
            step = self.rules.max_gap
            return (f"Not finished: you have seen nothing between {start:.1f} and {end:.1f} seconds. "
                    f"Look across {start:.1f} to {min(end, start + 5 * step):.1f} with 6 frames."), None
        self.finished = True
        return "Done", None

    def _run_tool(self, call):
        name, raw = call.function.name, call.function.arguments or "{}"
        with sentry_sdk.start_span(name=f"execute_tool {name}", attributes={
                "sentry.op": "gen_ai.execute_tool", "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": name, "gen_ai.tool.call.arguments": raw}) as span:
            try:
                if name not in {t["function"]["name"] for t in self.tools}:
                    raise ValueError(f"there is no tool called {name}")
                given = json.loads(raw)
                if name == "judge":  # so the trace shows what it saw and why it stayed silent
                    span.set_attributes({"supervisor.difference": str(given.get("difference")),
                                         "supervisor.verdict": str(given.get("verdict")),
                                         "supervisor.judged_seconds": round(self.open or 0, 2)})
                text, img = getattr(self, name)(**given)
            except (ValueError, TypeError) as err:
                # The model can recover from a bad call, but the trace has to show it as a failure.
                self.usage["tool_errors"] += 1
                span.status = "error"
                text, img = f"Error: {err}", None
            span.set_attribute("gen_ai.tool.call.result", text)
        self.log.append({"tool": name, "arguments": raw, "result": text, "picture": img is not None})
        return text, img

    def _ask(self, messages, answers=None):
        with sentry_sdk.start_span(name=f"chat {self.model}", attributes={
                "sentry.op": "gen_ai.chat", "gen_ai.operation.name": "chat",
                "gen_ai.request.model": self.model, **self._ids()}) as span:
            if answers:
                shape = {"response_format": _answers_shape(answers)}
            else:
                # A comparison has to be judged before anything else.
                allowed = [t for t in self.tools if (t["function"]["name"] == "judge") == (self.open is not None)]
                shape = {"tools": self.tools, **({"response_format": _shape(allowed)} if self.rules.fixed_shape else {})}
            res = self.client.chat.completions.create(model=self.model, messages=messages, temperature=0,
                                                      **self.rules.request, **shape)
            used, choice = res.usage, res.choices[0]
            # Ollama returns the thinking as "reasoning". Its length goes to Sentry, its text only to our own log.
            thinking = getattr(choice.message, "reasoning", None) or ""
            if self.rules.fixed_shape:
                choice.message = _as_tool_call(choice.message, self.usage["calls"])
            span.set_attributes({"gen_ai.response.model": res.model or self.model,
                                 "gen_ai.usage.input_tokens": used.prompt_tokens,
                                 "gen_ai.usage.output_tokens": used.completion_tokens,
                                 "gen_ai.response.finish_reasons": [choice.finish_reason],
                                 "supervisor.thinking_characters": len(thinking)})
            if not choice.message.tool_calls and not choice.message.content:
                span.status = "error"  # an empty answer is a failure, even though the request worked
        self.usage["input"] += used.prompt_tokens
        self.usage["output"] += used.completion_tokens
        self.usage["calls"] += 1
        self.log.append({"model": choice.message.content, "tool_calls": len(choice.message.tool_calls or []),
                         "finish_reason": choice.finish_reason, "thinking": thinking,
                         "input": used.prompt_tokens, "output": used.completion_tokens})
        return choice.message

    def _forget_old_pictures(self, messages):
        if self.rules.keep_pictures is None:
            return
        shown = [m for m in messages if m["role"] == "user" and isinstance(m["content"], list)]
        for m in shown[:-self.rules.keep_pictures]:
            m["content"] = "(pictures seen earlier: " + "; ".join(c["text"] for c in m["content"] if c["type"] == "text") + ")"

    def _question(self, img, about, kinds):
        """A fresh conversation about one picture. Returns {kind: what and where} for every yes, or None if unreadable."""
        listed = "\n".join(f"{k}: {({**QUESTIONS, **self.rules.reworded})[k]}" for k in kinds)
        msg = self._ask([{"role": "system", "content": JUDGE},
                         {"role": "user", "content": [{"type": "text", "text": about}, _image(img),
                                                      {"type": "text", "text": listed}]}], answers=kinds)
        self.answers = {k: "unreadable" for k in kinds}
        try:
            given = json.loads(msg.content or "")
            yes = {k: given[k]["what_and_where"] for k in kinds if given[k]["answer"] == "yes"}
        except (ValueError, KeyError, TypeError):
            return None
        self.answers = {k: f"{given[k]['answer']}: {given[k].get('what_and_where', '')}" for k in kinds}
        return yes

    def _check(self, time):
        """Two frames and all questions, then one frame again for every yes. Code turns two yeses into a report."""
        before, after = max(0, time - 0.3), min(time + 0.3, self.clip.length - 0.05)
        with sentry_sdk.start_span(name="invoke_agent continuity-judge", attributes={
                "sentry.op": "gen_ai.invoke_agent", "gen_ai.operation.name": "invoke_agent",
                "gen_ai.agent.name": "continuity-judge", "gen_ai.request.model": self.model,
                "supervisor.compared_seconds": round(time, 2), **self._ids()}) as span:
            self.seen.update((before, after))
            first = self._question(self.clip.pair(before, after), "Two frames of the video, just before and just after a "
                                   "sudden change. The same thing in both frames is normal; look inside each frame.", list(QUESTIONS))
            first_answers, second_answers, agreed = self.answers, {}, {}
            looks = [(kind, side) for kind in first or {} for side in
                     (("before", "after") if kind in self.rules.second_on_both else ("after",))]
            for kind, side in looks:
                again = self._question(self.clip.frame({"before": before, "after": after}[side]), "One frame of the video.", [kind])
                # With one look the name of the question is enough; with two the trace has to say which frame it was.
                second_answers[f"{kind}, frame {side}" if self.rules.second_on_both else kind] = self.answers[kind]
                if again is None:
                    first = None
                    break
                for k, what in again.items():
                    agreed.setdefault(k, what)
            if first is None:
                span.status = "error"
                self.usage["tool_errors"] += 1
            normal = "blank" in agreed and (time <= ENDS or time >= self.clip.length - ENDS)
            if normal:
                del agreed["blank"]
            span.set_attributes({"supervisor.first_yes": ", ".join(first or {}) or "none",
                                 "supervisor.second_yes": ", ".join(agreed) or "none",
                                 "supervisor.what_and_where": "; ".join((first or {}).values()),
                                 "supervisor.fade_at_the_end": normal})
            if self.rules.more_tracing:
                span.set_attributes({"supervisor.first_answers": json.dumps(first_answers),
                                     "supervisor.second_answers": json.dumps(second_answers) if second_answers else "not asked"})
        self.log.append({"compared": time, "first": first, "agreed": agreed, "fade_at_the_end": normal, **({
            "judge_span_id": span.span_id, "first_answers": first_answers, "second_answers": second_answers}
            if self.rules.more_tracing else {})})
        self.compared.append(time)
        for kind, what in agreed.items():
            self.reports.append({"time": float(time), "what": what, "kind": kind})
        return first is not None

    def _check_all(self):
        with sentry_sdk.start_span(name="execute_tool find_jumps", attributes={
                "sentry.op": "gen_ai.execute_tool", "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": "find_jumps"}) as span:
            partial, whole = self.clip.jumps(20, skip_captions=True)
            self.listed = sorted({*partial, *whole})
            text = f"partial: {partial}, cut or fade: {whole}"
            span.set_attribute("gen_ai.tool.call.result", text)
        self.log.append({"tool": "find_jumps", "arguments": "{}", "result": text, "picture": False})
        self.finished = all([self._check(time) for time in self.listed])

    def run(self):
        messages = [{"role": "system", "content": SYSTEM_JUMPS if self.rules.jumps else SYSTEM},
                    {"role": "user", "content": f"The clip is {self.clip.length:.1f} seconds long. Check it."}]
        if self.rules.own_trace:
            sentry_sdk.traces.new_trace()
        with sentry_sdk.start_span(name="invoke_agent script-supervisor", parent_span=None, attributes={
                "sentry.op": "gen_ai.invoke_agent", "gen_ai.operation.name": "invoke_agent",
                "gen_ai.agent.name": "script-supervisor", "gen_ai.request.model": self.model, **self._ids()}) as span:
            if self.rules.more_tracing:
                self.trace_id = span.trace_id
                self.log.append({"trace_id": self.trace_id, "conversation_id": self.conversation_id})
            nudges = self.rules.nudges
            if self.rules.questions:
                self._check_all()
            for _ in range(0 if self.rules.questions else self.rules.max_turns):
                self._forget_old_pictures(messages)
                msg = self._ask(messages)
                messages.append(msg.model_dump(exclude_none=True, exclude={"reasoning"} if self.rules.request else None))
                if not msg.tool_calls:
                    if not nudges:
                        break
                    nudges -= 1
                    messages.append({"role": "user", "content": "Go on by calling a tool. Call finish when you are done."})
                    continue
                pictures = []
                for call in msg.tool_calls:
                    text, img = self._run_tool(call)
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": text})
                    if img:
                        pictures += [{"type": "text", "text": text}, _image(img)]
                if self.finished:
                    break
                if pictures:
                    messages.append({"role": "user", "content": pictures})
            start, end = self.largest_gap()
            span.set_attributes({"supervisor.reports": len(self.reports), "supervisor.finished": self.finished,
                                 "supervisor.version": self.version, "supervisor.frames_seen": len(self.seen),
                                 "supervisor.largest_gap_seconds": round(end - start, 2),
                                 "supervisor.jumps_listed": len(self.listed or []), "supervisor.compared": len(self.compared),
                                 "gen_ai.usage.input_tokens": self.usage["input"],
                                 "gen_ai.usage.output_tokens": self.usage["output"]})
        return self.reports
