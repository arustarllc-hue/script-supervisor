"""Score the agent on clean and faulty versions of each video. Results are appended to results.jsonl."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import time
import urllib.request

import sentry_sdk
from openai import APIConnectionError, APITimeoutError, InternalServerError, OpenAI

from agent import VERSIONS, Supervisor, init_sentry
from frames import KINDS, LOOKS_LIKE, Clip, Fault, duration

NEAR = 0.75  # seconds a report may miss the fault by


def tale_of(path):
    """The Shade for 1_The_Shade_under10MB.mp4 and every other copy of it, dated or not."""
    name = re.sub(r"[_-]+", " ", os.path.splitext(os.path.basename(path))[0]).lower()
    name = re.sub(r"\b(\d+|\w*under10mb|upload|copy|corrected|final|fixed|v\d+|tiktok|instagram|facebook|youtube)\b", " ", name)
    return " ".join(name.split())


def split_of(path):
    """Fixed by tale, so copies of one tale are never on both sides."""
    return "held" if hashlib.sha256(tale_of(path).encode()).digest()[0] % 2 else "tune"


def cases(path):
    yield None
    length = duration(path)
    for i, kind in enumerate(KINDS):
        start = length * (0.2 + 0.15 * i)
        yield Fault(kind, start, start + 2.0)


def score(reports, fault):
    hits = [r for r in reports if fault and fault.start - NEAR <= r["time"] <= fault.end + NEAR]
    return {"found": bool(hits), "false_alarms": len(reports) - len(hits)}


# Which kinds count as right. duplicate and vanish are the same operation, a rectangle of the picture pasted somewhere
# else, and only differ in place and size, so "there twice" and "a copied patch" are both true of both.
RIGHT = {"duplicate": {"duplicate", "vanish"}, "vanish": {"duplicate", "vanish"}, "caption_low": {"caption_low"}, "blank": {"blank"}}
QUOTED = re.compile(r"(?<!\w)'(?:[^']|(?<=\w)'(?=\w))*'(?!\w)")


def kind_of(report):
    """The kind a report names. v1 to v6 wrote free text: only words that name exactly one kind count, else None."""
    if "kind" in report:
        return report["kind"]
    kinds = set()
    for part in re.split(r"[,.;()]|\band\b", QUOTED.sub("", report["what"].lower())):
        if re.search(r"\b(text|caption)", part):
            if re.search(r"duplicat|twice|second|bottom|push", part):
                kinds.add("caption_low")
        elif re.search(r"\bblack\b|empty picture", part):
            kinds.add("blank")
        elif re.search(r"twice|duplicate|two places", part):
            kinds.add("duplicate")
        elif re.search(r"cover|patch|overlap", part):
            kinds.add("vanish")
        elif re.search(r"vanish|disappear|\bgone\b|replaced", part):
            kinds.add("other")
    return kinds.pop() if len(kinds) == 1 else None


def right_kind(reports, fault):
    """The main score: a report near the planted mistake that names its kind. None when its words name no single kind."""
    if not fault:
        return None
    kinds = [kind_of(r) for r in reports if fault.start - NEAR <= r["time"] <= fault.end + NEAR]
    if any(k in RIGHT[fault.kind] for k in kinds):
        return True
    return None if None in kinds else False


def wait_for_gpu(url):
    """Between two runs our model is idle, so a busy graphics card means somebody else needs it: free it and wait."""
    def busy():
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.strip()
        return out.isdigit() and int(out) > 30
    calm = 0
    while calm < 2:
        if not busy():
            calm += 1
            time.sleep(0.5)
            continue
        time.sleep(3)
        if busy():
            calm = -4  # after a pause it has to stay calm for longer
            print("paused: the graphics card is busy", flush=True)
            for model in {v.model for v in VERSIONS.values()}:
                body = json.dumps({"model": model, "keep_alive": 0}).encode()
                urllib.request.urlopen(urllib.request.Request(url.rsplit("/v1", 1)[0] + "/api/generate", body), timeout=60).read()
            time.sleep(60)


def jump_score(jumps, fault, clean):
    """Did the list have the moment the planted mistake begins or ends? A time is up to 0.2 s after the change.
    Times that the clean clip has in the same list do not count: a real cut can be there by chance."""
    def near(times, usual):
        return any(-0.05 <= t - edge <= 0.25 for t in times if t not in usual
                   for edge in (fault.start, fault.end)) if fault else None
    return {"jumps_partial": len(jumps[0]), "jumps_whole": len(jumps[1]),
            "listed_partial": near(jumps[0], clean[0]), "listed_whole": near(jumps[1], clean[1])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--split", choices=("tune", "held"), required=True)
    ap.add_argument("--version", choices=VERSIONS, required=True)
    args = ap.parse_args()
    init_sentry(args.version)
    url = os.environ.get("MODEL_URL", "http://localhost:11434/v1")
    client = OpenAI(base_url=url, api_key="local", timeout=600, max_retries=0)
    done = set()  # a batch that was stopped goes on where it was; nothing is run twice
    if os.path.exists("results.jsonl"):
        with open("results.jsonl") as f:
            done = {(r["version"], r["video"], r["fault"]) for r in map(json.loads, f)}
    rows, chosen = [], {}
    for path in args.videos:  # one copy of each tale
        if split_of(path) == args.split:
            chosen.setdefault(tale_of(path), path)
    print("tales:", ", ".join(sorted(chosen)))
    os.makedirs("transcripts", exist_ok=True)
    for tale, path in sorted(chosen.items()):
        for fault in cases(path):
            if (args.version, os.path.basename(path), fault.kind if fault else None) in done:
                print("already done:", tale, fault.kind if fault else "clean", flush=True)
                continue
            for tries_left in (2, 1, 0):
                wait_for_gpu(url)
                agent, began, timed_out = Supervisor(client, Clip(path, fault), version=args.version), time.time(), False
                try:
                    agent.run()
                except APITimeoutError:  # a failed run, but no reason to stop the others
                    timed_out = True
                except (APIConnectionError, InternalServerError) as err:  # the server broke down, not the agent
                    print("server failure, tries left:", tries_left, "|", str(err)[:200], flush=True)
                    if not tries_left:
                        raise
                    time.sleep(60)
                    continue
                break
            reports = agent.reports
            log = f"transcripts/{args.version}-{tale.replace(' ', '-')}-{fault.kind if fault else 'clean'}.json"
            with open(log, "w") as f:
                json.dump(agent.log, f, indent=1)
            row = {"version": args.version, "split": args.split, "model": agent.model, "video": os.path.basename(path),
                   "fault": fault.kind if fault else None,
                   "looks_like": LOOKS_LIKE[fault.kind] if fault else None, "seconds": round(time.time() - began, 1),
                   "finished": agent.finished, "timed_out": timed_out,
                   "fault_time": [round(fault.start, 2), round(fault.end, 2)] if fault else None,
                   "right_kind": right_kind(reports, fault),
                   # False when no frame it was given had the fault, so it had no chance to see it
                   "shown": any(fault.covers(t) for t in agent.seen) if fault else None,
                   "largest_gap": round(max(0, agent.largest_gap()[1] - agent.largest_gap()[0]), 2), "reports": reports, **score(reports, fault), **agent.usage}
            if agent.rules.more_tracing:
                row.update(trace_id=agent.trace_id, conversation_id=agent.conversation_id, started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(began)))
            if agent.rules.jumps or agent.rules.questions:  # what the code alone found, so the model gets no credit for it
                how = {"limit": 20, "skip_captions": True} if agent.rules.questions else {}
                row.update(jump_score(Clip(path, fault).jumps(**how), fault, Clip(path).jumps(**how)))
            rows.append(row)
            with open("results.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
    faulty = [r for r in rows if r["fault"]]
    if faulty:
        print(f"{args.version} {args.split}: right kind {sum(bool(r['right_kind']) for r in faulty)}, found {sum(r['found'] for r in faulty)} of {len(faulty)}, "
              f"shown {sum(r['shown'] for r in faulty)}, {sum(r['false_alarms'] for r in rows)} false alarms in {len(rows)} runs, "
              f"{sum(r['input'] for r in rows) // len(rows)} input tokens a run")
        if "listed_partial" in faulty[0]:
            clean = [r["jumps_partial"] for r in rows if not r["fault"]]
            print(f"code alone: listed {sum(r['listed_partial'] for r in faulty)} of {len(faulty)} as partial changes, "
                  f"{sum(r['listed_whole'] and not r['listed_partial'] for r in faulty)} more as cut or fade; on clean clips it lists {clean}")
    sentry_sdk.flush()


if __name__ == "__main__":
    main()
