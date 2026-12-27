"""Counts the numbers in the write-up again from the saved runs. Needs no model, no video and no packages."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    with open(os.path.join(HERE, "results", name), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def summary(runs):
    planted = [r for r in runs if r["fault"]]
    clean = [r for r in runs if not r["fault"]]
    return {"runs": len(runs), "finished": sum(r["finished"] for r in runs),
            "right kind at the right time": f"{sum(bool(r['right_kind']) for r in planted)} of {len(planted)}",
            "false alarms": sum(r["false_alarms"] for r in runs),
            "clean videos without one": f"{sum(not r['false_alarms'] for r in clean)} of {len(clean)}"}


def main():
    before, after = load("v1-to-v8.jsonl"), load("v9.jsonl")
    held = [r for r in before if r["split"] == "held"]
    print("The final test, 27 held-out tales")
    for version in ("v4", "v8"):
        print(" ", version, summary([r for r in held if r["version"] == version]))
    print("The follow-up, the same 27 tales, clean and with the black picture")
    same = [r for r in held if r["version"] == "v8" and r["fault"] in (None, "blank")]
    print("  v8", summary(same))
    print("  v9", summary(after))


if __name__ == "__main__":
    main()
