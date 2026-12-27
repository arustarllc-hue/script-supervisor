# Script supervisor

An agent that watches a finished animated video and says when something is wrong: something there twice, a copied patch, a second caption, a black picture. It runs on one home graphics card with an open-weight vision model (`qwen3-vl:8b` on Ollama), and every step is traced in Sentry.

It was made for the [Sentry Agent Tracing Challenge](https://dev.to/challenges/sentry-2026-12-02) on DEV.

## The results

The code was frozen, then run once on 27 tales it had never seen, each one clean and with four planted mistakes.

| | v4 | v8, final |
|---|---|---|
| Right mistake at the right time | 3 of 108 | 81 of 108 |
| False alarms in 135 runs | 363 | 28 |

v9 came later. It fixes one bug that the traces showed, and was run on the clean and black-picture copies of the same tales: 26 of 27 black pictures instead of 21, with the same 11 false alarms. It checks the fix and is not a new score.

Count these numbers again from the saved runs, with no model, video or package needed:

```
python recount.py
```

## The files

- `agent.py`: the agent, its versions (`VERSIONS`), its tools and its Sentry spans
- `frames.py`: reads frames with ffmpeg and plants the mistakes at known times
- `evaluate.py`: runs the agent on the clean and faulty copies and scores it
- `test_agent.py`: 23 tests with a fake model
- `frozen/`: `agent.py` and `evaluate.py` as they were for the final test
- `results/`: one line for each run. `v1-to-v8.jsonl` has the practice runs (`"split": "tune"`) and the final test (`"held"`), `v9.jsonl` has the follow-up, and `v8-traces.jsonl` has ten unscored runs of one tale with more tracing (v8.1 and v8.2)
- `transcripts/`: what the agent did, step by step, in six of the runs

The videos are not here. Any video works for a try, but the numbers above belong to our tales.

## Try it

You need Python (the tests were run on 3.13), ffmpeg, Ollama and an NVIDIA card with `nvidia-smi`.

```
pip install -r requirements.txt
python -m unittest test_agent
ollama pull qwen3-vl:8b
ollama create qwen3-vl-nothink -f Modelfile
python evaluate.py --split tune --version v9 my_video.mp4
```

If the first line of output, `tales:`, is empty, use `--split held` instead: which split a video belongs to is fixed by its file name. Ollama needs a context of 32,768 tokens (`OLLAMA_CONTEXT_LENGTH=32768`).

Tracing is off until you set `SENTRY_DSN`, in the environment or in a `.env` file. Only text goes to Sentry, never the pictures.

## What it can't tell you

The planted mistakes start suddenly and are of four known kinds. We haven't measured how well it finds real ones. A second copy and a copied patch are both a pasted rectangle, so either name counts for both; by exact name, 81 would be 63.
