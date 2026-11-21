"""Generate AI "mirrors" of human YouTube transcripts: AI-written scripts for
the same kind of video, on the same topic, at a similar length. Pairing each
human transcript with an AI script on the same subject forces the classifier
to learn authorship rather than topic or length.

Prompts and filters live in src/detector/mirrors.py (adapted from the
mirror-prompting method in Pangram's technical report):
  - "title":    double prompt - get a title for the video, then write a script for it
  - "continue": start from the transcript's opening words and continue the script
Generated scripts are cleaned of AI tells (preambles, titles, stage directions,
speaker labels, repetition loops...) and discarded if tells remain.

Generators (see src/detector/generators.py) can be local Hugging Face models
or API models with a provider prefix:

    python scripts/generate_mirrors.py --input data/processed/dataset.csv \
        --generator anthropic:claude-haiku-5-5 --generator anthropic:claude-sonnet-5-5 \
        --generator openai:gpt-6-luna --generator openai:gpt-6.1-sol \
        --generator gemini:gemini-3.8-flash --generator gemini:gemini-4-argon \
        --out data/mirrors/round0_api.csv

With --assign rotate (default) each text is mirrored by ONE generator, cycling
through the list; with --assign all every generator mirrors every text. API
generators run --workers requests in parallel. API keys come from the
environment or a git-ignored .env file in the project root.

Progress is saved to --out every --save-every mirrors. Re-running the same
command resumes: (generator, source row) pairs already in --out are skipped.

--batch sends API requests through each provider's batch API (about half
price; replies within 24 hours, usually much sooner). The run waits and polls
every --poll-seconds; batch ids and replies are kept in --batch-dir (default:
<out>.batch/), so an interrupted run resumes with the same command without
re-sending or re-paying. See src/detector/batch.py. Test with --limit first.

The input should have a `domain` column so the prompt asks for the right kind
of video. Output: the human rows (label 0) plus the mirrors (label 1),
sharing `group` and `split`, ready for merge_data.py.
"""
import argparse
import hashlib
import random
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from detector.batch import BATCH_PROVIDERS, BatchGenerator, BatchRunner, set_task
from detector.generators import Refused, load_dotenv, make_generator, parse_spec
from detector.mirrors import (DEFAULT_STRATEGIES, DOMAINS, FORMATS, STRATEGIES, clean_script, clean_title, continue_messages, max_new_tokens_for,
                              script_from_title_messages, target_words, title_messages)
from detector.text import chunk_position


def make_mirror(gen, text, domain, strategy, temperature, word_cap, position="full", fmt=None):
    """Run one mirror prompt. Returns (script or None, reason, title or None)."""
    n_words = target_words(text, cap=word_cap)
    title = None
    if strategy in ("title", "casual"):
        title = clean_title(gen.chat(title_messages(text), 40, 0.7))
        if not title:
            return None, "no_title", None
        messages = script_from_title_messages(text, title, domain, n_words, position, fmt,
                                              casual=strategy == "casual")
    else:
        messages = continue_messages(text, domain, n_words, position=position, fmt=fmt)
    raw = gen.chat(messages, max_new_tokens_for(n_words), temperature)
    script, reason = clean_script(raw)
    return script, reason, title


def mirror_one(gen, r, src_index, args, rng_seed):
    """All attempts for one source row. Returns (row dict or None, Counter of outcomes)."""
    rng = random.Random(rng_seed)
    stats = Counter()
    domain = r.get("domain")
    fmt = r.get("format")
    position = chunk_position(r.get("chunk_index"), r.get("n_chunks"))
    for _attempt in range(1 + args.retries):
        strategy = rng.choice(args.strategies)
        temp = rng.choice(args.temperatures)
        try:
            script, reason, title = make_mirror(gen, str(r["text"]), domain, strategy, temp,
                                                args.word_cap, position, fmt)
        except Refused:
            script, reason, title = None, "refusal", None
        except Exception as e:   # network / API errors after the SDK's own retries
            script, reason, title = None, f"api_error:{type(e).__name__}", None
            if not gen.is_api:
                raise
        stats[reason] += 1
        if script:
            row = {"text": script, "label": 1, "group": r["group"], "generator": gen.name,
                   "temperature": temp if gen.sends_temperature else None, "prompt_strategy": strategy,
                   "mirror_title": title, "mirror_position": position, "source": "mirror",
                   "src_index": src_index}
            for col in ("domain", "format", "split", "chunk_index", "n_chunks"):   # mirror follows its source
                if col in r and pd.notna(r[col]):
                    row[col] = r[col]
            return row, stats
    stats["gave_up"] += 1
    return None, stats


def stable_seed(*parts) -> int:
    """Same seed on every run (Python's hash() of strings changes per process)."""
    return int(hashlib.sha1("|".join(map(str, parts)).encode("utf-8")).hexdigest()[:8], 16)


def save(human, rows, path):
    out = pd.concat([human, pd.DataFrame(rows)], ignore_index=True) if rows else human
    tmp = Path(str(path) + ".tmp")
    out.to_csv(tmp, index=False)
    tmp.replace(path)


PROBE = [{"role": "user", "content": "Reply with the single word OK."}]


def run_batch(args, src, jobs, done, rows, human, out_path, stats, lock):
    """--batch: every generator's rows run at once; requests go out as provider batches."""
    runner = BatchRunner(poll_seconds=args.poll_seconds)
    state_dir = Path(args.batch_dir or str(out_path) + ".batch")
    tasks, gens, since_save = [], [], [0]
    for spec, idxs in jobs.items():
        provider, _ = parse_spec(spec)
        if provider not in BATCH_PROVIDERS:
            raise SystemExit(f"--batch needs API generators ({', '.join(BATCH_PROVIDERS)}); got {spec}")
        sync = make_generator(spec)
        todo = [i for i in idxs if (sync.name, int(i)) not in done]
        print(f"{spec}: {len(todo)} texts to mirror ({len(idxs) - len(todo)} already done)")
        if not todo:
            continue
        try:   # one tiny direct call settles which parameters this model accepts (and checks key/credit)
            sync.chat(PROBE, 16, 0.7)
        except Exception as e:
            print(f"WARNING {spec}: test call failed ({type(e).__name__}: {str(e)[:300]}). Out of credit? "
                  f"Skipping this generator; the others continue. Re-run the same command after topping up.")
            continue
        bg = BatchGenerator.from_generator(sync, provider, runner, state_dir)
        gens.append((spec, bg))
        for i in todo:
            def task(i=int(i), bg=bg, spec=spec, r=src.loc[i].to_dict()):
                set_task(f"{spec}|{i}")
                row, s = mirror_one(bg, r, i, args, stable_seed(args.seed, spec, i))
                with lock:
                    stats.update(s)
                    if row:
                        rows.append(row)
                        since_save[0] += 1
                        if since_save[0] >= args.save_every:
                            save(human, rows, out_path)
                            since_save[0] = 0
            tasks.append(task)
    print(f"batch mode: {len(tasks)} texts; state in {state_dir}")
    try:
        runner.run(tasks)
    finally:   # whatever happens (error, Ctrl+C), keep every mirror made so far
        with lock:
            save(human, rows, out_path)
    for spec, bg in gens:
        made = sum(1 for r in rows if r["generator"] == bg.name)
        print(f"{spec}: {made} mirrors total, {bg.submitted} requests sent this run, "
              f"batch token usage (billed at the batch rate): {dict(getattr(bg, 'usage', {}))}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="CSV of human transcripts (text, group, domain, split)")
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--generator", action="append", required=True,
                    help="local HF model id, or anthropic:/openai:/gemini:<model> (repeatable)")
    ap.add_argument("--assign", choices=["rotate", "all"], default="rotate",
                    help="rotate: one generator per text; all: every generator mirrors every text")
    ap.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=list(DEFAULT_STRATEGIES),
                    help="prompt strategies, picked at random per text")
    ap.add_argument("--temperatures", type=float, nargs="+", default=[0.7, 0.9, 1.1],
                    help="sampling temperatures (ignored by API models that reject temperature)")
    ap.add_argument("--word-cap", type=int, default=900, help="max target length in words")
    ap.add_argument("--retries", type=int, default=2, help="extra attempts when a sample is discarded")
    ap.add_argument("--limit", type=int, help="only mirror the first N texts")
    ap.add_argument("--workers", type=int, default=8, help="parallel requests per API generator")
    ap.add_argument("--save-every", type=int, default=25, help="checkpoint --out every N mirrors")
    ap.add_argument("--max-consecutive-errors", type=int, default=20,
                    help="stop a generator after this many texts in a row fail with API errors "
                         "(e.g. out of credit); re-run the same command later to resume")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", action="store_true", help="use the providers' batch APIs (about half price)")
    ap.add_argument("--batch-dir", help="where batch ids and replies are kept (default: <out>.batch)")
    ap.add_argument("--poll-seconds", type=float, default=60, help="batch status check interval")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    loaded = load_dotenv()
    if loaded:
        print(f"Loaded from .env: {', '.join(loaded)}")

    src = pd.read_csv(args.input).rename(columns={args.text_col: "text"}).reset_index(drop=True)
    if args.limit:
        src = src.head(args.limit)
    if "group" not in src.columns:
        src["group"] = ["m_" + hashlib.sha1(str(t).encode("utf-8")).hexdigest()[:12] for t in src["text"]]
    if "domain" not in src.columns:
        print("No 'domain' column: prompts will ask for a generic YouTube video.")
    else:
        dom = src["domain"].astype(str).str.strip().str.lower()
        unknown = src.loc[~dom.isin([d.lower() for d in DOMAINS]), "domain"].value_counts(dropna=False)
        if len(unknown):
            print(f"WARNING: {int(unknown.sum())} rows have domain values with no prompt style; they get the "
                  f"generic prompt. Valid: {list(DOMAINS)}. Found: {unknown.to_dict()}")
    if "format" in src.columns:
        fmt = src["format"].dropna().astype(str).str.strip().str.lower()
        bad = fmt[(fmt != "") & ~fmt.isin(FORMATS)].value_counts()
        if len(bad):
            print(f"WARNING: unknown format values are ignored. Valid: {list(FORMATS)}. Found: {bad.to_dict()}")

    n_gen = len(args.generator)
    if args.assign == "rotate":
        jobs = {g: [i for i in src.index if i % n_gen == k] for k, g in enumerate(args.generator)}
    else:
        jobs = {g: list(src.index) for g in args.generator}

    human = src.assign(label=0, generator=src.get("generator", "human"))
    rows, done = [], set()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():   # resume
        prev = pd.read_csv(out_path)
        if "src_index" not in prev.columns:
            raise SystemExit(f"{args.out} exists but wasn't written by this version (no src_index); "
                             "choose a new --out.")
        rows = prev[(prev["label"] == 1) & prev["src_index"].notna()].to_dict("records")
        done = {(row["generator"], int(row["src_index"])) for row in rows}
        print(f"Resuming: {len(rows)} mirrors already in {args.out}")

    stats, lock = Counter(), threading.Lock()
    if args.batch:
        run_batch(args, src, jobs, done, rows, human, out_path, stats, lock)
        jobs = {}
    since_save = 0
    for spec, idxs in jobs.items():
        if not idxs:
            continue
        gen = make_generator(spec)
        todo = [i for i in idxs if (gen.name, int(i)) not in done]
        print(f"{spec}: {len(todo)} texts to mirror ({len(idxs) - len(todo)} already done)")
        if not todo:
            gen.close()
            continue
        workers = args.workers if gen.is_api else 1
        error_streak, stopped = 0, False
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(mirror_one, gen, src.loc[i].to_dict(), int(i), args,
                                   stable_seed(args.seed, spec, int(i))) for i in todo]
            for fut in tqdm(as_completed(futures), total=len(futures), desc=spec):
                if fut.cancelled():
                    continue
                row, s = fut.result()
                with lock:
                    stats.update(s)
                    if row:
                        rows.append(row)
                        since_save += 1
                        if since_save >= args.save_every:
                            save(human, rows, out_path)
                            since_save = 0
                    all_errors = not row and all(k.startswith("api_error") or k == "gave_up" for k in s)
                    error_streak = error_streak + 1 if all_errors else 0
                if error_streak >= args.max_consecutive_errors and not stopped:
                    stopped = True
                    for f in futures:
                        f.cancel()
                    print(f"\n{spec}: {error_streak} texts in a row failed with API errors "
                          f"(out of credit? rate limited?). Stopping this generator; "
                          f"re-run the same command later to resume.")
        gen.close()
        save(human, rows, out_path)
        usage = dict(getattr(gen, "usage", {}))
        made = sum(1 for r in rows if r["generator"] == gen.name)
        print(f"{spec}: {made} mirrors total, token usage this run: {usage}")

    save(human, rows, out_path)
    n_by_gen = Counter(r["generator"] for r in rows)
    print(f"Wrote {len(human)} human + {len(rows)} mirror rows -> {args.out}")
    print("Mirrors per generator:", dict(n_by_gen))
    print("Attempt outcomes:", dict(stats))


if __name__ == "__main__":
    main()
