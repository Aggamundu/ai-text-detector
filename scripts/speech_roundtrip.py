"""Speech round trip: text -> TTS audio -> speech-to-text transcript.

Real AI-script videos reach the detector as a *transcript of speech*, with
recognition errors, numbers as digits and so on, while our AI mirrors are
clean text. This script produces the realistic version, so you can measure
how much that gap costs (evaluate.py on the output) or train on it.

    python scripts/speech_roundtrip.py --input data/eval/round1_test.csv --label 1 --n 150 \
        --out data/eval/roundtrip_ai.csv

Uses OpenAI (OPENAI_API_KEY from .env). Each row gets a random voice. Output
keeps every input column; `text` becomes the transcript and the original goes
to `text_original`. Re-running resumes: rows already in --out are skipped.
"""
import argparse
import random
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from detector.generators import load_dotenv

VOICES = ["alloy", "ash", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer"]
MAX_TTS_CHARS = 4096


def roundtrip(client, text: str, voice: str, tts_model: str, stt_model: str) -> str:
    text = text[:MAX_TTS_CHARS]
    with tempfile.TemporaryDirectory() as tmp:
        audio = Path(tmp) / "speech.mp3"
        speech = client.audio.speech.create(model=tts_model, voice=voice, input=text, response_format="mp3")
        audio.write_bytes(speech.content)
        with audio.open("rb") as fh:
            result = client.audio.transcriptions.create(model=stt_model, file=fh)
    return result.text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", type=int, choices=[0, 1], help="only rows with this label")
    ap.add_argument("--n", type=int, help="random sample of this many rows")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tts-model", default="gpt-4o-mini-tts")
    ap.add_argument("--stt-model", default="whisper-1")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    load_dotenv()
    import openai
    client = openai.OpenAI(max_retries=5)

    df = pd.read_csv(args.input)
    if args.label is not None:
        df = df[df["label"] == args.label]
    if args.n and args.n < len(df):
        df = df.sample(args.n, random_state=args.seed)
    df = df.reset_index(drop=True)

    out_path = Path(args.out)
    done = pd.read_csv(out_path) if out_path.exists() else pd.DataFrame(columns=["text_original"])
    todo = df[~df["text"].isin(set(done["text_original"]))]
    print(f"{len(df)} rows selected, {len(df) - len(todo)} already done, {len(todo)} to go")

    rng = random.Random(args.seed)
    voices = {i: rng.choice(VOICES) for i in todo.index}
    rows, lock, failed = [], threading.Lock(), 0

    def work(i):
        r = todo.loc[i]
        return i, roundtrip(client, str(r["text"]), voices[i], args.tts_model, args.stt_model)

    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(work, i) for i in todo.index]
        for f in tqdm(as_completed(futures), total=len(futures)):
            try:
                i, transcript = f.result()
            except Exception as e:  # noqa: BLE001 - keep going, report at the end
                failed += 1
                tqdm.write(f"failed: {type(e).__name__}: {str(e)[:200]}")
                continue
            r = todo.loc[i].to_dict()
            r.update(text_original=r["text"], text=transcript, roundtrip_voice=voices[i],
                     roundtrip=f"{args.tts_model}->{args.stt_model}")
            with lock:
                rows.append(r)

    out = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"Wrote {len(out)} rows to {out_path} ({failed} failed)")


if __name__ == "__main__":
    main()
