# ai-text-detector

A framework for training a classifier that labels text as **human-written or AI-generated**,
by fine-tuning a pretrained transformer encoder (ModernBERT or DeBERTa-v3).

The training loop follows the recipe from Pangram's technical report
([arXiv 2402.14873](https://arxiv.org/abs/2402.14873)):

1. Train on paired human / AI text from many generators.
2. **Mine hard negatives**: find human texts the model wrongly flags as AI.
3. Generate **AI mirrors** of those texts (same topic, genre and length).
4. Add both to the data and retrain. Repeat.

The decision threshold is set for a **low false-positive rate** (default 1%), because
falsely accusing a human is the costly error.

## Setup

Requires Python 3.10+. A CUDA GPU is strongly recommended for full-size models.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -e ".[dev]"
```

For GPU training, install the CUDA build of PyTorch first (see pytorch.org), then run the command above.
Use Python 3.12 or 3.13; very new versions (3.15) lack PyTorch wheels.

**GPU notes**
- Check `python -c "import torch; print(torch.cuda.is_available())"`. If it prints `False` with a
  "driver too old" warning, update the NVIDIA driver (nvidia.com/drivers or GeForce Experience).
- On a 6 GB card (e.g. GTX 1660), ModernBERT-base at 512 tokens needs a smaller batch:
  `--set train.batch_size=4 --set train.grad_accum=4` (same effective batch of 16).

## Quick check (no real data needed)

```bash
pytest
python scripts/make_toy_data.py
python scripts/train.py --config configs/smoke.yaml
python scripts/predict.py --model runs/smoke/model --text "When we delve into the world of tea, we uncover a remarkable landscape."
```

## Workflow

**1. Prepare data**: one row per video with columns `text` (the full transcript), `label`
(0 human / 1 AI), `video_id` or `group`, and ideally `generator` and `domain`. See [data/README.md](data/README.md).

**1a. Chunk the transcripts** into ~350-word pieces (one row each). Chunks of one video share its
`group`, so they always land in the same split. At most 6 evenly spaced chunks are kept per video, so
long podcasts don't dominate.

```bash
python scripts/chunk_transcripts.py --input data/raw/transcripts.csv --out data/processed/dataset.csv
```

**1b. Freeze the splits, once.** This adds a `split` column (train/val/test). From now on
`dataset.csv` is your master dataset: val and test never change, and new data is merged into it as
training data. Never re-run this on it, or rounds stop being comparable.

```bash
python scripts/make_splits.py --data data/processed/dataset.csv
```

**2. Train**

```bash
python scripts/train.py
python scripts/train.py --set model.name=microsoft/deberta-v3-base --set train.output_dir=runs/deberta
python scripts/train.py --set "data.holdout_values=[some-generator]"   # test on an unseen generator
```

Outputs go to `runs/<name>/`: `model/` (with the chosen threshold in `detector.json`),
`metrics.json`, `test_scores.csv`, the exact `splits/`, and the resolved `config.yaml`.

**3. Evaluate** on new data (a new generator, domain or adversarial set):

```bash
python scripts/evaluate.py --model runs/default/model --data data/eval/new.csv --by generator --by domain
```

**4. Mine hard negatives** from a separate pool of known-human text. `--exclude` takes the whole
master dataset, so nothing in train, val or test can be mined. Output rows are marked `split=train`.

```bash
python scripts/mine_hard_negatives.py --model runs/default/model --pool data/raw/human_pool.csv --exclude data/processed/dataset.csv --out data/hard_negatives/round1.csv
```

**5. Generate mirrors** with local instruct models or API models (`anthropic:`, `openai:`, `gemini:`
prefixes; keys in a git-ignored `.env`, see `.env.example`). Prompts ask for a YouTube script of the
same kind of video (the YouTube category in `domain`, plus any format the title states in `format`),
using either a title double-prompt or a continuation of the transcript's opening words. Outputs are cleaned of AI tells (preambles, titles, stage directions, speaker
labels) and discarded if tells remain. See `src/detector/mirrors.py`.

For chunked data, each mirror asks for the matching section of a video (opening, middle or final,
from `chunk_index`/`n_chunks`). Human middle chunks have no intro or sign-off, so AI mirrors of them
mustn't either, or the model would learn "has an intro = AI".

```bash
python scripts/generate_mirrors.py --input data/hard_negatives/round1.csv --generator Qwen/Qwen2.5-1.5B-Instruct --out data/mirrors/round1.csv
```

**6. Merge and retrain.** Put the master dataset first. Mirrors inherit their human source's
split, so mined data and its mirrors both go to training.

```bash
python scripts/merge_data.py --inputs data/processed/dataset.csv data/mirrors/round1.csv --out data/processed/dataset_round1.csv
python scripts/train.py --set data.path=data/processed/dataset_round1.csv --set train.output_dir=runs/round1
```

Round 2 merges into `dataset_round1.csv`, and so on. Val and test stay identical across all rounds,
so their scores are directly comparable.

**7. Predict**

```bash
python scripts/predict.py --model runs/round1/model --file essay.txt
python scripts/predict.py --model runs/round1/model --csv docs.csv --out scored.csv
```

## Transcript normalization

The model is trained on YouTube transcripts. Manual captions are punctuated and auto-captions are
not, so every text (human or AI, in training and prediction) goes through `normalize_transcript()` in
`src/detector/text.py`: lowercase, strip `[Music]`-style tags, timestamps, `>>` markers and punctuation.
This is controlled by `data.normalize: transcript`, saved in `detector.json`, and applied automatically by
`Detector`.

The API server (below) normalizes server-side, so the Chrome extension sends the raw caption text.
Only a client that scores text itself (for example an in-browser model) must port `normalize_transcript()`
exactly, using `tests/test_text.py` as the reference cases.

## Serving the Chrome extension

```bash
pip install -e ".[serve]"
python scripts/serve.py --model runs/round3/model          # http://127.0.0.1:8000/docs
```

`POST /score` with `{"text": "<transcript>", "video_id": "optional"}` returns:

```json
{"video_id": "abc", "verdict": "human", "score": 0.0003, "threshold": 0.0104, "n_words": 7927,
 "model": "round3", "chunks": [{"index": 0, "start": 0, "end": 350, "words": 350, "score": 0.0001, "in_verdict": true}, ...]}
```

`start`/`end` are word positions in `text.split()`, so the client can map each chunk back to the transcript.
The extension (`youtube_transcript_ai_detector`) calls this through its Cloudflare Worker, which sets
`DETECTOR_URL` to this server and sends `X-API-Key`.

- The transcript is cut into ~350-word chunks like the training data, and every chunk is scored, so the
  extension can highlight sections.
- `verdict` is `"ai"` when `score` (the mean of **all** chunk scores) reaches `threshold`. `"too_short"`
  under 150 words. The threshold was checked under this rule with every section of the 12,292 human
  videos scored.
- The threshold comes from `detector.json`; set it on the 30k calibration humans with
  `scripts/calibrate_threshold.py --level video --write`.
- CORS allows `chrome-extension://` origins only (add more with `DETECTOR_ALLOWED_ORIGINS`). Set
  `DETECTOR_API_KEY` in `.env` to require an `X-API-Key` header before exposing the server publicly, and
  put it behind HTTPS.
- Identical transcripts are cached in memory. `GET /health` reports the model and threshold.

## Reading the results

- **AUROC** shows how well the model ranks texts, regardless of threshold.
- **TPR (AI caught)** and **FPR (humans flagged)** are measured at the threshold chosen on validation.
  Test FPR should land near `eval.target_fpr`.
- **UNSEEN** is performance on generators held out of training. This is the closest estimate of how
  the model will do on the next new model. In-domain AUROC near 0.99 is common and does not prove much.

## Project layout

```
configs/            default.yaml (real runs), smoke.yaml (pipeline check)
src/detector/
  config.py         typed config + command-line overrides
  data.py           loading, cleaning, group-aware splitting, holdout generators
  model.py          model loading, class-weighted Trainer
  metrics.py        AUROC, TPR at a fixed FPR, per-generator/domain breakdowns
  inference.py      Detector class: scores long texts in overlapping windows
  server.py         FastAPI app for the Chrome extension (run with scripts/serve.py)
scripts/            train, evaluate, predict, mine_hard_negatives, generate_mirrors, merge_data, make_toy_data
tests/              unit tests for data splitting, metrics and config (no model downloads)
data/               datasets (git-ignored; see data/README.md)
runs/               training outputs (git-ignored)
```

## Limitations

- Texts under about 50 words can't be judged reliably.
- Paraphrasing tools and human editing reduce accuracy. Add such text to training and evaluation.
- Accuracy drops on generators and domains the model hasn't seen. Retrain as new models appear.
- Output is a probability to support human judgement, not proof of authorship.
