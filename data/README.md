# Data

Everything in `data/` except this file is git-ignored.

## Format

One CSV per dataset, with these columns:

| column | required | meaning |
|---|---|---|
| `text` | yes | the document |
| `label` | yes | `0` = human, `1` = AI |
| `group` | strongly recommended | rows sharing a group always land in the same split. Give a human text and its AI mirror the same group (e.g. the prompt/topic id). |
| `generator` | recommended | which model wrote it (`human` for human rows). Lets you hold generators out and see per-generator results. |
| `domain` | recommended | the video's YouTube category (`Education`, `Gaming`, `People & Blogs`, ...; `unknown` if unavailable), from `add_youtube_categories.py`. Sets the base of the mirror prompt and is used for per-domain results. Valid values: `CATEGORY_STYLES` in `src/detector/mirrors.py`. |
| `format` | optional | a format the title states outright: `tutorial`, `review`, `lecture`, `listicle`, `narration`, `unscripted`, `news`, or blank. When set, the mirror prompt asks for that format instead of the category's typical ones. |
| `chunk_index`, `n_chunks` | written by `chunk_transcripts.py` | position of the chunk in its video; used to pick the mirror prompt's section (opening / middle / final) |
| `split` | written by `make_splits.py` | `train`, `val` or `test`. Frozen after round 0; blank means `train`. Every row in a group must have the same split. |

Other columns are kept and ignored.

## Pipeline order for YouTube transcripts

1. Collect full transcripts, one row per video (`data/raw/transcripts.csv`)
2. `chunk_transcripts.py` → `data/processed/dataset.csv` (one row per ~350-word chunk)
3. `make_splits.py` on that file (once; groups = videos, so a video's chunks stay together)
4. `generate_mirrors.py` on the human chunks (mirrors inherit split, chunk position and domain)
5. `merge_data.py` with the master dataset first, then train

## Suggested layout

```
data/
  raw/            downloaded datasets, untouched
  processed/      train.csv in the format above
  hard_negatives/ output of mine_hard_negatives.py
  mirrors/        output of generate_mirrors.py
  eval/           extra test sets (new generators, new domains)
  toy/            make_toy_data.py output (smoke test only)
```

## Where to get data

- **Public benchmarks:** RAID, M4, MAGE and HC3 (on the Hugging Face Hub / GitHub). Many are built on older
  generators, and label conventions differ (some use `1 = human`) - check each one and convert.
- **Your own human text:** writing from before late 2022 is very unlikely to be AI-generated
  (old forum posts, essays, Wikipedia revisions, reviews). Match the domains you care about.
- **Your own AI text:** use `scripts/generate_mirrors.py` on your human texts, with several generators.

## Pitfalls to check before training

- Human and AI rows should have similar **length**, **topic** and **formatting** distributions,
  otherwise the model learns those instead of authorship.
- Strip chat wrappers ("Sure! Here's...") from AI text and site boilerplate from human text.
- Keep at least ~1,000 human texts in validation if you want a meaningful 1% false-positive threshold.
