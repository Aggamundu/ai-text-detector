# Round 3: mine_* videos -> categories -> chunks (max 6/video) -> data\raw\round3_mining_pool.csv,
# then score every chunk with the round-2 model -> data\hard_negatives\round3_scored.csv.
# Run from the repo root after fetch_round3.ps1:  powershell -File scripts\prepare_round3_pool.ps1
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$py = ".\.venv\Scripts\python.exe"
$names = "mine_lecture", "mine_readaloud", "mine_casual", "mine_random"

foreach ($n in $names) {
    if (-not (Test-Path "data\raw\${n}_cat.csv")) {
        & $py scripts\add_youtube_categories.py --data "data\raw\$n.csv" --out "data\raw\${n}_cat.csv"
        if ($LASTEXITCODE) { exit $LASTEXITCODE }
    }
    & $py scripts\chunk_transcripts.py --input "data\raw\${n}_cat.csv" --out "data\processed\${n}_chunks.csv" --max-chunks 6
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}

& $py -c @"
import pandas as pd
from detector.inference import Detector
parts = []
for n in '$($names -join ",")'.split(','):
    d = pd.read_csv(rf'data\processed\{n}_chunks.csv'); d['pool'] = n.replace('mine_', ''); parts.append(d)
p = pd.concat(parts, ignore_index=True)
music = p['domain'].eq('Music')
p = p[~music].drop_duplicates('text').reset_index(drop=True)
p['split'] = 'train'
p.to_csv(r'data\raw\round3_mining_pool.csv', index=False)
print(f'dropped {int(music.sum())} Music chunks; pool {len(p)} chunks, {p.video_id.nunique()} videos, {p.group.nunique()} channels')
print(p.groupby('pool').size().to_string())
det = Detector(r'runs\round2\model')
p['score'] = det.score_many(p['text'].astype(str).tolist(), progress=True)
p.to_csv(r'data\hard_negatives\round3_scored.csv', index=False)
thr = det.threshold
print(f'round-2 threshold {thr:.4f}; flagged {int((p.score >= thr).sum())} ({(p.score >= thr).mean():.2%})')
print(p.assign(flag=p.score >= thr).groupby('pool').flag.agg(['sum', 'mean']).to_string())
"@
exit $LASTEXITCODE
