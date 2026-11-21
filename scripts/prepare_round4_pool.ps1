# Round 4: mine4_* videos -> categories -> chunks (max 3/video) -> data\raw\round4_mining_pool.csv,
# then score every chunk with the round-3 model -> data\hard_negatives\round4_scored.csv.
# Test-set videos/channels are removed in select_round4.py.
# Run from the repo root after fetch_round4.ps1:
#   powershell -File scripts\prepare_round4_pool.ps1
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$py = ".\.venv\Scripts\python.exe"
$names = "mine4_broad"

foreach ($n in $names) {
    if (-not (Test-Path "data\raw\$n.csv")) { Write-Host "missing data\raw\$n.csv - skipping"; continue }
    if (-not (Test-Path "data\raw\${n}_cat.csv")) {
        & $py scripts\add_youtube_categories.py --data "data\raw\$n.csv" --out "data\raw\${n}_cat.csv"
        if ($LASTEXITCODE) { exit $LASTEXITCODE }
    }
    & $py scripts\chunk_transcripts.py --input "data\raw\${n}_cat.csv" --out "data\processed\${n}_chunks.csv" --max-chunks 3
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}

& $py -c @"
import os
import pandas as pd
from detector.inference import Detector
parts = []
for n in '$($names -join ",")'.split(','):
    p = rf'data\processed\{n}_chunks.csv'
    if os.path.exists(p):
        d = pd.read_csv(p); d['pool'] = n.replace('mine4_', ''); parts.append(d)
p = pd.concat(parts, ignore_index=True)
# Test-set videos and channels are dropped later, in select_round4.py (the human test set is
# downloaded at the same time, so it isn't final when this runs).
music = p['domain'].eq('Music')
p = p[~music].drop_duplicates('text').reset_index(drop=True)
p['split'] = 'train'
p.to_csv(r'data\raw\round4_mining_pool.csv', index=False)
print(f'dropped {int(music.sum())} Music chunks')
print(f'pool {len(p)} chunks, {p.video_id.nunique()} videos, {p.group.nunique()} channels')
print(p.groupby('pool').size().to_string())
det = Detector(r'runs\round3\model', batch_size=8)   # 6 GB GPU shared with the local API server
p['score'] = det.score_many(p['text'].astype(str).tolist(), progress=True)
p.to_csv(r'data\hard_negatives\round4_scored.csv', index=False)
"@
exit $LASTEXITCODE
