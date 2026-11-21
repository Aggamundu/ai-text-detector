# Turn the fetched test_* pools into data\eval\test_humans_30k.csv:
# YouTube categories -> drop Music -> 350-word chunks (max 3 per video) -> one file with pool + fillers columns.
# Run from the repo root after fetch_test_humans.ps1 and fetch_test_humans_more.ps1.
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$py = ".\.venv\Scripts\python.exe"
$names = "test_general", "test_scripted", "test_narrated", "test_general_2", "test_scripted_2", "test_narrated_2",
         "test_general_3", "test_scripted_3", "test_narrated_3"      # _3 = fetch_test_humans_30k.ps1

foreach ($n in $names) {
    if (-not (Test-Path "data\raw\$n.csv")) { Write-Host "missing data\raw\$n.csv - skipping"; continue }
    if (Test-Path "data\processed\${n}_chunks.csv") { continue }      # already chunked
    & $py scripts\add_youtube_categories.py --data "data\raw\$n.csv" --out "data\raw\${n}_cat.csv"
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    & $py scripts\chunk_transcripts.py --input "data\raw\${n}_cat.csv" --out "data\processed\${n}_chunks.csv" --max-chunks 3
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}

& $py -c @"
import pandas as pd, os
parts = []
for n in '$($names -join ",")'.split(','):
    p = rf'data\processed\{n}_chunks.csv'
    if os.path.exists(p):
        d = pd.read_csv(p); d['pool'] = n.replace('test_', '').replace('_2', '').replace('_3', ''); parts.append(d)
t = pd.concat(parts, ignore_index=True)
music = t['domain'].eq('Music')
t = t[~music & t['label'].eq(0)].drop_duplicates('text')
# the round-3 mining fetch ran alongside this one. Only the SELECTED mined chunks (and their
# mirrors) reach training, so a channel among those must leave the test set. Unselected pool
# channels never touch training; future mining rounds must exclude these test files instead.
# Same for round 4: its hard negatives were picked before test_narrated_3 finished downloading.
trained = set()
for sel in (r'data\hard_negatives\round3_selected.csv', r'data\hard_negatives\round4_hard_humans.csv'):
    if os.path.exists(sel):
        trained |= set(pd.read_csv(sel, usecols=['group'])['group'].astype(str))
overlap = t['group'].astype(str).isin(trained)
t = t[~overlap]
print(f'dropped {int(overlap.sum())} chunks from channels used in round-3/4 training')
t['fillers'] = t['text'].astype(str).str.lower().str.contains(r'\b(?:u+m+|u+h+|e+rm+|uhm+)\b').map({True: 'has um/uh', False: 'no um/uh'})
# half the CHANNELS set the threshold (calib), the other half is the untouched final test
import hashlib
unit = t['group'].astype(str).map(lambda g: int(hashlib.sha1(f'calib30k:{g}'.encode()).hexdigest()[:12], 16) / 16 ** 12)
t['split'] = (unit < 0.5).map({True: 'calib', False: 'test'})
t.to_csv(r'data\eval\test_humans_30k.csv', index=False)
t[t.split == 'calib'].to_csv(r'data\eval\calib_humans.csv', index=False)
t[t.split == 'test'].to_csv(r'data\eval\final_test_humans.csv', index=False)
print(t.groupby(['split', 'pool']).size().unstack().to_string())
print(f'dropped {int(music.sum())} Music chunks')
print(f'{len(t)} human test chunks, {t.video_id.nunique()} videos, {t.group.nunique()} channels')
print(t.groupby('pool').agg(chunks=('text', 'size'), videos=('video_id', 'nunique')).to_string())
"@
exit $LASTEXITCODE
