# Round-2 human data: read-aloud and narrated content (audiobooks, stories, poems,
# documentaries, explainers, lectures) - what round 1 still flags. Brand-new channels only.
# Run from the repo root:  powershell -File scripts\fetch_round2.ps1
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$py = ".\.venv\Scripts\python.exe"
$narrated = "audio ?book|chapter|read by|reading of|read aloud|readings?\b|bedtime|short stor|story ?time|stories|fairy ?tale|fable|poem|poetry|narrat|documentary|history of|the life of|biography|explained|lecture|essay|sermon|devotional|meditation|guided"

& $py scripts\fetch_youtube_commons.py --exclude data\processed\dataset_round1.csv --new-channels-only `
    --max-filler-rate 1 --title-regex $narrated --per-channel 3 --min-words 300 --seed 11 `
    --target 1300 --max-files 250 --out data\raw\narrated_pool.csv
exit $LASTEXITCODE
