# Round-1 human data from YouTube-Commons (brand-new channels only).
#   scripted_pool: zero um/uh AND a title that signals prepared speech
#   general_pool:  random videos (grows val/test, and is a hard-negative mining pool)
# Run from the repo root:  powershell -File scripts\fetch_round1.ps1
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$py = ".\.venv\Scripts\python.exe"
$scripted = "audio ?book|chapter|reading|read by|read aloud|narrat|bedtime|short stor|story|poem|poetry|documentary|history of|the life of|biography|news|bulletin|briefing|report|lecture|sermon|homily|speech|address|meditation|guided|explained|essay|summary|lesson"

& $py scripts\fetch_youtube_commons.py --exclude data\processed\dataset.csv --new-channels-only `
    --max-filler-rate 0 --title-regex $scripted --per-channel 3 --min-words 300 `
    --target 1200 --max-files 250 --out data\raw\scripted_pool.csv
if ($LASTEXITCODE) { exit $LASTEXITCODE }

& $py scripts\fetch_youtube_commons.py --exclude data\processed\dataset.csv data\raw\scripted_pool.csv `
    --new-channels-only --per-channel 3 --min-words 300 --seed 7 `
    --target 1500 --max-files 120 --out data\raw\general_pool.csv
exit $LASTEXITCODE
