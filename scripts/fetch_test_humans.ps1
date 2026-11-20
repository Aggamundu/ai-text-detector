# Large human-only TEST set (target 5000+ chunks) from brand-new YouTube-Commons channels.
# Excludes every channel already seen anywhere (datasets, eval files, mining pools), so these
# channels never touch training or mining. Three pools, reported separately:
#   test_general:  random videos (what the extension mostly sees)
#   test_scripted: zero um/uh + prepared-speech title (hardest for the detector)
#   test_narrated: read-aloud / narrated titles, at most 1 um/uh per 1000 words
# Run from the repo root:  powershell -File scripts\fetch_test_humans.ps1
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$py = ".\.venv\Scripts\python.exe"
$seen = @("data\processed\dataset_round2_raw.csv", "data\raw\transcripts.csv", "data\raw\youtube_commons_human.csv",
          "data\raw\scripted_pool.csv", "data\raw\general_pool.csv", "data\raw\narrated_pool.csv",
          "data\raw\round1_mining_pool.csv", "data\raw\round2_mining_pool.csv")
$scripted = "audio ?book|chapter|reading|read by|read aloud|narrat|bedtime|short stor|story|poem|poetry|documentary|history of|the life of|biography|news|bulletin|briefing|report|lecture|sermon|homily|speech|address|meditation|guided|explained|essay|summary|lesson"
$narrated = "audio ?book|chapter|read by|reading of|read aloud|readings?\b|bedtime|short stor|story ?time|stories|fairy ?tale|fable|poem|poetry|narrat|documentary|history of|the life of|biography|explained|lecture|essay|sermon|devotional|meditation|guided"

& $py scripts\fetch_youtube_commons.py --exclude @seen --new-channels-only --per-channel 2 --min-words 300 `
    --seed 21 --target 1400 --max-files 200 --out data\raw\test_general.csv
if ($LASTEXITCODE) { exit $LASTEXITCODE }

& $py scripts\fetch_youtube_commons.py --exclude @seen data\raw\test_general.csv --new-channels-only `
    --max-filler-rate 0 --title-regex $scripted --per-channel 2 --min-words 300 `
    --seed 22 --target 600 --max-files 300 --out data\raw\test_scripted.csv
if ($LASTEXITCODE) { exit $LASTEXITCODE }

& $py scripts\fetch_youtube_commons.py --exclude @seen data\raw\test_general.csv data\raw\test_scripted.csv `
    --new-channels-only --max-filler-rate 1 --title-regex $narrated --per-channel 2 --min-words 300 `
    --seed 23 --target 600 --max-files 300 --out data\raw\test_narrated.csv
exit $LASTEXITCODE
