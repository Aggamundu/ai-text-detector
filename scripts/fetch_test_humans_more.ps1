# Grow the human TEST set to ~30,000 chunks (~12,500 videos) on top of fetch_test_humans.ps1.
# Same three pools, brand-new channels only, at most 2 videos per channel and a per-file cap
# so the sample is spread across many parquet files. Pools already on disk are skipped.
# Run from the repo root after fetch_test_humans.ps1:  powershell -File scripts\fetch_test_humans_more.ps1
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$py = ".\.venv\Scripts\python.exe"
$seen = @("data\processed\dataset_round2_raw.csv", "data\raw\transcripts.csv", "data\raw\youtube_commons_human.csv",
          "data\raw\scripted_pool.csv", "data\raw\general_pool.csv", "data\raw\narrated_pool.csv",
          "data\raw\round1_mining_pool.csv", "data\raw\round2_mining_pool.csv",
          "data\raw\test_general.csv", "data\raw\test_scripted.csv", "data\raw\test_narrated.csv")
$scripted = "audio ?book|chapter|reading|read by|read aloud|narrat|bedtime|short stor|story|poem|poetry|documentary|history of|the life of|biography|news|bulletin|briefing|report|lecture|sermon|homily|speech|address|meditation|guided|explained|essay|summary|lesson"
$narrated = "audio ?book|chapter|read by|reading of|read aloud|readings?\b|bedtime|short stor|story ?time|stories|fairy ?tale|fable|poem|poetry|narrat|documentary|history of|the life of|biography|explained|lecture|essay|sermon|devotional|meditation|guided"

function Fetch($name, $seed, $target, $extra) {
    if (Test-Path "data\raw\$name.csv") { Write-Host "data\raw\$name.csv exists - skipping"; $script:done += "data\raw\$name.csv"; return }
    $ex = $seen + $script:done
    & $py scripts\fetch_youtube_commons.py --exclude @ex --new-channels-only --per-channel 2 --min-words 300 `
        --seed $seed --target $target --max-files 439 --out "data\raw\$name.csv" @extra
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    $script:done += "data\raw\$name.csv"
}
$script:done = @()
Fetch "test_general_2"  31 6600 @("--max-per-file", "150")
Fetch "test_scripted_2" 32 1900 @("--max-filler-rate", "0", "--title-regex", $scripted)
Fetch "test_narrated_2" 33 1900 @("--max-filler-rate", "1", "--title-regex", $narrated)
