# Grow the human TEST set from ~12,300 to ~30,000 videos (third batch, on top of
# fetch_test_humans.ps1 and fetch_test_humans_more.ps1). Same three pools, brand-new channels only,
# at most 2 videos per channel, per-file caps to spread the sample. Everything ever fetched
# (training, mining and earlier test pools) is excluded. Pools already on disk are skipped.
# Run from the repo root:  powershell -File scripts\fetch_test_humans_30k.ps1
# Then rebuild the eval files with scripts\build_test_humans.ps1.
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$py = ".\.venv\Scripts\python.exe"
$seen = @("data\processed\dataset_round2_raw.csv", "data\raw\transcripts.csv", "data\raw\youtube_commons_human.csv",
          "data\raw\scripted_pool.csv", "data\raw\general_pool.csv", "data\raw\narrated_pool.csv",
          "data\raw\round1_mining_pool.csv", "data\raw\round2_mining_pool.csv",
          "data\raw\mine_lecture.csv", "data\raw\mine_readaloud.csv", "data\raw\mine_casual.csv", "data\raw\mine_random.csv",
          "data\raw\test_general.csv", "data\raw\test_scripted.csv", "data\raw\test_narrated.csv",
          "data\raw\test_general_2.csv", "data\raw\test_scripted_2.csv", "data\raw\test_narrated_2.csv")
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
# ~19,500 raw videos; Music and overlap drops leave roughly 18,000 new test videos
Fetch "test_general_3"  51 13000 @("--max-per-file", "100")
Fetch "test_scripted_3" 52 3250 @("--max-filler-rate", "0", "--title-regex", $scripted, "--max-per-file", "40")
Fetch "test_narrated_3" 53 3250 @("--max-filler-rate", "1", "--title-regex", $narrated, "--max-per-file", "40")
