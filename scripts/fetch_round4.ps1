# Round-4 hard-negative MINING pool: a broad random sample (~40k videos), no title filters.
# The round-3 model does the choosing: prepare_round4_pool.ps1 scores every section and
# select_round4.py keeps the highest-scoring ones. (Title-filtered pools were tried first,
# but read-aloud channels were used up by earlier pools: ~1 kept video per 3,000 scanned.)
#
# Exclusions: every video used before (training, mining, test, unseen2 seeds) and the
# val/test channels of earlier datasets. Channels already in TRAINING may appear again
# with new videos. Test channels are dropped later by prepare_round4_pool.ps1, which
# removes every channel in data\eval\test_humans_30k.csv.
# Run from the repo root:
#   powershell -File scripts\fetch_round4.ps1
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$py = ".\.venv\Scripts\python.exe"
$seen = @("data\processed\dataset_round2_raw.csv", "data\processed\dataset_round3_raw.csv",
          "data\raw\transcripts.csv", "data\raw\youtube_commons_human.csv",
          "data\raw\scripted_pool.csv", "data\raw\general_pool.csv", "data\raw\narrated_pool.csv",
          "data\raw\round1_mining_pool.csv", "data\raw\round2_mining_pool.csv", "data\raw\round3_mining_pool.csv",
          "data\raw\mine_lecture.csv", "data\raw\mine_readaloud.csv", "data\raw\mine_casual.csv", "data\raw\mine_random.csv")
$seen += Get-ChildItem data\raw\test_*.csv | Where-Object { $_.Name -notlike "*_cat.csv" } | ForEach-Object { $_.FullName }
$seen = $seen | Where-Object { Test-Path $_ }

if (Test-Path "data\raw\mine4_broad.csv") { Write-Host "data\raw\mine4_broad.csv exists - nothing to do"; exit 0 }
& $py scripts\fetch_youtube_commons.py --exclude @seen --per-channel 3 `
    --min-words 300 --max-per-file 300 --seed 66 --target 40000 --max-files 439 `
    --out "data\raw\mine4_broad.csv"
exit $LASTEXITCODE
