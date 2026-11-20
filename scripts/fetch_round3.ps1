# Round-3 hard-negative MINING pool (~30k chunks after chunking with up to 6 chunks/video).
# Four pools aimed at what rounds 1-2 still get wrong. Brand-new channels only; any channel
# that also lands in the test_* files is removed afterwards (see select step), so test stays clean.
#   mine_lecture:  lectures, talks, lessons
#   mine_readaloud: read-aloud / narrated prose (max 1 um/uh per 1000 words)
#   mine_casual:   vlogs, gaming, unboxings - casual speech, fillers allowed
#   mine_random:   random videos
# Run from the repo root:  powershell -File scripts\fetch_round3.ps1
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$py = ".\.venv\Scripts\python.exe"
$seen = @("data\processed\dataset_round2_raw.csv", "data\raw\transcripts.csv", "data\raw\youtube_commons_human.csv",
          "data\raw\scripted_pool.csv", "data\raw\general_pool.csv", "data\raw\narrated_pool.csv",
          "data\raw\round1_mining_pool.csv", "data\raw\round2_mining_pool.csv",
          "data\raw\test_general.csv", "data\raw\test_scripted.csv", "data\raw\test_narrated.csv",
          "data\raw\test_general_2.csv")
$lecture = "lecture|lesson|class \d|seminar|keynote|webinar|conference|symposium|professor|course|talk\b|panel|colloquium|workshop"
$readaloud = "audio ?book|chapter|read by|reading of|read aloud|readings?\b|bedtime|short stor|story ?time|stories|fairy ?tale|fable|poem|poetry|narrat|novel|scripture|psalm|bible"
$casual = "vlog|unboxing|haul|day in (?:the|my) life|grwm|get ready with me|gameplay|let'?s play|playthrough|walkthrough|stream|q ?& ?a|storytime|chit ?chat|update|routine|reaction|reacting|ranking|tier list|first impressions?"

function Fetch($name, $seed, $target, $extra) {
    if (Test-Path "data\raw\$name.csv") { Write-Host "data\raw\$name.csv exists - skipping"; $script:done += "data\raw\$name.csv"; return }
    $ex = $seen + $script:done
    & $py scripts\fetch_youtube_commons.py --exclude @ex --new-channels-only --per-channel 3 `
        --min-words 300 --max-per-file 120 --seed $seed --target $target --max-files 439 `
        --out "data\raw\$name.csv" @extra
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    $script:done += "data\raw\$name.csv"
}
$script:done = @()
Fetch "mine_lecture"   41 1000 @("--title-regex", $lecture)
Fetch "mine_readaloud" 42 1200 @("--title-regex", $readaloud, "--max-filler-rate", "1")
Fetch "mine_casual"    43 1500 @("--title-regex", $casual)
Fetch "mine_random"    44 3000 @()
