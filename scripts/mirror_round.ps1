# API mirrors for one hard-mining round: one process per generator, all in parallel.
# Reads data\hard_negatives\round<N>_for_<model>.csv (written by the selection step) and
# writes data\mirrors\round<N>_<model>.csv. Runs checkpoint and resume: re-running skips
# mirrors already written. Generators with no input file are skipped.
#   powershell -File scripts\mirror_round.ps1 -Round 2
#   powershell -File scripts\mirror_round.ps1 -Round 2 -Only gpt-6-luna
#   powershell -File scripts\mirror_round.ps1 -Round 3 -Strategies "title continue casual"
param([Parameter(Mandatory = $true)][int]$Round, [string]$Only = "", [string]$Strategies = "title continue")
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$specs = @("anthropic:claude-haiku-5-5", "anthropic:claude-sonnet-5-5", "openai:gpt-6-luna",
           "openai:gpt-6.1-sol", "gemini:gemini-3.8-flash",
           "anthropic:claude-opus-5-5")   # held out: unseen-model test set (mirrors of test humans)
$ran = @()
$jobs = foreach ($spec in $specs) {
    $name = $spec.Split(":")[1]
    $in = "data\hard_negatives\round${Round}_for_$name.csv"
    if (($Only -and $name -ne $Only) -or -not (Test-Path $in)) { continue }
    $ran += $name
    $out = "data\mirrors\round${Round}_$name"
    Start-Process -NoNewWindow -PassThru -FilePath ".\.venv\Scripts\python.exe" -ArgumentList @(
        "scripts\generate_mirrors.py", "--input", $in, "--generator", $spec, "--workers", "8",
        "--strategies", $Strategies,
        "--out", "$out.csv") -RedirectStandardOutput "$out.log" -RedirectStandardError "$out.err"
}
$jobs | Wait-Process
foreach ($name in $ran) {
    Write-Output "=== $name ==="
    Get-Content "data\mirrors\round${Round}_$name.log" -Tail 6
}
