# Round-4 AI mirrors through the batch APIs (about half price): one process per model, all in parallel.
# Inputs: data\hard_negatives\round4_for_<model>.csv (select_round4.py --plan ...).
# Outputs: data\mirrors\round4_<model>.csv (+ .log/.err, and <out>.batch\ with paid replies).
# Safe to re-run: paid replies and open batches are reused, finished mirrors are skipped.
# A model whose account is out of credit is skipped or stopped; top up and re-run the same command.
#   powershell -File scripts\mirror_round4.ps1
#   powershell -File scripts\mirror_round4.ps1 -Only gemini-4-neon
param([string]$Only = "")
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$specs = @("openai:gpt-6.2-astra", "openai:gpt-6.1-sol", "gemini:gemini-4-neon", "gemini:gemini-3.8-flash",
           "anthropic:claude-fable-5-2", "anthropic:claude-sonnet-5-5")
$ran = @()
$jobs = foreach ($spec in $specs) {
    $name = $spec.Split(":")[1]
    $in = "data\hard_negatives\round4_for_$name.csv"
    if (($Only -and ($Only -split ",") -notcontains $name) -or -not (Test-Path $in)) { continue }
    $ran += $name
    $out = "data\mirrors\round4_$name"
    Start-Process -NoNewWindow -PassThru -FilePath ".\.venv\Scripts\python.exe" -ArgumentList @(
        "scripts\generate_mirrors.py", "--input", $in, "--generator", $spec, "--batch",
        "--strategies", "title", "continue", "casual", "--poll-seconds", "120",
        "--out", "$out.csv") -RedirectStandardOutput "$out.log" -RedirectStandardError "$out.err"
}
$jobs | Wait-Process
foreach ($name in $ran) {
    Write-Output "=== $name ==="
    Get-Content "data\mirrors\round4_$name.log" -Tail 8
}
