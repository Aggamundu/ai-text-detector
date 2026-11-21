# Generate the second unseen-generator AI TEST set from modern models that are NOT in training
# (training: gpt-6-luna, gpt-6.1-sol, gemini-3.8-flash, claude-haiku-5-5, claude-sonnet-5-5).
# Never merge these files into training. Sources come from scripts\make_unseen_sources.py.
# Re-running resumes each model's file.
#   powershell -File scripts\generate_unseen_test.ps1            # full run
#   powershell -File scripts\generate_unseen_test.ps1 -Limit 6   # pilot: first 6 per model
#   powershell -File scripts\generate_unseen_test.ps1 -Only gemini-4-neon
param([int]$Limit = 0, [string]$Only = "")
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$py = ".\.venv\Scripts\python.exe"
$models = [ordered]@{
    "gpt-6.2-astra" = "openai"; "gpt-6.2-sol" = "openai"; "gpt-6.1-terra" = "openai";
    "gemini-4-carbon" = "gemini"; "gemini-4-neon" = "gemini"; "gemini-4-hydrogen" = "gemini";
    "claude-fable-5-2" = "anthropic"; "claude-opus-5" = "anthropic"; "claude-sonnet-5" = "anthropic"
}
foreach ($m in $models.Keys) {
    if ($Only -and ($Only -split ",") -notcontains $m) { continue }
    $limitArg = if ($Limit) { @("--limit", "$Limit") } else { @() }
    & $py scripts\generate_mirrors.py --input "data\mirrors\unseen2_src_$m.csv" `
        --generator "$($models[$m]):$m" --strategies title continue casual --workers 6 `
        --out "data\mirrors\unseen2_$m.csv" @limitArg
}
