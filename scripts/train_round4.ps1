# Round 4: merge round-3 data + round-4 mirrors (each file holds the mined human sections and their
# AI mirrors), augment, and train. Same recipe as round 3; held out of training as before:
# gemini-4-argon and claude-opus-5-5 (unseen-model tests). Run after mirror_round4.ps1:
#   powershell -File scripts\train_round4.ps1
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$py = ".\.venv\Scripts\python.exe"

$m = Get-ChildItem data\mirrors\round4_*.csv | ForEach-Object { $_.FullName }
& $py scripts\merge_data.py --inputs data\processed\dataset_round3_raw.csv @m --out data\processed\dataset_round4_raw.csv
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& $py scripts\augment_data.py --data data\processed\dataset_round4_raw.csv --out data\processed\dataset_round4.csv --ai-filler-frac 0.10
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& $py -c @"
import pandas as pd
d = pd.read_csv(r'data\processed\dataset_round4.csv')
print(pd.crosstab(d.split, d.label))
t = d[(d.split == 'train') & ~d.generator.isin(['gemini-4-argon', 'claude-opus-5-5'])]
print('train rows used:', len(t), '| by generator:', t.generator.value_counts().to_dict())
"@
# 2 epochs (rounds 0-3 never did better than epoch 2; ~13 h on the GTX 1660 Super instead of ~20 h).
& $py scripts\train.py --set data.path=data/processed/dataset_round4.csv --set train.output_dir=runs/round4 `
    --set "data.holdout_values=[gemini-4-argon,claude-opus-5-5]" --set train.batch_size=4 --set train.grad_accum=4 `
    --set train.epochs=2
exit $LASTEXITCODE
