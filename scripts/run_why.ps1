# EdAcc experiments on why Group DRO fails (2026-12-01). One run at a time: train,
# then test eval. A run already evaluated (outputs/<run>_test.json) is skipped.
#   1. balanced ERM (DRO's group-balanced batches without DRO's weights), seeds 0-2
#   2. speaker count at matched audio, ERM vs DRO-true, seeds 0-1:
#        spk3  = 3 train speakers per group, all their utterances (~4.7k utts)
#        cap60 = all 86 train speakers, at most 60 utterances each (~4.8k utts)
#   3. DRO-true seed 0 trained for 2000 steps with a checkpoint at every eval,
#      each evaluated on test (does any stopping point beat ERM?)
param([string]$Python = "C:\Users\aaqui\miniconda3\envs\env445\python.exe")

New-Item -ItemType Directory -Force logs | Out-Null
function New-Run($name, [string[]]$a) { @{name = $name; args = $a} }

$runs = @()
foreach ($s in 0, 1, 2) { $runs += (New-Run "erm_bal_seed$s" @("--method", "erm", "--balanced", "--seed", "$s")) }
foreach ($s in 0, 1) {
    $runs += (New-Run "erm_spk3_seed$s"       @("--method", "erm", "--train-speakers-per-group", "3", "--seed", "$s"))
    $runs += (New-Run "dro_true_spk3_seed$s"  @("--method", "dro", "--groups", "true", "--train-speakers-per-group", "3", "--seed", "$s"))
    $runs += (New-Run "erm_cap60_seed$s"      @("--method", "erm", "--train-utts-per-speaker", "60", "--seed", "$s"))
    $runs += (New-Run "dro_true_cap60_seed$s" @("--method", "dro", "--groups", "true", "--train-utts-per-speaker", "60", "--seed", "$s"))
}
$runs += (New-Run "dro_true_steps_seed0" @("--method", "dro", "--groups", "true", "--save-every-eval",
                                          "--max-steps", "2000", "--patience", "99", "--seed", "0"))

foreach ($r in $runs) {
    $n = $r.name
    if (Test-Path "outputs/${n}_test.json") { Write-Host "skip $n (already evaluated)"; continue }
    Write-Host "$(Get-Date -Format HH:mm) train $n"
    & $Python src/train.py @($r.args) --name $n *> "logs/$n.log"
    if ($LASTEXITCODE -ne 0) { Write-Host "  FAILED (see logs/$n.log)"; continue }
    Write-Host "$(Get-Date -Format HH:mm) eval  $n"
    & $Python src/evaluate.py --checkpoint "checkpoints/$n" --split test *> "logs/${n}_eval.log"
    if ($LASTEXITCODE -ne 0) { Write-Host "  eval FAILED (see logs/${n}_eval.log)" }
}

# test WER at every saved step of the fixed-step run
foreach ($d in (Get-ChildItem "checkpoints/dro_true_steps_seed0" -Directory -Filter "step*" -ErrorAction SilentlyContinue | Sort-Object { [int]($_.Name -replace 'step', '') })) {
    $n = "dro_true_steps_seed0_$($d.Name)"
    if (Test-Path "outputs/${n}_test.json") { continue }
    Write-Host "$(Get-Date -Format HH:mm) eval  $n"
    & $Python src/evaluate.py --checkpoint $d.FullName --split test --name $n *> "logs/${n}_eval.log"
    if ($LASTEXITCODE -ne 0) { Write-Host "  eval FAILED (see logs/${n}_eval.log)" }
}
Write-Host "$(Get-Date -Format HH:mm) done"
