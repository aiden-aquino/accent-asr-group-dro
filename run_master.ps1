# Single sequential queue for the EdAcc "why does Group DRO fail" experiments
# (2026-12-01, after the crash). Exactly one job at a time, in priority order, so
# an interruption costs only the least important runs. Train, then test eval; a run
# already evaluated (outputs/<run>_test.json) is skipped, so rerunning resumes.
# Replaces run_dro_fix.ps1 / run_why.ps1 for this stage. Log: logs/master_queue.log
param([string]$Python = "C:\Users\aaqui\miniconda3\envs\env445\python.exe")

New-Item -ItemType Directory -Force logs | Out-Null
$ecl = "metadata/groups_cluster_nosex.json"
function New-Run($name, [string[]]$a) { @{name = $name; args = $a} }
$dro = @("--method", "dro", "--groups", "true")

$runs = @()
# 1. is the failure real? DRO-true seeds 1-2
foreach ($s in 1, 2) { $runs += (New-Run "dro_true_seed$s" ($dro + @("--seed", "$s"))) }
# 2. memorization at matched audio: 3 speakers/group vs all speakers capped at 60 utts
foreach ($s in 0, 1) {
    $runs += (New-Run "erm_spk3_seed$s"       @("--method", "erm", "--train-speakers-per-group", "3", "--seed", "$s"))
    $runs += (New-Run "dro_true_spk3_seed$s"  ($dro + @("--train-speakers-per-group", "3", "--seed", "$s")))
    $runs += (New-Run "erm_cap60_seed$s"      @("--method", "erm", "--train-utts-per-speaker", "60", "--seed", "$s"))
    $runs += (New-Run "dro_true_cap60_seed$s" ($dro + @("--train-utts-per-speaker", "60", "--seed", "$s")))
}
# 3. balanced ERM: DRO's group-balanced batches without DRO's weights
foreach ($s in 0, 1, 2) { $runs += (New-Run "erm_bal_seed$s" @("--method", "erm", "--balanced", "--seed", "$s")) }
# 4. checkpoint choice: every eval saved, each test-evaluated below
$runs += (New-Run "dro_true_steps_seed0" ($dro + @("--save-every-eval", "--max-steps", "2000", "--patience", "99", "--seed", "0")))
# 5. DRO step size (only 0.01 tried before)
$runs += (New-Run "dro_true_eta0.001_seed0" ($dro + @("--eta", "0.001", "--seed", "0")))
$runs += (New-Run "dro_true_eta0.1_seed0"   ($dro + @("--eta", "0.1", "--seed", "0")))
# 6. fixes: SpecAugment (ERM + DRO); group adjustment, now effective with balanced batches
$runs += (New-Run "erm_specaug_seed0"      @("--method", "erm", "--spec-augment", "--seed", "0"))
$runs += (New-Run "dro_true_specaug_seed0" ($dro + @("--spec-augment", "--seed", "0")))
$runs += (New-Run "dro_true_adj5_seed0"    ($dro + @("--dro-adj", "5", "--seed", "0")))
# 7. DRO clusters / random seeds 1-2
foreach ($s in 1, 2) {
    $runs += (New-Run "dro_clusternosex_seed$s" @("--method", "dro", "--groups", "cluster", "--groups-file", $ecl, "--seed", "$s"))
    $runs += (New-Run "dro_random_seed$s"       @("--method", "dro", "--groups", "random", "--seed", "$s"))
}

function Invoke-StepEvals {
    foreach ($d in (Get-ChildItem "checkpoints/dro_true_steps_seed0" -Directory -Filter "step*" -ErrorAction SilentlyContinue |
                    Sort-Object { [int]($_.Name -replace 'step', '') })) {
        $n = "dro_true_steps_seed0_$($d.Name)"
        if (Test-Path "outputs/${n}_test.json") { continue }
        Write-Host "$(Get-Date -Format HH:mm) eval  $n"
        & $Python src/evaluate.py --checkpoint $d.FullName --split test --name $n *> "logs/${n}_eval.log"
        if ($LASTEXITCODE -ne 0) { Write-Host "  eval FAILED (see logs/${n}_eval.log)" }
    }
}

foreach ($r in $runs) {
    $n = $r.name
    if (Test-Path "outputs/${n}_test.json") { Write-Host "skip $n (already evaluated)"; continue }
    Write-Host "$(Get-Date -Format HH:mm) train $n"
    & $Python src/train.py @($r.args) --name $n *> "logs/$n.log"
    if ($LASTEXITCODE -ne 0) { Write-Host "  FAILED (see logs/$n.log)"; continue }
    Write-Host "$(Get-Date -Format HH:mm) eval  $n"
    & $Python src/evaluate.py --checkpoint "checkpoints/$n" --split test *> "logs/${n}_eval.log"
    if ($LASTEXITCODE -ne 0) { Write-Host "  eval FAILED (see logs/${n}_eval.log)" }
    if ($n -eq "dro_true_steps_seed0") { Invoke-StepEvals }
}
Write-Host "$(Get-Date -Format HH:mm) done"
