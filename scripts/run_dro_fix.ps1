# Rerun every Group DRO run with group-balanced sampling (fix of 2026-12-01),
# plus the extra Common Voice seeds, in priority order. One run at a time:
# train, then test eval. A run already evaluated (outputs/<run>_test.json) is skipped.
# Old natural-sampling DRO results are kept in outputs/dro_natural_sampling/.
param([string]$Python = "C:\Users\aaqui\miniconda3\envs\env445\python.exe")

New-Item -ItemType Directory -Force logs | Out-Null
$ecl = "metadata/groups_cluster_nosex.json"
$ccl = "data/cv/metadata/groups_cluster_nosex.json"

function New-Run($name, [string[]]$a) { @{name = $name; args = $a} }
$cv = @("--dataset", "cv")
$runs = @(
    # 1. decisive: DRO-true seed 0 on both datasets
    (New-Run "cv_dro_true_seed0" ($cv + @("--method", "dro", "--groups", "true", "--seed", "0"))),
    (New-Run "dro_true_seed0" @("--method", "dro", "--groups", "true", "--seed", "0")),
    # 2. rest of seed 0
    (New-Run "cv_dro_true_few_seed0" ($cv + @("--method", "dro", "--groups", "true", "--split-file", "split_few.json", "--seed", "0"))),
    (New-Run "cv_dro_clusternosex_seed0" ($cv + @("--method", "dro", "--groups", "cluster", "--groups-file", $ccl, "--seed", "0"))),
    (New-Run "cv_dro_random_seed0" ($cv + @("--method", "dro", "--groups", "random", "--seed", "0"))),
    (New-Run "dro_clusternosex_seed0" @("--method", "dro", "--groups", "cluster", "--groups-file", $ecl, "--seed", "0")),
    (New-Run "dro_random_seed0" @("--method", "dro", "--groups", "random", "--seed", "0"))
)
# 3. EdAcc DRO seeds 1-2 (moved ahead of CV seeds on 2026-12-01: EdAcc carries the clearest effect)
foreach ($s in 1, 2) {
    $runs += (New-Run "dro_true_seed$s" @("--method", "dro", "--groups", "true", "--seed", "$s"))
    $runs += (New-Run "dro_clusternosex_seed$s" @("--method", "dro", "--groups", "cluster", "--groups-file", $ecl, "--seed", "$s"))
    $runs += (New-Run "dro_random_seed$s" @("--method", "dro", "--groups", "random", "--seed", "$s"))
}
# 4. Common Voice seed 2 (cv_dro_true_seed2, cv_erm_few_seed2, cv_dro_true_few_seed2) is
#    deferred until after the 12/3 checkpoint; seeds 0-1 are done and cv_erm_seed2 finished.

foreach ($r in $runs) {
    $n = $r.name
    if (Test-Path "outputs/${n}_test.json") { Write-Host "skip $n (already evaluated)"; continue }
    $ds = if ($n -like "cv_*") { @("--dataset", "cv") } else { @() }
    Write-Host "$(Get-Date -Format HH:mm) train $n"
    & $Python src/train.py @($r.args) --name $n *> "logs/$n.log"
    if ($LASTEXITCODE -ne 0) { Write-Host "  FAILED (see logs/$n.log)"; continue }
    Write-Host "$(Get-Date -Format HH:mm) eval  $n"
    & $Python src/evaluate.py @ds --checkpoint "checkpoints/$n" --split test *> "logs/${n}_eval.log"
    if ($LASTEXITCODE -ne 0) { Write-Host "  eval FAILED (see logs/${n}_eval.log)" }
}
Write-Host "$(Get-Date -Format HH:mm) done"
