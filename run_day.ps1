# Wednesday 12/2 queue, replacing the rest of run_master.ps1 / run_extra.ps1 after the
# overnight stall (dro_true_specaug_seed0 froze at 00:52 after saving its step-1500
# checkpoint, when the C drive was nearly full). One job at a time, in priority order:
#   1. score the saved dro_true_specaug_seed0 checkpoint (training not resumed)
#   2. DRO-true with group adjustment C = 5
#   3. DRO clusters (sex removed) / random groups, seeds 1-2
#   4. Common Voice seed 2, many vs. few speakers (via run_cv.ps1)
# Dropped: frozen-encoder runs (memorization hypothesis already rejected).
# A run already evaluated (outputs/<run>_test.json) is skipped. Log: logs/day_queue.log
param([string]$Python = "C:\Users\aaqui\miniconda3\envs\env445\python.exe")

$ecl = "metadata/groups_cluster_nosex.json"
$dro = @("--method", "dro", "--groups", "true")

function Invoke-Eval($n) {
    Write-Host "$(Get-Date -Format HH:mm) eval  $n"
    & $Python src/evaluate.py --checkpoint "checkpoints/$n" --split test *> "logs/${n}_eval.log"
    if ($LASTEXITCODE -ne 0) { Write-Host "  eval FAILED (see logs/${n}_eval.log)" }
}

# 1. stalled run: score what was saved
if (-not (Test-Path "outputs/dro_true_specaug_seed0_test.json")) { Invoke-Eval "dro_true_specaug_seed0" }

# 2-3. EdAcc runs
$runs = @(@{name = "dro_true_adj5_seed0"; args = ($dro + @("--dro-adj", "5", "--seed", "0"))})
foreach ($s in 1, 2) {
    $runs += @{name = "dro_clusternosex_seed$s"; args = @("--method", "dro", "--groups", "cluster", "--groups-file", $ecl, "--seed", "$s")}
    $runs += @{name = "dro_random_seed$s";       args = @("--method", "dro", "--groups", "random", "--seed", "$s")}
}
foreach ($r in $runs) {
    $n = $r.name
    if (Test-Path "outputs/${n}_test.json") { Write-Host "skip $n (already evaluated)"; continue }
    Write-Host "$(Get-Date -Format HH:mm) train $n"
    & $Python src/train.py @($r.args) --name $n *> "logs/$n.log"
    if ($LASTEXITCODE -ne 0) { Write-Host "  FAILED (see logs/$n.log)"; continue }
    Invoke-Eval $n
}

# 4. Common Voice seed 2
& .\run_cv.ps1 -Seeds 2 -Only erm, dro_true, erm_few, dro_true_few -Python $Python
Write-Host "$(Get-Date -Format HH:mm) done"
