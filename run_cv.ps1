# Common Voice runs, one at a time: zero-shot, clustering, then train + test eval.
# Prerequisites: src/cv_metadata.py, src/cv_split.py, src/cv_extract.py clips.
# Usage (from the repo root):  .\run_cv.ps1            # seed 0
#                              .\run_cv.ps1 -Seeds 0,1
# Logs go to logs/<run>.log; a run already evaluated (outputs/<run>_test.json) is skipped.
#                              .\run_cv.ps1 -Seeds 1,2 -Only erm,dro_true,erm_few,dro_true_few
#                              .\run_cv.ps1 -Only none -Adj 5,10   # group-adjustment runs only
param([int[]]$Seeds = @(0),
      [string[]]$Only = @(),   # condition names without the cv_ prefix and seed; empty = all
      [int[]]$Adj = @(),       # extra DRO-true runs with group adjustment C (--dro-adj)
      [string]$Python = "C:\Users\aaqui\miniconda3\envs\env445\python.exe")

New-Item -ItemType Directory -Force logs | Out-Null
$meta = "data/cv/metadata"

function Invoke-Step($label, $log, [string[]]$cmd) {
    Write-Host "$(Get-Date -Format HH:mm) $label"
    & $Python @cmd *> "logs/$log.log"
    if ($LASTEXITCODE -ne 0) { Write-Host "  FAILED (see logs/$log.log)"; return $false }
    return $true
}

if (-not (Test-Path "outputs/cv_zeroshot_test.json")) {
    Invoke-Step "eval  cv_zeroshot" "cv_zeroshot_eval" @("src/evaluate.py", "--dataset", "cv", "--zero-shot", "--split", "test") | Out-Null
}
if (-not (Test-Path "$meta/groups_cluster_nosex.json")) {
    if (Invoke-Step "cluster cv" "cv_cluster" @("src/cluster.py", "--dataset", "cv")) {
        Invoke-Step "cluster cv (sex removed)" "cv_cluster_nosex" @("src/cluster.py", "--dataset", "cv", "--reuse-embeddings", "--remove-sex") | Out-Null
    }
}

foreach ($s in $Seeds) {
    $runs = @(
        @{name = "cv_erm_seed$s";              args = @("--method", "erm")},
        @{name = "cv_dro_true_seed$s";         args = @("--method", "dro", "--groups", "true")},
        @{name = "cv_erm_few_seed$s";          args = @("--method", "erm", "--split-file", "split_few.json")},
        @{name = "cv_dro_true_few_seed$s";     args = @("--method", "dro", "--groups", "true", "--split-file", "split_few.json")},
        @{name = "cv_dro_clusternosex_seed$s"; args = @("--method", "dro", "--groups", "cluster", "--groups-file", "$meta/groups_cluster_nosex.json")},
        @{name = "cv_dro_random_seed$s";       args = @("--method", "dro", "--groups", "random")}
    )
    if ($Only.Count -gt 0) { $runs = @($runs | Where-Object { $Only -contains ($_.name -replace '^cv_', '' -replace "_seed$s$", '') }) }
    foreach ($c in $Adj) {
        $runs += @{name = "cv_dro_true_adj${c}_seed$s"; args = @("--method", "dro", "--groups", "true", "--dro-adj", "$c")}
    }
    foreach ($r in $runs) {
        $n = $r.name
        if (Test-Path "outputs/${n}_test.json") { Write-Host "skip $n (already evaluated)"; continue }
        if (-not (Invoke-Step "train $n" $n (@("src/train.py", "--dataset", "cv") + $r.args + @("--seed", "$s", "--name", $n)))) { continue }
        Invoke-Step "eval  $n" "${n}_eval" @("src/evaluate.py", "--dataset", "cv", "--checkpoint", "checkpoints/$n", "--split", "test") | Out-Null
    }
}
Write-Host "$(Get-Date -Format HH:mm) done"
