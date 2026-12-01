# Train + evaluate all four conditions for each seed, one run at a time.
# Usage (from the repo root):  .\run_experiments.ps1            # seeds 0 1 2
#                              .\run_experiments.ps1 -Seeds 0   # one seed
# Logs go to logs/<run>.log; a run already evaluated (outputs/<run>_test.json) is skipped.
param([int[]]$Seeds = @(0, 1, 2),
      [string]$Python = "C:\Users\aaqui\miniconda3\envs\env445\python.exe")

New-Item -ItemType Directory -Force logs | Out-Null
foreach ($s in $Seeds) {
    $runs = @(
        @{name = "erm_seed$s";              args = @("--method", "erm")},
        @{name = "dro_true_seed$s";         args = @("--method", "dro", "--groups", "true")},
        @{name = "dro_clusternosex_seed$s"; args = @("--method", "dro", "--groups", "cluster",
                                                     "--groups-file", "metadata/groups_cluster_nosex.json")},
        @{name = "dro_random_seed$s";       args = @("--method", "dro", "--groups", "random")}
    )
    foreach ($r in $runs) {
        $n = $r.name
        if (Test-Path "outputs/${n}_test.json") { Write-Host "skip $n (already evaluated)"; continue }
        Write-Host "$(Get-Date -Format HH:mm) train $n"
        & $Python src/train.py @($r.args) --seed $s --name $n *> "logs/$n.log"
        if ($LASTEXITCODE -ne 0) { Write-Host "  FAILED (see logs/$n.log)"; continue }
        Write-Host "$(Get-Date -Format HH:mm) eval  $n"
        & $Python src/evaluate.py --checkpoint "checkpoints/$n" --split test *> "logs/${n}_eval.log"
        if ($LASTEXITCODE -ne 0) { Write-Host "  eval FAILED (see logs/${n}_eval.log)" }
    }
}
Write-Host "$(Get-Date -Format HH:mm) done"
