# Overnight add-on (2026-12-01), started while run_master.ps1 is running. Waits for the
# master queue to exit, then runs, one job at a time:
#   1. Common Voice seed 2, many vs. few speakers (ERM + DRO-true on each split)
#   2. EdAcc frozen encoder, seed 0 (ERM + DRO-true)
# Never starts a training run after the cutoff (07:00 next morning) or while another
# train/evaluate/cluster python process is alive. Finished runs are skipped, so a
# rerun resumes. Log: logs/extra_queue.log
param([string]$Python = "C:\Users\aaqui\miniconda3\envs\env445\python.exe",
      [int]$CutoffHour = 7)

$cutoff = (Get-Date).Date.AddDays(1).AddHours($CutoffHour)
if ((Get-Date).Hour -lt $CutoffHour) { $cutoff = (Get-Date).Date.AddHours($CutoffHour) }

function Get-GpuJobs {
    @(Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
      Where-Object { $_.CommandLine -match 'src[\\/](train|evaluate|cluster)\.py' })
}
function Wait-NoGpuJob {
    while ((Get-GpuJobs).Count -gt 0) { Start-Sleep -Seconds 60 }
}
function Test-Cutoff($n) {
    if ((Get-Date) -ge $cutoff) { Write-Host "$(Get-Date -Format HH:mm) cutoff: not starting $n"; return $true }
    return $false
}

# 1. wait for the master queue (must be found: otherwise abort rather than risk two jobs)
$master = Get-CimInstance Win32_Process -Filter "Name = 'powershell.exe'" |
          Where-Object { $_.CommandLine -match 'run_master\.ps1' }
if (-not $master -and -not (Test-Path "outputs/dro_random_seed2_test.json")) {
    Write-Host "$(Get-Date -Format HH:mm) master queue not found and not finished: aborting"; exit 1
}
if ($master) {
    Write-Host "$(Get-Date -Format HH:mm) waiting for master queue (pid $($master.ProcessId -join ','))"
    Wait-Process -Id $master.ProcessId -ErrorAction SilentlyContinue
}
Write-Host "$(Get-Date -Format HH:mm) master queue exited; cutoff $($cutoff.ToString('MM-dd HH:mm'))"

# 2. Common Voice seed 2, one condition per call so the cutoff applies between runs
foreach ($c in "erm", "dro_true", "erm_few", "dro_true_few") {
    $n = "cv_${c}_seed2"
    if (Test-Path "outputs/${n}_test.json") { Write-Host "skip $n (already evaluated)"; continue }
    if (Test-Cutoff $n) { continue }
    Wait-NoGpuJob
    & .\run_cv.ps1 -Seeds 2 -Only $c -Python $Python
}

# 3. EdAcc frozen encoder
$dro = @("--method", "dro", "--groups", "true")
$runs = @(
    @{name = "erm_frozen_seed0";      args = @("--method", "erm", "--freeze-encoder", "--seed", "0")},
    @{name = "dro_true_frozen_seed0"; args = ($dro + @("--freeze-encoder", "--seed", "0"))}
)
foreach ($r in $runs) {
    $n = $r.name
    if (Test-Path "outputs/${n}_test.json") { Write-Host "skip $n (already evaluated)"; continue }
    if (Test-Cutoff $n) { continue }
    Wait-NoGpuJob
    Write-Host "$(Get-Date -Format HH:mm) train $n"
    & $Python src/train.py @($r.args) --name $n *> "logs/$n.log"
    if ($LASTEXITCODE -ne 0) { Write-Host "  FAILED (see logs/$n.log)"; continue }
    Write-Host "$(Get-Date -Format HH:mm) eval  $n"
    & $Python src/evaluate.py --checkpoint "checkpoints/$n" --split test *> "logs/${n}_eval.log"
    if ($LASTEXITCODE -ne 0) { Write-Host "  eval FAILED (see logs/${n}_eval.log)" }
}
Write-Host "$(Get-Date -Format HH:mm) done"
