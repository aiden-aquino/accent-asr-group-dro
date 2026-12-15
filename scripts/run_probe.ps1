# Held-out-speaker DRO (12/2): waits for run_day.ps1 to exit, then, one job at a time:
#   1. dro_probe_seed0         DRO, weights from held-out probe speakers, balanced batches
#   2. dro_probe_nat_seed0     same, natural (unbalanced) batches
#   3. erm_probeout_seed0      ERM without the probe speakers (matched baseline)
#   4. Whisper-encoder clustering (src/cluster_whisper.py)
# Never starts a job while another train/evaluate/cluster python process is alive.
# Log: logs/probe_queue.log
param([string]$Python = "C:\Users\aaqui\miniconda3\envs\env445\python.exe")

function Get-GpuJobs {
    @(Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
      Where-Object { $_.CommandLine -match 'src[\/](train|evaluate|cluster|cluster_whisper)\.py' })
}
function Wait-NoGpuJob { while ((Get-GpuJobs).Count -gt 0) { Start-Sleep -Seconds 60 } }

$day = Get-CimInstance Win32_Process -Filter "Name = 'powershell.exe'" | Where-Object { $_.CommandLine -match 'run_day\.ps1' }
if ($day) {
    Write-Host "$(Get-Date -Format HH:mm) waiting for day queue (pid $($day.ProcessId -join ','))"
    Wait-Process -Id $day.ProcessId -ErrorAction SilentlyContinue
}
Write-Host "$(Get-Date -Format HH:mm) day queue exited"

$probe = @("--probe-speakers", "2", "--seed", "0")
$runs = @(
    @{name = "dro_probe_seed0";     args = (@("--method", "dro", "--groups", "true", "--dro-signal", "probe") + $probe)},
    @{name = "dro_probe_nat_seed0"; args = (@("--method", "dro", "--groups", "true", "--dro-signal", "probe", "--dro-sampling", "natural") + $probe)},
    @{name = "erm_probeout_seed0";  args = (@("--method", "erm") + $probe)}
)
foreach ($r in $runs) {
    $n = $r.name
    if (Test-Path "outputs/${n}_test.json") { Write-Host "skip $n (already evaluated)"; continue }
    Wait-NoGpuJob
    Write-Host "$(Get-Date -Format HH:mm) train $n"
    & $Python -u src/train.py @($r.args) --name $n *> "logs/$n.log"
    if ($LASTEXITCODE -ne 0) { Write-Host "  FAILED (see logs/$n.log)"; continue }
    Write-Host "$(Get-Date -Format HH:mm) eval  $n"
    & $Python src/evaluate.py --checkpoint "checkpoints/$n" --split test *> "logs/${n}_eval.log"
    if ($LASTEXITCODE -ne 0) { Write-Host "  eval FAILED (see logs/${n}_eval.log)" }
}

if (-not (Test-Path "outputs/analysis/whisper_clusters.json")) {
    Wait-NoGpuJob
    Write-Host "$(Get-Date -Format HH:mm) cluster whisper (EdAcc)"
    & $Python -u src/cluster_whisper.py *> "logs/cluster_whisper.log"
    if ($LASTEXITCODE -ne 0) { Write-Host "  FAILED (see logs/cluster_whisper.log)" }
}
Write-Host "$(Get-Date -Format HH:mm) done"
