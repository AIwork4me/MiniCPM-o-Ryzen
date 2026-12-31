# GPU activity probe for Radeon 8060S (gfx1151) evidence.
# Samples Windows GPU engine counters and AMD iGPU memory for N seconds.
# Usage: powershell -NoProfile -File scripts\gpu_probe.ps1 [seconds] [outfile.json]
param(
  [int]$Seconds = 20,
  [string]$OutFile = "gpu_probe.json"
)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new()

function Sample-Once {
  $eng = Get-Counter -Counter '\GPU Engine(*)\Utilization Percentage' -ErrorAction SilentlyContinue
  $total = 0.0
  foreach ($s in $eng.CounterSamples) { if ($s.CookedValue -gt 0) { $total += $s.CookedValue } }
  $mem = Get-Counter -Counter '\GPU Process Memory(*)\Dedicated Usage','\GPU Process Memory(*)\Shared Usage' -ErrorAction SilentlyContinue
  $ded = 0L; $shr = 0L
  foreach ($s in $mem.CounterSamples) {
    if ($s.CookedValue -gt 0) {
      if ($s.Path -like '*dedicated*') { $ded += $s.CookedValue }
      else { $shr += $s.CookedValue }
    }
  }
  [pscustomobject]@{
    at = (Get-Date).ToString('o')
    engine_util_pct = [math]::Round($total, 1)
    dedicated_bytes = $ded
    shared_bytes = $shr
  }
}

$samples = @()
$deadline = (Get-Date).AddSeconds($Seconds)
while ((Get-Date) -lt $deadline) {
  $samples += Sample-Once
  Start-Sleep -Milliseconds 900
}

$gpu = Get-CimInstance Win32_VideoController | Where-Object Name -match 'AMD|Radeon' |
  Select-Object Name, DriverVersion, AdapterRAM
$report = [pscustomobject]@{
  probe = 'GPU Engine utilization + GPU Process Memory'
  gpu = $gpu
  samples = $samples
  max_util_pct = ($samples | Measure-Object engine_util_pct -Maximum).Maximum
  max_shared_bytes = ($samples | Measure-Object shared_bytes -Maximum).Maximum
}
$report | ConvertTo-Json -Depth 4 | Set-Content -Encoding UTF8 $OutFile
$report | ConvertTo-Json -Depth 4 | Write-Output
