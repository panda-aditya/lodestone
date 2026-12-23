# Logs the load that Windows processes put on the CPU while a benchmark runs
# in WSL2 (D-043). Every few seconds it writes one line: the UTC time and how
# many logical CPUs' worth of work all visible Windows processes did since the
# last line. The WSL2 virtual machine is not among them (an unelevated process
# cannot see it), so this is the load from outside the benchmark. It stops when
# StopFile exists.
#
# The third column is how many 4 KB pages a second Windows read back from disk
# (D-078). WSL2's memory can be paged out by Windows without WSL2 or its own
# counters showing it.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File load_sampler.ps1 -Out load.csv -StopFile stop

param(
    [Parameter(Mandatory = $true)][string]$Out,
    [Parameter(Mandatory = $true)][string]$StopFile,
    [int]$Seconds = 5
)

function Get-CpuTimes {
    $times = @{}
    foreach ($p in Get-Process) {
        if ($p.Id -eq $PID -or $null -eq $p.CPU) { continue }
        $times[$p.Id] = $p.CPU
    }
    return $times
}

function Get-PagesIn { return [double](Get-CimInstance Win32_PerfRawData_PerfOS_Memory).PagesInputPersec }

"utc,other_cpus,pages_in_per_s" | Out-File -FilePath $Out -Encoding ascii
$prev = Get-CpuTimes
$prevPages = Get-PagesIn
$t0 = Get-Date
while (-not (Test-Path $StopFile)) {
    Start-Sleep -Seconds $Seconds
    $now = Get-Date
    $cur = Get-CpuTimes
    $pages = Get-PagesIn
    $busy = 0.0
    foreach ($id in $cur.Keys) {
        # A process that was not there last time started since: count all its CPU time.
        if ($prev.ContainsKey($id)) { $busy += [math]::Max(0.0, $cur[$id] - $prev[$id]) } else { $busy += $cur[$id] }
    }
    $elapsed = ($now - $t0).TotalSeconds
    # The counter is 32 bits wide and wraps.
    $in = $pages - $prevPages
    if ($in -lt 0) { $in += 4294967296 }
    $line = "{0},{1},{2}" -f $now.ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ"), ($busy / $elapsed).ToString("F3", [Globalization.CultureInfo]::InvariantCulture), ($in / $elapsed).ToString("F0", [Globalization.CultureInfo]::InvariantCulture)
    Add-Content -Path $Out -Value $line -Encoding ascii
    $prev = $cur
    $prevPages = $pages
    $t0 = $now
}
