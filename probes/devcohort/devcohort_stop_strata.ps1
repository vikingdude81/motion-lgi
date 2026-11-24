# Stop the Strata serving stack (own-brain on :8080). Mirrors strata-upgrade skill kill set.
$ErrorActionPreference = 'SilentlyContinue'
$procs = Get-CimInstance Win32_Process | Where-Object {
    $_.CommandLine -match 'server\.py' -and $_.CommandLine -match 'strata' }
foreach ($p in $procs) {
    Write-Output ("killing pid " + $p.ProcessId)
    taskkill /PID $p.ProcessId /T /F | Out-Null
}
Stop-Process -Name strata, strata-vision -Force
Start-Sleep -Seconds 4
Write-Output "STRATA-STOPPED"
