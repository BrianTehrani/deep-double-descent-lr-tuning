# Launch scripts/batch2.sh through WMI (Win32_Process.Create), hidden, so the watcher is not part of
# the Claude/VS Code process tree and keeps running (and shelves the instance at the end) if that
# session closes. Log: logs/batch2_watcher.log in the repo.
$cmd = 'wsl.exe -d Ubuntu-26.04 -- bash -lc "cd ~/Repos/USC/CSCI-567-Proj && mkdir -p logs && bash scripts/batch2.sh >> logs/batch2_watcher.log 2>&1"'
$startup = New-CimInstance -ClassName Win32_ProcessStartup -Property @{ ShowWindow = [uint16]0 } -ClientOnly
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; ProcessStartupInformation = $startup }
"return code $($r.ReturnValue); watcher Windows PID $($r.ProcessId)"
