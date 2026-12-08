# Launch scripts/fill_small.sh through WMI (Win32_Process.Create), hidden, so it is not part of the
# Claude/VS Code process tree and keeps running if that session closes. Log: logs/fill_small.log in the repo.
$cmd = 'wsl.exe -d Ubuntu-26.04 -- bash -lc "cd ~/Repos/USC/CSCI-567-Proj && mkdir -p logs && bash scripts/fill_small.sh >> logs/fill_small.log 2>&1"'
$startup = New-CimInstance -ClassName Win32_ProcessStartup -Property @{ ShowWindow = [uint16]0 } -ClientOnly
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; ProcessStartupInformation = $startup }
"return code $($r.ReturnValue); Windows PID $($r.ProcessId)"
