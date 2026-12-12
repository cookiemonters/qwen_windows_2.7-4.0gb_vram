@echo off
cd /d "%~dp0"
nvidia-smi > gpu_check.log 2>&1
powershell -NoProfile -Command "Get-PhysicalDisk | Format-Table FriendlyName,MediaType,BusType,Size -AutoSize; Get-Partition -DriveLetter E | Get-Disk | Format-Table FriendlyName,BusType -AutoSize; Get-Counter '\PhysicalDisk(*)\Disk Read Bytes/sec','\PhysicalDisk(*)\Avg. Disk sec/Read' -SampleInterval 2 -MaxSamples 2 | %% { $_.CounterSamples | ? { $_.CookedValue -gt 0 } | ft Path,CookedValue -AutoSize }; Get-Process python* | ft Id,CPU,WorkingSet64 -AutoSize" >> gpu_check.log 2>&1
