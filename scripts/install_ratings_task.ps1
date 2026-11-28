# install_ratings_task.ps1 - Register the "BOB Ratings Refresh" Windows scheduled
# task. It runs scripts\refresh_ratings.ps1 every day at 7:00 a.m. (local time),
# ahead of the BOB daily GitHub Action at ~8:07 a.m. ET. If the PC is off or
# asleep then (and can't be woken), it runs as soon as it's next available (StartWhenAvailable); the
# Action accepts ratings up to 3 days old, so a missed morning is fine.
#
# Install (once):  powershell -ExecutionPolicy Bypass -File scripts\install_ratings_task.ps1
# Other time:      ... -File scripts\install_ratings_task.ps1 -At 6:30am
# Test it now:     Start-ScheduledTask -TaskName "BOB Ratings Refresh"
# Check the log:   Get-Content logs\ratings_refresh.log -Tail 30
# Remove it:       Unregister-ScheduledTask -TaskName "BOB Ratings Refresh" -Confirm:$false
#
# If you're not on Eastern time, pick a local time that lands before 8 a.m. ET.

param([string]$At = "7:00am")

$ErrorActionPreference = "Stop"
$name = "BOB Ratings Refresh"
$script = Join-Path $PSScriptRoot "refresh_ratings.ps1"
$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$script`""
$trigger = New-ScheduledTaskTrigger -Daily -At $At
# Laptop-friendly: Windows' defaults skip the task on battery (it sits "Queued")
# and kill it if the charger is unplugged mid-run. -WakeToRun wakes the PC from
# sleep at the trigger time, if Windows allows wake timers (Power Options >
# Sleep > Allow wake timers; check with: powercfg /waketimers). It can't wake a
# PC that is shut down or hibernating, and some Modern Standby laptops ignore it.
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -RunOnlyIfNetworkAvailable `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -WakeToRun `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 10)
Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger `
    -Settings $settings -Force `
    -Description "Pulls this morning's Barttorvik ratings for B.O.B. and pushes them to GitHub." | Out-Null
$next = (Get-ScheduledTask -TaskName $name | Get-ScheduledTaskInfo).NextRunTime
Write-Output "Installed '$name'. Next run: $next"
Write-Output "Runs:     $script"
Write-Output "Log:      $(Join-Path (Split-Path -Parent $PSScriptRoot) 'logs\ratings_refresh.log')"
