# refresh_ratings.ps1 - Pull this morning's Barttorvik ratings on this PC and
# push them, so the BOB daily GitHub Action (which Barttorvik blocks) predicts
# from fresh numbers. Used by the "BOB Ratings Refresh" scheduled task
# (install_ratings_task.ps1), or run it by hand:
#   powershell -ExecutionPolicy Bypass -File scripts\refresh_ratings.ps1
#
# Steps: switch to main and pull, run update_current_season.py with the project
# venv (rewrites this season's rows in data/ratings.csv and stamps
# data/ratings_as_of.json), then commit and push just those two files.
# Everything is logged to logs\ratings_refresh.log (git-ignored).
#
# Native commands (git, python) are checked with $LASTEXITCODE, not exceptions:
# git writes progress to stderr, which Windows PowerShell 5.1 would otherwise
# treat as an error. "| Out-Host" puts their output into the transcript log.

$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
New-Item -ItemType Directory -Force -Path (Join-Path $repo "logs") | Out-Null
Start-Transcript -Path (Join-Path $repo "logs\ratings_refresh.log") -Append | Out-Null
$code = 0
# Unattended runs have no one to answer a credential prompt: fail instead of hanging.
$env:GIT_TERMINAL_PROMPT = "0"
try {
    Write-Output "=== Ratings refresh: $(Get-Date -Format s) ==="
    # Which copy of the repo is this, and where does it push? (Catches a task
    # registered from a second clone.)
    Write-Output "Repo:   $repo"
    Write-Output "Script: $PSCommandPath"
    Write-Output "Origin: $(git remote get-url origin)"
    git checkout main | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "git checkout main failed (commit or stash your changes first)" }
    # Not --ff-only: if an earlier run committed but couldn't push, that commit is
    # replayed on top. --autostash sets other uncommitted changes aside meanwhile.
    git pull --rebase --autostash origin main | Out-Host
    if ($LASTEXITCODE -ne 0) {
        git rebase --abort 2>$null | Out-Null      # never leave a half-done rebase behind
        throw "git pull failed"
    }

    $python = Join-Path $repo "venv\Scripts\python.exe"
    if (-not (Test-Path $python)) { $python = "python" }   # no venv: use PATH python
    & $python update_current_season.py | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "update_current_season.py failed (exit $LASTEXITCODE) - see the output above" }

    # Both files must exist and the stamp must be today's; otherwise "git add"
    # stages nothing and the run would wrongly report "unchanged".
    $stampPath = Join-Path $repo "data\ratings_as_of.json"
    if (-not (Test-Path $stampPath)) { throw "data\ratings_as_of.json was not written" }
    $today = Get-Date -Format yyyy-MM-dd
    $asOf = (Get-Content $stampPath -Raw | ConvertFrom-Json).as_of
    if ($asOf -ne $today) { throw "ratings_as_of.json says as_of=$asOf, expected $today" }

    git add data/ratings.csv data/ratings_as_of.json | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "git add failed" }
    # Pathspecs on diff/commit: only these two files, even if other changes are
    # already staged in this clone (they stay staged, uncommitted).
    git diff --cached --quiet -- data/ratings.csv data/ratings_as_of.json
    if ($LASTEXITCODE -eq 0) {
        Write-Output "Ratings unchanged; nothing to push."
    } else {
        git commit -m "Ratings refresh (PC): $(Get-Date -Format yyyy-MM-dd)" -- data/ratings.csv data/ratings_as_of.json | Out-Host
        if ($LASTEXITCODE -ne 0) { throw "git commit failed" }
        # The daily Action may push at the same moment, so GitHub refuses ours:
        # put our commit on top of its commit and try again.
        $pushed = $false
        foreach ($n in 1..4) {
            git push origin main | Out-Host
            if ($LASTEXITCODE -eq 0) { $pushed = $true; break }
            Write-Output "Push refused (try $n of 4); catching up with GitHub..."
            Start-Sleep -Seconds (5 * $n)
            git pull --rebase --autostash origin main | Out-Host
            if ($LASTEXITCODE -ne 0) {
                git rebase --abort 2>$null | Out-Null
                throw "git pull --rebase failed"
            }
        }
        if (-not $pushed) { throw "git push failed" }
        Write-Output "Ratings pushed. The BOB daily job will use them."
    }
    # Confirm origin/main really has today's stamp (whether we pushed now or earlier).
    git fetch origin main | Out-Host
    $remoteJson = git show origin/main:data/ratings_as_of.json 2>$null | Out-String
    $remoteAsOf = if ($remoteJson.Trim()) { ($remoteJson | ConvertFrom-Json).as_of } else { "(missing)" }
    if ($remoteAsOf -ne $today) { throw "origin/main has ratings_as_of=$remoteAsOf, expected $today" }
    Write-Output "Verified: origin/main ratings_as_of.json = $remoteAsOf"
    Write-Output "Log: $(Join-Path $repo 'logs\ratings_refresh.log')"
} catch {
    Write-Output "FAILED: $_"
    $code = 1
} finally {
    Stop-Transcript | Out-Null
}
exit $code
