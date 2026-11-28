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
try {
    Write-Output "=== Ratings refresh: $(Get-Date -Format s) ==="
    git checkout main | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "git checkout main failed (commit or stash your changes first)" }
    git pull --ff-only | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "git pull failed" }

    $python = Join-Path $repo "venv\Scripts\python.exe"
    if (-not (Test-Path $python)) { $python = "python" }   # no venv: use PATH python
    & $python update_current_season.py | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "update_current_season.py failed (exit $LASTEXITCODE) - see the output above" }

    git add data/ratings.csv data/ratings_as_of.json | Out-Host
    git diff --cached --quiet
    if ($LASTEXITCODE -eq 0) {
        Write-Output "Ratings unchanged; nothing to push."
    } else {
        git commit -m "Ratings refresh (PC): $(Get-Date -Format yyyy-MM-dd)" | Out-Host
        git push | Out-Host
        if ($LASTEXITCODE -ne 0) {
            # The daily Action may have pushed in between: rebase onto it once.
            git pull --rebase | Out-Host
            git push | Out-Host
            if ($LASTEXITCODE -ne 0) { throw "git push failed" }
        }
        Write-Output "Ratings pushed. The BOB daily job will use them."
    }
} catch {
    Write-Output "FAILED: $_"
    $code = 1
} finally {
    Stop-Transcript | Out-Null
}
exit $code
