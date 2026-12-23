# Starting the daily job on time

GitHub's timer was set for 8:07 a.m. ET. From Nov 29 to Dec 22, 2026 it started
the job 2.7 to 22.6 hours late (typically 8.6). The job now has three starters.
Any mix of them is safe: the first freeze wins, tipped games are never
predicted, and a run that only has an older day's ratings waits for the new
ones until 10:30 a.m. ET (unless a game tips within two hours).

| Starter | When | Setup |
|---|---|---|
| Your PC's ratings push | Seconds after the 7 a.m. refresh | None once this is on `main` |
| Outside timer | 8:15 and 10:35 a.m. ET, PC on or off (plus 1:30 a.m. for results) | Below, about 10 minutes |
| GitHub's timer | Whenever it gets to it | None |

If a game still tips without a pick, the run fails at the end (after saving
everything) and GitHub emails you.

## Outside timer (cron-job.org, free)

**1. Make a GitHub token that can only start workflows.** GitHub → Settings →
Developer settings → Personal access tokens → Fine-grained tokens → Generate:
- Repository access: only `march-madness-predictor`
- Repository permissions: **Actions: Read and write**, nothing else
- Expiration: after the season ends (say April 30)

Paste it only into cron-job.org, never into this repository or a chat.

**2. Create the job** at cron-job.org:
- URL: `https://api.github.com/repos/NagleyC30/march-madness-predictor/actions/workflows/bob-daily.yml/dispatches`
- Schedule: every day at 8:15 and 10:35, time zone America/New_York (two jobs
  if one can't hold both times)
- Optional third time, 1:30 a.m.: posts last night's results overnight. It makes no
  picks for the new day, because it waits for the morning's ratings.
- Method: `POST`, body: `{"ref":"main"}`
- Headers:
  - `Authorization`: `Bearer <your token>`
  - `Accept`: `application/vnd.github+json`
  - `Content-Type`: `application/json`
- Turn on "notify me when it fails"

**3. Test it.** Press the test-run button. A 2xx response means GitHub accepted
it, and a new "BOB daily" run should appear on the repository's Actions tab.

To stop it, turn the job off or delete the token on GitHub.

## Your PC

The 7 a.m. task only helps if the PC is awake. To check it, in PowerShell:

```powershell
Get-ScheduledTaskInfo -TaskName "BOB Ratings Refresh"
```

```powershell
powercfg /waketimers
```

## Selection Sunday: one thing to type (2027: March 14)

The daily job builds the bracket by itself, except for which regions meet in the
Final Four, which CBBD doesn't publish in advance. On Selection Sunday, open
`data/brackets/semis.csv` on GitHub (pencil icon) and add two rows, for example:

```
2027,East,South
2027,Midwest,West
```

Each row is one semifinal. The bracket opens on **Me vs The BOBs** after the next
run. Until the rows are there, each run emails you a "March bracket" alert.
