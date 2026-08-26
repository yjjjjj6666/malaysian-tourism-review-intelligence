# Operational Refresh

This folder contains scheduler-ready operational scripts for the upgraded system.

## Main Wrapper

- PowerShell wrapper:
  - `run_operational_refresh.ps1`
- Scheduled-task registration helper:
  - `register_operational_refresh_task.ps1`
- PostgreSQL launch wrapper:
  - `run_app_upgrade_postgres.ps1`

## Safe Default Refresh

The default refresh plan is:

- `02_clean_langid`
- `03_build_datasets`
- `07_complaint_state`
- `08_time_intelligence`
- `09_export_app_assets`

This default avoids heavy retraining, live external fetches, and screenshot-generation steps unless you explicitly add them.

## Example Manual Run

```powershell
.\ops\run_operational_refresh.ps1
```

## Example Dry Run

```powershell
.\ops\run_operational_refresh.ps1 -DryRun
```

## Register a Daily Windows Task

Example: register a daily 09:00 refresh against PostgreSQL.

```powershell
.\ops\register_operational_refresh_task.ps1 -DatabaseUrl $env:DATABASE_URL
```

## PostgreSQL App Launch

Use this wrapper when you want the upgraded app to run against a PostgreSQL database instead of the default SQLite file.

Example with an interactive password prompt:

```powershell
.\ops\run_app_upgrade_postgres.ps1
```

Example with password supplied explicitly and exports refreshed before app launch:

```powershell
.\ops\run_app_upgrade_postgres.ps1 -Password 123456 -SyncExports
```

Example validation without launching Streamlit:

```powershell
.\ops\run_app_upgrade_postgres.ps1 -Password 123456 -NoAppLaunch
```

## Example Windows Task Scheduler Action

Program/script:

```text
powershell.exe
```

Add arguments:

```text
-ExecutionPolicy Bypass -File D:\下载软件\谷歌\malaysia_tourism_demo\ops\run_operational_refresh.ps1
```

## Logs

Refresh logs are written to:

- `results/automation/refresh_runs.jsonl`
- `results/automation/latest_refresh_summary.json`

The latest run metadata is also stored in the configured database target.
