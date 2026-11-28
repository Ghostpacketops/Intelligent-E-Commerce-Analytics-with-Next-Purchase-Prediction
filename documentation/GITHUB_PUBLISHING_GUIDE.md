# GitHub Publishing Guide

This repository is configured to publish source code, documentation, the Streamlit app, and the base Power BI dashboard. It intentionally keeps private/local data, trained models, generated reports, uploaded company data, virtual environments, and Power BI company copies off GitHub.

## Before you publish

1. Open a PowerShell terminal in the project folder.
2. Check the files that will be included:

```powershell
git status
git diff --check
```

3. Confirm that no passwords, API keys, personal customer data, or local database files appear in the list. `.env` is ignored; use `.env.example` only as a template.

## First clean project commit

The following commands retain legacy clickstream material on your computer but remove it from Git tracking so it will not be uploaded in the next commit:

```powershell
git rm -r --cached Notebook RF_model extras imgs
git rm --cached data_without_purchase_event.csv asdf.md .envrc
```

Then add the active project files and commit them:

```powershell
git add .gitignore .env.example README.md requirements.txt app.py platform_core scripts documentation powerbi .streamlit .tool-versions
git commit -m "Prepare generic analytics platform for GitHub"
```

## Push to GitHub

The remote already configured for this project is `origin`. Verify it and push the `main` branch:

```powershell
git remote -v
git push -u origin main
```

GitHub may open a browser for sign-in. Sign in with the account that owns or has access to the destination repository, then return to the terminal after authorization completes.

## Confirm the upload

Open the repository on GitHub and check that it contains:

- `app.py`, `platform_core/`, and `scripts/`
- `documentation/` and `README.md`
- `powerbi/Ecommerce_Analytics_Dashboard.pbix`
- `.env.example` but **not** `.env`

It should not contain `.venv/`, `data/raw/`, `data/platform/`, `models/`, `reports/`, `powerbi/live_exports/`, or `powerbi/company_reports/`.

## Later updates

For future changes:

```powershell
git status
git add <the files you changed>
git commit -m "Describe your change"
git push
```
