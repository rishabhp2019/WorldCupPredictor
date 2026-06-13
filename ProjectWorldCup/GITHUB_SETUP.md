# Pushing this project to GitHub

Run these from inside the `ProjectWorldCup` folder on your computer (the same
machine where you can see the files). Each step is one paste.

## 1. Create the repository on GitHub
Go to <https://github.com/new>, give it a name (e.g. `world-cup-2026-predictor`),
leave it **empty** (do *not* add a README/.gitignore/license — this repo already
has them), and click **Create repository**. Copy the repo URL it shows you, e.g.
`https://github.com/<you>/world-cup-2026-predictor.git`.

## 2. Initialise and make the first commit

```bash
cd path/to/ProjectWorldCup

git init
git add .
git commit -m "Initial commit: hybrid Elo+Poisson World Cup 2026 predictor with web dashboard"
```

## 3. Connect to GitHub and push

```bash
git branch -M main
git remote add origin https://github.com/<you>/world-cup-2026-predictor.git
git push -u origin main
```

If prompted for credentials, use a **GitHub Personal Access Token** as the
password (Settings → Developer settings → Personal access tokens), or set up the
GitHub CLI (`gh auth login`) first.

## What gets committed

Tracked: the code (`model.py`, `run.py`, `app.py`), the dashboard
(`templates/index.html`), the seed data (`data/elo_seed.json`,
`data/fixtures.json`, `data/results.json`), docs, and config.

Ignored (see `.gitignore`): `data/model_state.json` (live mutating state — it
regenerates from the seed + results), the `reports/` folder, `__pycache__/`,
virtualenvs, and OS/editor cruft.

## Updating later

After the model runs and you want to publish new results/predictions:

```bash
git add data/results.json
git commit -m "Update results through <date>"
git push
```
