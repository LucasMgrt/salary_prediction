# esme - salary prediction

salarie prediction


## 1. Prerequisites

The following tools are required:

- [Git](https://git-scm.com/)
- [gh](https://cli.github.com/)
- [uv](https://docs.astral.sh/uv/)
- [docker](https://docs.docker.com/engine/install/)
- Python >=3.11

Verify the tools:

```bash
git --version
uv --version
python3 --version
gh --version
docker --version
```

## Project setup

This section explains the steps required to start developing for the project.

### Installation Project dependencies


```bash
make installers ENV=local
```

You can get into your virtual environment by running:

```bash
source .venv/bin/activate
```

## Project

- python_version: `3.11`
- package_name: `salary_prediction`
- package_version: `0.1.0`
- project_team: `esme`
`


## Technical Architecture

## Lab 2 | Usage

```bash
uv sync
make compose-up                   # MLflow on http://localhost:5050
uv run pytest
uv run salary_prediction train    # train, track and register the model
uv run salary_prediction serve    # prediction API on http://127.0.0.1:8000/docs
```

See `docs/lab2_partie2.md`, `docs/model_card.md` and `docs/monitoring.md`.
