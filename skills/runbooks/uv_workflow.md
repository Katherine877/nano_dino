# uv Workflow

- Create env: `uv venv`
- Install local package: `uv pip install -e .[train,dev]`
- Sync later when dependency set stabilizes: `uv lock && uv sync`
