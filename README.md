# document-qa (Flask scaffold)

This is a minimal Flask scaffold intended as the starting point for porting a Spring-based
`document-qa` project to Python/Flask. It contains a small app with a `/health` endpoint and
an example `/documents` endpoint that returns placeholder data (no database, no authentication).

Quick start (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
# Run the app
python .\run.py
```

Run tests:

```powershell
.\.venv\Scripts\Activate.ps1
pytest -q
```

You can extend this scaffold by adding models, persistence, and mappings from the original
Spring project.

