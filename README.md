# jupyter-demonotebooks

Sammlung von Demo-Notebooks, Analysen und Visualisierungen aus mehreren Jahren: Jupyter Notebooks und
eigenständige Python-Skripte in thematischen Unterordnern (`calculate_pi`, `chess_and_king`, `ml/titanic`,
`new_in_python3-10`, `statistics`, `talks_and_slides`, `visuals`).

## Abhängigkeiten

Alle Unterprojekte teilen sich **ein** zentrales virtual environment im Repository-Root, verwaltet mit
[`uv`](https://docs.astral.sh/uv/). Es gibt keine separaten `requirements.txt`/`environment.yml` mehr in den
Unterordnern.

```bash
uv sync                 # Kern-Pakete + Standardgruppen (notebooks, web) installieren
uv sync --group extras  # zusätzlich: line-profiler, memory-profiler, netCDF4, numexpr, pandas-datareader
```

Das erzeugt `.venv` im Repository-Root (Python 3.12, siehe `.python-version`). Danach:

```bash
.venv/bin/python pfad/zum/skript.py
# oder, von überall im Repo:
uv run python pfad/zum/skript.py
```

Für Jupyter Notebooks: `uv run jupyter lab` startet JupyterLab mit allen installierten Kernel-Paketen; die
Notebooks in diesem Repository benötigen keine eigene Kernel-Registrierung, da `ipykernel` über die
`notebooks`-Gruppe installiert wird.

### Struktur von `pyproject.toml`

- **`dependencies`**: Pakete, die tatsächlich von mindestens einem Skript oder Notebook importiert werden
  (numpy, pandas, matplotlib, scipy, scikit-learn, seaborn, pillow, plotly, shapely, pyshp, joblib, openpyxl).
- **`dependency-groups`**:
  - `notebooks` — Jupyter/JupyterLab zum Ausführen der `.ipynb`-Dateien.
  - `web` — FastAPI/Pydantic/Uvicorn für die Beispiel-API in `ml/titanic/app`.
  - `extras` — Pakete aus der früheren Root-`requirements.txt`, die im Code nirgends importiert werden
    (nur bei Bedarf installieren: `uv sync --group extras`).

`notebooks` und `web` sind Standardgruppen (`uv sync` installiert sie automatisch); `extras` nicht.

### Warum noch eine `requirements.txt`?

Die schlanke `requirements.txt` im Root dient **ausschließlich** [mybinder.org](https://mybinder.org) (siehe
`calculate_pi/README.md`): der zugrundeliegende Build (`repo2docker`) erkennt kein `pyproject.toml`. Sie wird von
Hand aus den Kern- und `notebooks`/`web`-Paketen von `pyproject.toml` abgeleitet. Für die lokale Entwicklung ist
`pyproject.toml`/`uv.lock` über `uv sync` die maßgebliche Quelle.

## Unterprojekte mit eigenen Hinweisen

Einige Unterordner haben eigene `README.md`-Dateien mit projektspezifischen Details (Datenformat, CLI-Optionen,
Reproduktionsschritten):

- `visuals/train_travel_2026/README.md` — Bahnfahrten-Visualisierungen (Social-Media-Grafiken, A3-Poster).
- `visuals/customer_segmentation/README.md` — Spenden-Segmentierungsanalyse (RFM, K-Means, Propensity-Modell).
- `ml/titanic/` — Titanic-Überlebensmodell samt FastAPI-Beispielanwendung (`app/`).

Alle laufen mit dem zentralen Root-`.venv`.
