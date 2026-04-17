# ConceptHack “Development of Methods for Medical Data Analysis” (WS 2025/26) - Topic: Vein Detection

This repository contains the outcome of the one-week hackathon from **22–28 March 2026** in **Sion, CH** (ConceptHack).

**Team:** Marco Spengler and Eva Pohlen  

---

## Repository & branches

| Branch | Purpose |
|--------|---------|
| **`main`** | **Recommended version for running** the application (stable baseline for operation). |
| **`prospector`** | Contains all adjustments for the **Prospector** linter. These changes might affect performance and could not be fully tested on the hardware. |

For normal use and further development: **check out `main`**.

---

## Documentation

- **User guides (German):** [Installation](INSTALLATION_GUIDE_DE.md),  [User guide](USER_GUIDE_DE.md)
- **Technical documentation (Sphinx):** Sources live under **`sphinx/`**. A statically prebuilt HTML bundle is in **`sphinx-html/`** (open **`index.html`** locally in a browser). To rebuild from source, see **Sphinx documentation** below.
- **PDF Documentation (German):** [Doku_Venenvisualisierung.pdf](documents/pdfs/Doku_Venenvisualisierung.pdf) — requirements, UML component and sequence diagrams, and the initial time plan (assuming a team of 3 people). Updated UML diagrams reflecting the final implementation are available here: [component diagram](documents/latex_documentation/graphics/component_diagram.png) and [sequence diagram (projection cycle)](documents/latex_documentation/graphics/sequence_diagram_projection_cycle.png).
- **Final sprint plans:** [sprintplan_day5.md](documents/sprintplans/sprintplan_day5.md) - the actual per-day sprint plans as executed during the hackathon.

---

## Project layout

| Area | Path / note |
|------|-------------|
| **Application entry point** | `src/main.py` |
| **GUI & application logic** | `src/camera_app.py`, window/projector code in `src/projector_window.py`, `src/projector_controller.py` |
| **Camera & processing** | `src/camera_worker.py`, `src/processing_pipeline.py`, `src/hand_segmentation.py`, `src/segmentation_worker.py` |
| **Calibration** | `src/camera_calibration.py`, `src/projector_overlap_calibration.py` |
| **C++ camera interface** | `src/cam_wrapper.cpp`, loaded module `src/mycam.pyd` |
| **Unit tests** | `tests/` (e.g. `tests/test_projector_overlap_calibration.py`) |
| **Technical documentation (Sphinx)** | Sources under `sphinx/` (RST files, `conf.py`, `Makefile`) |
| **Additional project material** | `documents/` (sprint plans, preparation, etc.) |
| **User guides (German)** | `USER_GUIDE_DE.md`, `INSTALLATION_GUIDE_DE.md` |

---

## Prerequisites

- **Python** 3.11+ (see `pyproject.toml`)
- **[Poetry](https://python-poetry.org/)** for dependency management and running the application
- For **camera hardware**: the IDS SDK must be available on the system (see `INSTALLATION_GUIDE_DE.md`)

---

## Commands: install, tests, Prospector, run

All commands below are run **from the project root** (the directory containing `pyproject.toml`) unless stated otherwise.

### Install dependencies (Poetry)

```bash
poetry install
```

### Run the application

```bash
poetry run python src/main.py
```

This is the intended way to start the **full program** via the Poetry environment.

---

### Run unit tests

Tests use the standard **`unittest`** module. Run all tests in the `tests` package:

```bash
poetry run python -m unittest discover -s tests -p "test_*.py" -v
```

---

### Prospector (linter)

Prospector is included in the project dependencies. A typical strict invocation:

```bash
poetry run prospector --strictness high -F
```

**Note on Prospector:** Changes required for **`prospector`** are intentionally **not** fully merged into `main`, because they could not be fully validated on hardware and can skew code and documentation. Branch **`prospector`** holds a complete, lint-clean version.

---

## Sphinx documentation (API / technical docs)

| What | Where |
|------|--------|
| **Source files** | **`sphinx/`** (`index.rst`, module `.rst` files, `conf.py`) |
| **Built HTML** | After building: **`sphinx/_build/html/`** — open **`index.html`** in your browser |

Sphinx and the HTML theme (this project uses **sphinxawesome**) are in the Poetry **`docs`** group. From the repository root, install that group once if needed:

```bash
poetry install --with docs
```

**Build the documentation (Poetry):**

```bash
poetry run make -C sphinx html
```

The generated pages are under **`sphinx/_build/html`**; open **`index.html`** in a browser.

Without `make`, using `sphinx-build` directly (also via Poetry so the theme resolves):

```bash
poetry run sphinx-build -M html sphinx sphinx/_build
```

Output: static HTML under `sphinx/_build/html/`.



