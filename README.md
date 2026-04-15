# ConceptHack „Development of Methods for Medical Data Analysis“ (WS 2025/26) — Vein Detection

Dieses Repository enthält das Ergebnis des einwöchigen Hackathons vom **22.–28.03.2026** in **Sion, CH** (ConceptHack)

**Team:** Marco Spengler und Eva Pohlen  


---

## Repository & Branches

| Branch | Zweck |
|--------|--------|
| **`main`** | **Empfohlene Version zum Ausführen** der Anwendung (stabiler Stand für den Betrieb). |
| **`prospector`** | Enthält alle Anpassungen für den Linter **Prospector**. Diese Änderungen würden die Performance beeinträchtigen und konnten nicht vollständig auf der Hardware getestet werden, daher liegen sie auf einem separaten Branch. |

Für normale Nutzung und Weiterentwicklung: **`main` auschecken**.

---

## Projektstruktur

| Bereich | Pfad / Hinweis |
|---------|----------------|
| **Einstiegspunkt der App** | `src/main.py` |
| **GUI & Anwendungslogik** | `src/camera_app.py`, Fenster/Projektor u. a. in `src/projector_window.py`, `src/projector_controller.py` |
| **Kamera & Verarbeitung** | `src/camera_worker.py`, `src/processing_pipeline.py`, `src/hand_segmentation.py`, `src/segmentation_worker.py` |
| **Kalibrierung** | `src/camera_calibration.py`, `src/projector_overlap_calibration.py` |
| **C++-Kamera-Schnittstelle** | `src/cam_wrapper.cpp`, geladenes Modul `src/mycam.pyd` |
| **Unit-Tests** | Ordner `tests/` (z. B. `tests/test_projector_overlap_calibration.py`) |
| **API-Dokumentation (Sphinx)** | Quellen unter `sphinx/` (RST-Dateien, `conf.py`, `Makefile`) |
| **Weitere Projektunterlagen** | `documents/` (Sprintpläne, Vorbereitung, o. Ä.) |
| **Benutzerhinweise (DE)** | `USER_GUIDE_DE.md`, `INSTALLATION_GUIDE_DE.md` |

---

## Voraussetzungen

- **Python** 3.11+ (siehe `pyproject.toml`)
- **[Poetry](https://python-poetry.org/)** zur Verwaltung der Abhängigkeiten und zum Starten der Anwendung
- Für **Kamera-Hardware**: IDS-SDK muss auf dem System erreichbar sein (Details siehe `INSTALLATION_GUIDE_DE.md`)

---

## Befehle: Installation, Tests, Prospector, Start

Alle folgenden Befehle werden **im Projektroot** (Ordner mit `pyproject.toml`) ausgeführt, sofern nicht anders angegeben.

### Abhängigkeiten installieren (Poetry)

```bash
poetry install
```

### Anwendung starten

```bash
poetry run python src/main.py
```

Das ist der vorgesehene Weg, das **gesamte Programm** über die Poetry-Umgebung zu starten.

---

### Unit-Tests ausführen

Die Tests nutzen das Standardmodul **`unittest`**. Alle Tests im Paket `tests` ausführen:

```bash
poetry run python -m unittest discover -s tests -p "test_*.py" -v
```



---

### Prospector (Linter)

Prospector ist in den Projektabhängigkeiten vorgesehen. Ein üblicher Aufruf mit strengen Einstellungen:

```bash
poetry run prospector --strictness high -F
```

**Hinweis zu Prospector:** Die für **`prospector`** nötigen Anpassungen sind absichtlich **nicht** vollständig in `main` gemerged, da sie nicht vollständig auf der Hardware getestet werden konnten und Code/Dokumentation ungünstig verzerren können. Auf dem Branch **`prospector`** befindet sich eine vollständige und funktionsfähige Version, die keine Linter Violations hat.

---

## Sphinx-Dokumentation (API / technische Doku)

| Was | Wo |
|-----|-----|
| **Quelldateien** | Verzeichnis **`sphinx/`** (`index.rst`, Modul-`.rst`-Dateien, `conf.py`) |
| **HTML-Build (Ausgabe)** | Nach dem Build: **`sphinx/_build/html/`** — dort **`index.html`** im Browser öffnen |

### Dokumentation bauen

Im Ordner **`sphinx/`** (Sphinx muss installiert sein, z. B. `pip install sphinx` in derselben Umgebung, falls noch nicht vorhanden):

```bash
cd sphinx
make html
```

Ohne `make`, mit `sphinx-build` direkt:

```bash
cd sphinx
sphinx-build -M html . _build
```

Ergebnis: statische HTML-Seiten unter `sphinx/_build/html/`.

---

## Kurzüberblick Architektur

Die Anwendung trennt grob: **GUI** (`camera_app` und zugehörige Fenster) ↔ **Worker** (Kamera, Segmentierung) ↔ **native Kamera-Schnittstelle** (`mycam.pyd`). Details zu einzelnen Modulen stehen in der Sphinx-Doku unter `sphinx/` und in den genannten Quelldateien unter `src/`.
