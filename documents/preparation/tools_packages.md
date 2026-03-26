# Tools & Pakete Concept Hack - Venenvisualisierung

## Pakete (Python)

| Paket                | Zweck                                                                 |
| -------------------- | --------------------------------------------------------------------- |
| `opencv-python`      | Bildmanipulation: Transformation, Crop, Overlay, bilaterale Filterung |
| `scikit-image`       | Bildfilterung: CLAHE, Frangi-Filter, Threshold-basiertes Masking      |
| `scipy`              | Wissenschaftliche Algorithmen, Signalverarbeitung                     |
| `numpy`              | Array-Operationen, Matrizenrechnung (Transformationsmatrizen)         |
| `PyQt5`              | GUI: Live-Vorschau, Kalibrierungs-Workflow, Projector-Fenster         |
| `ids-peak` / IDS SDK | Kameratreiber für IDS UI-3060CP-C-HQ (RGB) und UI-3370CP-NIR-GL (NIR) |
| `unittest`           | Unit Testing (stdlib)                                                 |

---

## Tools

| Tool         | Zweck                                                  |
| ------------ | ------------------------------------------------------ |
| `Poetry`     | Paketmanagement und Abhängigkeitsverwaltung            |
| `Prospector` | Statische Code-Analyse / Linting (`--strictness high`) |
| `Sphinx`     | Automatische Code-Dokumentation                        |
| `GitLab`     | Versionierung, CI/CD-Pipeline                          |

---

## Dev-Workflow Befehle

```bash
# Abhängigkeiten installieren
poetry install

# Linter ausführen (muss fehlerfrei sein)
prospector --strictness high -F

# Tests ausführen
python -m pytest

# Dokumentation bauen
sphinx-build sphinx/source sphinx/build
```
