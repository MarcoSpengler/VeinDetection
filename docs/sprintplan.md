# Sprintplan – Concept Hack: Venenvisualisierung

## Sprint-Tag 1 – Bildaufnahme & Segmentierung (Mo 23.03.2026)

**Ziel (Zwischenstand 1):** RGB- und NIR-Bilder synchronisieren, Hintergrund segmentieren, Overlay anzeigen.

| #   | Aufgabe                                                                         |
| --- | ------------------------------------------------------------------------------- |
| 1   | CI-Pipeline aufsetzen (Prospector, unittest), Projektstruktur mit Poetry        |
| 2   | RGB- und NIR-Bilder aufeinanderlegen, gemeinsamen Bereich berechnen und croppen |
| 3   | Hintergrundsegmentierung: Referenzbild aufnehmen, Pixeldifferenz als Maske      |
| 4   | Segmentierungs-Overlay über NIR-Bild rendern und in GUI anzeigen                |

---

## Sprint-Tag 2 – Preprocessing & Live-Vorschau (Di 24.03.2026)

**Ziel (Zwischenstand 2):** Vorverarbeitungs-Pipeline aufbauen, Live-Vorschau des verarbeiteten NIR-Bildes.

| #   | Aufgabe                                                                    |
| --- | -------------------------------------------------------------------------- |
| 1   | CLAHE-Vorverarbeitung implementieren (scikit-image / OpenCV)               |
| 2   | Gauss-Filter und weitere Vorverarbeitungsschritte (Rauschreduktion)        |
| 3   | Live-Vorschau des vorverarbeiteten NIR-Bildes in GUI integrieren           |
| 4   | Kameraparameter (Belichtung, FPS, Crop) über Config-Datei anpassbar machen |

---

## Sprint-Tag 3 – Venenerkennung (Mi 25.03.2026)

**Ziel (Zwischenstand 3):** Venen im NIR-Bild detektieren, Overlay erzeugen, Testsuite ausbauen.

| #   | Aufgabe                                              |
| --- | ---------------------------------------------------- |
| 1   | Frangi-Filter für tubuläre Strukturen implementieren |
| 2   | Threshold-basiertes Masking nach Frangi-Filter       |
| 3   | Venen-Overlay über NIR-Bild in Echtzeit rendern      |
| 4   | Unit Tests für Image Processing Pipeline schreiben   |

---

## Sprint-Tag 4 – Kalibrierung & Projektion (Do 26.03.2026)

**Ziel (Zwischenstand 4):** Kalibrierungstool, Mapping Engine und Beamer-Projektion fertigstellen.

| #   | Aufgabe                                                                        |
| --- | ------------------------------------------------------------------------------ |
| 1   | Kalibrierungstool: Referenzpunkte auf Beamer anzeigen, manuelle Positionierung |
| 2   | Transformationsmatrix berechnen (Kamera → Beamer-Pixel-Mapping)                |
| 3   | Mapping Engine implementieren, Mapping auf Overlay anwenden                    |
| 4   | Projector-GUI-Fenster aufbauen, Venen-Overlay auf Oberfläche projizieren       |

---

## Sprint-Tag 5 – Testing & Nice-to-haves (Fr 27.03.2026)

| #   | Aufgabe                                                             |
| --- | ------------------------------------------------------------------- |
| 1   | End-to-End-Tests über die gesamte Pipeline                          |
| 2   | Linter-Check: `prospector --strictness high -F`                     |
| 3   | Sphinx-Dokumentation aktualisieren                                  |
| 4   | EOD-Release taggen (Git)                                            |
| 5   | **Nice-to-have:** Automatische Kalibrierung des Systems             |
| 6   | **Nice-to-have:** Parallaxen-Korrektur (Abstand der beiden Kameras) |
