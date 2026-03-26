## Sprint-Tag 1 – Bildaufnahme & Segmentierung (Mo 23.03.2026)

**Ziel (Zwischenstand 1):** RGB- und NIR-Bilder synchronisieren, Hintergrund segmentieren, Overlay anzeigen.

| #   | Aufgabe                                                                            |
| --- | ---------------------------------------------------------------------------------- |
| 1   | Projektstruktur mit Poetry * (Eva)                                                 |
| 2   | Hardware montieren, reinigen, und adjustieren (Marco + Eva)                        |
| 3   | RGB- und NIR-Bilder auf gemeinsamen Bereich croppen (Eva)                          |
| 4   | Hintergrundsegmentierung: Referenzbild aufnehmen, Pixeldifferenz als Maske (Marco) |
| 5   | Segmentierungs-Overlay über NIR-Bild rendern und in GUI anzeigen (Marco)           |

* toml File existiert und ist ausführbar, Poetry meldet zurück das alle Packages installiert wurden, aber keine Installation hat stattgefunden
---

## Sprint-Tag 2 – Preprocessing & Live-Vorschau (Di 24.03.2026)

**Ziel (Zwischenstand 2):** Vorverarbeitungs-Pipeline aufbauen, Live-Vorschau des verarbeiteten NIR-Bildes, persistente Einstellungen, Bildregistrierung.

| #   | Aufgabe                                                                            |
| --- | ---------------------------------------------------------------------------------- |
| 1   | Überflüssige Maskenberrechnung und GUI Elemente entfernen (Marco)                  |
| 2   | CLAHE-Vorverarbeitung implementieren (scikit-image / OpenCV) (Eva)                 |
| 3   | Gauss-Filter und weitere Vorverarbeitungsschritte (Rauschreduktion) (Eva)          |
| 4   | Live-Vorschau des vorverarbeiteten NIR-Bildes in GUI integrieren (Marco)           |
| 5   | Kameraparameter (Belichtung, FPS, Crop) über Config-Datei anpassbar machen (Marco) |
| 6   | Maske auf NIR Bild applied und pre-processing Pipeline aufgesetzt (Eva)            |
| 7   | Bildregistrierung (nur Crop mithilfe von ChArUco Pattern) (Marco)                  |

---

## Sprint-Tag 3 – Venenerkennung (Mi 25.03.2026)

**Ziel (Zwischenstand 3):** Venen im NIR-Bild detektieren, Overlay erzeugen, Testsuite aufsetzen.

| #   | Aufgabe                                                    |
| --- | ---------------------------------------------------------- |
| 1   | Frangi-Filter für tubuläre Strukturen implementieren (Eva) |
| 2   | Threshold-basiertes Masking nach Frangi-Filter (Eva)       |
| 3   | Venen-Overlay über NIR-Bild in Echtzeit rendern (Marco)    |
| 5   | Haarerkennung und Unterdrückung (Marco)                    |

---

## Sprint-Tag 4 – Kalibrierung & Projektion (Do 26.03.2026)

**Ziel (Zwischenstand 4):** Venendetektions- und Preprocessing Pipeline optimieren, Mapping Engine und Beamer-Projektion fertigstellen.

| #   | Aufgabe                                                      |
| --- | ------------------------------------------------------------ |
| 1   | Bildregistrierung für Projektorbild (Marco)                  |
| 2   | Optimierung der Preprocessing und Processing Pipelines (Eva) |
| 3   | Venen-Overlay auf Oberfläche projizieren (Marco)             |

---

## Sprint-Tag 5 – Testing & Nice-to-haves (Fr 27.03.2026)

| #   | Aufgabe                                                           |
| --- | ----------------------------------------------------------------- |
| 1   | End-to-End-Tests über die gesamte Pipeline (Eva, Marco)           |
| 2   | Linter-Check: `prospector --strictness high -F` (Eva)             |
| 3   | Sphinx-Dokumentation aktualisieren (Marco)                        |
| 4   | EOD-Release taggen (Git) (Eva)                                    |
| 5   | **Nice-to-have:** Mittellinie der Venen berechnen und projizieren |
