Concept Hack Zeitplan

Zwischenstand 1:
- RGB und NIR Bilder aufeinanderlegen und auf gemeinsamen Bereich croppen
- Segmentierung: z.B. Hintergrund aufnehmen und Segmentierung abhängig von Änderung der Pixelwerte. ggf hier das RGB Bild nehmen
- Segmentation Overlay über NIR Bild anzeigen
- CI

Zwischenstand 2
- Preprocessing (CLAHE, Gauss o.ä.)
- Live Preview of preprocessed NIR image
- Ggf. hier schon mit 3 anfangen

Zwischenstand 3:
- Venenerkennung
- Venen Overlay über NIR Bild
- Tests schreiben

Zwischenstand 4:
- Tool basteln, mit der die Transformationsmatrix bestimmt werden kann
    - Punkte anzeigen auf Beamer anzeigen und damit die Positionierung abgleichen
- Mapping Engine (Transformationsmatrix)
- Projector GUI Window
- Using the projector we project the vein overlay onto the sample surface

Module:
- GUI Module
    - Calibration Workflow (8)
    - Live Preview (2)
- Config Storage (File based)
- HW Abstraction
    - Camera Driver (fertig) (1)
    - Projector GUI Window (7)
- Image Processing Pipeline
    - Segmentation (4)
    - Crop/Synchronization (3)
    - Vein Detection (5)
- Mapping Engine (6)


Pakete:
- OpenCV für Bildmanipulation (Transformation, Crop)
- Scikit-image für Bild Filterung
- Scipy
- Numpy, weil numpy
- PyQt5 für GUI
- Ids sdk
- Unittest

Tools:
- Poetry
- Prospector
- Sphinx