# Concept Hack: System zur Livevisualisierung von Venen

In diesem Dokument wird das Konzept zur Entwicklung eines Systems zur Livevisualisierung von Venen am Unterarm bzw. der Hand beschrieben.

---

## Zielsetzung
Entwicklung eines Systems zur Detektion und grafischen Projektion von Venenverläufen in Echtzeit.

### Geforderter Funktionsumfang
*   **Videoaufnahme:** Erfassung des Unterarms mittels RGB + NIR Kamerasystem:
    *   **RGB:** IDS `UI-3060CP-C-HQ` Rev.1.2 ($1936 \times 1216$ px)
    *   **NIR:** IDS `UI-3370CP-NIR-GL` Rev.2 ($2048 \times 2048$ px)
*   **Live-Vorschau:** Echtzeit-Monitor zur Kontrolle der Aufnahme.
*   **Lokalisation:** Identifikation der Venen im Live-Videostream.
*   **Overlay:** Grafische Darstellung der Venen über dem Originalvideo.
*   **Projektion:** Mapping und Projektion der lokalisierten Venen direkt auf den Unterarm.

---

## Anforderungen

### Funktionale Anforderungen
*   Anzeige eines synchronisierten Live RGB- und NIR-Videos.
*   Erfassung von Hand/Unterarm mit beiden Kamerasystemen.
*   Detektion der Venenpositionen im Videomaterial.
*   Projektion der Venenverläufe lagerichtig auf die Haut des Probanden.
*   Räumliche und zeitliche Synchronisation der NIR- und RGB-Datenströme.
*   Anpassbarkeit der Kameraparameter (`Crop`, `Belichtung`, `FPS`).

### Nicht-Funktionale Anforderungen
*   **Performance:** Live-Video und Venenerkennung mit mindestens $10 \text{ fps}$.
*   **Robustheit:** Unabhängigkeit von Hauttyp und Hautzustand.

### Nice to have
*   Automatische Kalibrierung des Systems.

---

## Tooling und Workflow

### Software-Stack
*   **Programmiersprache:** Python
*   **Paketmanagement:** `Poetry`
*   **Testing:** `unittest` Paket
*   **Qualitätssicherung:** `Prospector` (Strictness: high)
*   **Dokumentation:** `Sphinx`
*   **Versionierung:** Gitlab

### Design und Modellierung
*   **Diagramme:** UMLet oder Draw.io (Komponenten- und Sequenzdiagramme)

---

## Projektphasen

### Pre-Sprint / Planung
*   Erstellung Sprintplan (PDF)
*   Liste der benötigten Tools/Pakete finalisieren
*   Erstellung der Architekturdiagramme (Komponenten und Sequenz)

### Intra-Sprint / Entwicklung
*   Schreiben und Dokumentieren von Unit Tests
*   Täglicher Release zum End-of-Day (EOD)
*   **Post-Requirement:** Prospector muss fehlerfrei laufen (`prospector --strictness high -F`)

### Post-Sprint / Abschluss
*   Erstellung der Sphinx Dokumentation
*   Finalisierung des User Guides

---

## Nächste Schritte und Deadline
**Deadline für PDF-Dokumentation: 19.03. Mitternacht**

1.  **Software Architektur V1.0:** Erstellung der UML Diagramme.
2.  **Zeitplan:** Detaillierte Ressourcenallokation.
3.  **Präsentation vorbereiten:**
    *   Inhaltliche Vorstellung des Verfahrens.
    *   Vorstellung des Aufbaus und der Tools.
    *   Architektur-Review.

---

## Technische Implementierung (TODOs)

### Bildverarbeitung und Algorithmen
*   **Segmentierung:** Wie wird die Haut effizient vom Hintergrund getrennt?
    *  Hier kann man ggf. einfach initial ein Bild vom Hintergrund aufnehmen und überall wo sich viel ändert von Haut/dem Objekt ausgehen
*   **Venendetektion:** 
    *   Evaluierung von CV-Algorithmen (z.B. Adaptive Histogram Equalization).
    *   Prüfung: Ist eine Detektion ohne Machine Learning (ML) präzise genug?
    *   Frangi Filter für Hervorhebung tubularer Strutkuren und anschließend threshold based masking
*   **Korrektur:** Ausgleich des Parallaxenfehlers (Abstand der beiden Kameras).

### Projektion und Mapping
*   **Kalibrierung:** Bestimmung der Transformationsmatrizen (Welcher Kamerapixel entspricht welchem Beamerpixel?).
*   **Bildmanipulation:** Einsatz von `OpenCV` für Overlays und bilaterale Filterung.
*   **Synchronisation:** Ggf. Implementierung von Measurement- und Display-Zyklen, um Störungen des Sensors durch das Beamerlicht zu vermeiden.
*   **Anpassung:** Farbe der Projektion entsprechend optimieren.