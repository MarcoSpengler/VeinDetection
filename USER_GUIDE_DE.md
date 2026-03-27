# Benutzerhandbuch


---

## 1. Wofür ist das System gedacht?

Das System dient der **Unterstützung bei der Sichtbarmachung von Venen am Unterarm** mithilfe von **zwei Kameras** (eine für sichtbares Licht / RGB, eine für Nahinfrarot / NIR) und einem **Projektor** (Beamer oder zweiter Bildschirm im Vollbild).

Aus den Kamerabildern wird eine **Venenmaske** berechnet und auf die **Projektionsfläche** gelegt, sodass Venenverläufe dort angezeigt werden können — vorausgesetzt, die räumliche **Zuordnung** zwischen Projektor und Kameras ist korrekt eingestellt (**Bildregistrierung**) und ein **Leerbild** ohne Hand wurde einmal aufgenommen (**System initialisieren**).

**Das System ersetzt keine fachliche Beurteilung** und ist kein Ersatz für die klinische oder medizinische Diagnostik. Es unterstützt nur die **optische Darstellung** unter den hier beschriebenen technischen Bedingungen.

---

## 2. Wichtige Einschränkung: Körperbehaarung

**Starke Behaarung** am Unterarm kann die Bildauswertung stark beeinträchtigen:

- Es kann zu **schlechterer Venenerkennung** kommen.
- Es können **Fehlerkennungen** auftreten (Strukturen, die wie feine Venen aussehen, obwohl es Haare oder Schatten sind).

Die Software versucht, Haare in der NIR-Verarbeitung teilweise zu berücksichtigen (z. B. über Parameter wie „Haar-Schl.“ in der internen Konfiguration), **vollständig zuverlässig ist das nicht**.

**Empfehlung:** Das Gerät bzw. diese Anwendung sollte nur bei **keiner bis mäßiger** Körperbehaarung am Messbereich eingesetzt werden. Bei starker Behaarung ist **kein fehlerfreier Betrieb** zu erwarten — ggf. Bereich vorsichtig **rasieren** (nur wenn das in Ihrem Anwendungsfall zulässig und sinnvoll ist).

---

## 3. Was Sie vorbereiten sollten

### 3.1 Hardware (überblick)

| Komponente | Rolle |
|------------|--------|
| **Zwei industrielle IDS-Kameras** | Eine liefert typischerweise **RGB**, die andere **NIR**-Bilder. Beide müssen vom Rechner erkannt werden. |
| **Rechner mit Windows** | Die mitgelieferte Software ist für die Anbindung der Kameras über das **IDS peak / Generic SDK** ausgelegt (siehe Installation auf dem Zielrechner). |
| **USB-Anschlüsse** | Beide Kameras brauchen stabile Verbindungen; bei Problemen anderen Port oder Hubs mit ausreichender Bandbreite prüfen. |
| **Projektor oder zweiter Monitor** | Zeigt die Venen-Overlay-Ausgabe im **Vollbild**. Sollte auf die **Projektionsfläche** (z. B. Unterarm-Auflage) ausgerichtet sein. |
| **Kalibrierobjekt für die Bildregistrierung** | Ein **ChArUco-Muster** (gedruckt oder als Bild), das laut Software-Anleitung auf die Projektionsfläche gelegt wird, wenn Sie **„Bildregistrierung“** ausführen. |

### 3.2 Software

- Anwendung starten über den vorgesehenen Weg auf Ihrem System (typisch: Python-Umgebung, Eintrag `main.py` unter `src/`).
- Auf dem Rechner müssen die **IDS-SDK-Bibliotheken** erreichbar sein (im Code sind dafür feste Pfade unter Windows hinterlegt — bei abweichender Installation ggf. anpassen oder Umgebung wie vom Lieferanten dokumentiert einrichten).

---

## 4. Programmstart und typische Fehlermeldungen

### 4.1 Zwei Kameras erforderlich

Beim Start prüft die Software, ob **genau zwei Kameras** gefunden werden. Wenn weniger angeschlossen sind, erscheint eine **Fehlermeldung** (sinngemäß: *Es werden zwei Kameras benötigt*) und das Programm beendet sich.

**Was tun:** Zweite Kamera anschließen, Treiber/SDK prüfen, ggf. andere USB-Ports testen, dann erneut starten.

### 4.2 Kamera-Initialisierung schlägt fehl

Wenn die Kameras nicht geöffnet werden können, erscheint ein Hinweis zur **IDS-Kamera** / **CamManager**.

**Was tun:** Andere USB-Anschlüsse, Kabel, IDS peak Konfiguration; sicherstellen, dass keine andere Software die Kameras blockiert.

### 4.3 Live-Bild

Die Anwendung startet den **Live-Stream** der Kameras automatisch nach dem Öffnen. Kurz warten, bis in der GUI Bilder erscheinen.

Falls eine Meldung **„Kein Bild verfügbar. Bitte Live starten und kurz warten.“** erscheint: kurz warten und den Ablauf wiederholen; bei anhaltenden Problemen Kameras und Verbindung prüfen.

---

## 5. Die Benutzeroberfläche in wenigen Worten

Fenstertitel: **„Kamera GUI“**.

### 5.1 Drei Bildvorschauen

| Bereich (Tooltips in der Software) | Bedeutung für Sie |
|------------------------------------|-------------------|
| **RGB (Cam 1)** | Normales Farbbild der ersten Kamera — dient u. a. zur **Hand-Erkennung** gegenüber dem gespeicherten Leerbild. |
| **NIR unverarbeitet (Cam 2)** | Rohbild der zweiten Kamera (Nahinfrarot), nach internem Zuschnitt. |
| **NIR verarbeitet** | Ergebnis der **Venenverarbeitung** (nicht als Dauer-Live, sondern nach Verarbeitungsschritten; Details im Code: Pipeline mit u. a. CLAHE, Frangi). |

### 5.2 Wichtige Schaltflächen (sichtbar)

- **„Bildregistrierung“**  
  Richtet Projektor und Kameras **räumlich aufeinander** aus (ChArUco). **Muss vor der ersten sinnvollen Nutzung** bzw. nach Änderung von Aufbau oder Zoom erfolgreich durchlaufen sein.

- **„System initialisieren“** (erscheint erst, wenn eine Bildregistrierung vorliegt)  
  Startet einen **Countdown (3 … 1)** auf dem **Projektor-Fenster**. In dieser Zeit muss der **Projektionsbereich frei von Hand und Störungen** sein. Anschließend wird ein **Leerbild** (Hintergrund) aufgenommen — Grundlage für die spätere Handsegmentierung.

- **„Handerkennung re-initialisieren“**  
  Erscheint, wenn bereits ein Hintergrund gespeichert ist. Gleiche Idee wie oben: **Bereich kurz freihalten**, dann erneut initialisieren (z. B. nach geändertem Licht oder Hintergrund).

- **„Projektor-Fenster“** (intern/automatisch gesteuert)  
  Blendet die Ausgabe für den Beamer/zweiten Bildschirm ein. Die Software schaltet das in der Regel passend mit; bei Problemen prüfen, ob der **richtige Bildschirm** in der Konfiguration gewählt ist (siehe Abschnitt 7).

### 5.3 Statuszeile

Die **Statuszeile** unter den Buttons erklärt den nächsten Schritt, z. B.:

- Bildregistrierung erforderlich …
- System initialisieren … Countdown auf dem Projektor …
- **Hintergrund: RGB+NIR**, wenn Leerbilder gespeichert sind.

### 5.4 Projektor-Hinweise (Vollbild)

Vor Abschluss der Einrichtung kann der Projektor große Texte zeigen, z. B.:

- **„BILDREGISTRIERUNG ERFORDERLICH“**
- **„SYSTEM INITIALISIEREN“** mit dem Zusatz, den Bereich freizuhalten (wie in der Hauptanwendung beschrieben).

Beim Countdown steht sinngemäß: **„Bereich freihalten, siehe Anwendung“**.

---

## 6. Empfohlener Ablauf (Schritt für Schritt)

1. **Aufbau**  
   Kameras und Projektor so montieren, dass der **Unterarm** im gemeinsamen Sichtfeld liegt und die Projektion auf die **gleiche Fläche** trifft wie die Kalibrierung.

2. **Programm starten**  
   Warten, bis **beide** Live-Vorschauen Bilder zeigen.

3. **Projektor prüfen**  
   Vollbild erscheint auf dem konfigurierten Monitor (Standard oft **zweiter Bildschirm**, Index in Konfigurationsdatei).

4. **„Bildregistrierung“**  
   - Dialog: Kalibrierobjekt **flach auf die Projektionsfläche legen**.  
   - Mit **OK** bestätigen; die Software wertet die zuletzt empfangenen Vollbilder aus.  
   - Bei Erfolg: Meldung mit Anzahl gemeinsamer Punkte und **Fehlergrößen (RMS)** in Pixeln — bei sehr schlechten Werten Registrierung wiederholen (Ausrichtung, Fokus, Belichtung).

5. **„System initialisieren“**  
   - **Keine Hand** im erfassten Bereich; gleichmäßiges Licht wie im späteren Betrieb.  
   - Countdown **3–2–1** auf dem Projektor abwarten.  
   - Danach läuft die **Hintergrundaufnahme** (kurz weiße Projektionsphase für stabile Bilder — automatisch).  
   - Status sollte **Hintergrund: RGB** und **NIR** anzeigen, wenn beide Kameras beteiligt sind.

6. **Normalbetrieb**  
   Hand in den Aufnahmebereich legen: Die Software nutzt die Differenz zum Leerbild für die **Handmaske** und berechnet die **Venenmaske** für die Projektion (zyklisch mit kurzer heller Projektionsphase — siehe Implementierung `ProjectorController`).

7. **Neu einrichten, wenn nötig**  
   - Aufbau, Objektivzoom oder Tisch gewechselt → erneut **Bildregistrierung**.  
   - Hintergrund (Wand, Licht, Unterlage) stark geändert → **Handerkennung re-initialisieren** / **System initialisieren**.

---

## 7. Konfiguration (kurz, für Betreuer oder IT)

Die meisten Endnutzerinnen und Endnutzer müssen hier nichts ändern. Für den Betrieb sind u. a. relevant:

- **Datei:** `camera_gui.json` im **Projektstamm** (neben `src/`), siehe Modul `gui_persistent_config.py`.
- **`projector_screen_index`:** Welcher Monitor (0-basiert) das **Projektor-Fenster** im Vollbild erhält.
- **`overlap_homographies`:** Ergebnis der Bildregistrierung (wird bei erfolgreicher ChArUco-Kalibrierung mit abgespeichert).
- **Kameraparameter** (`cam1`, `cam2`): z. B. Belichtungszeit, FPS, Verdrehung — an Hardware und Licht anpassen.

Einige Feinregler (Aufnahmeformat, Hand-Overlay, Schwellwerte, NIR-Pipeline) sind in der Standardoberfläche **ausgeblendet**, bleiben aber in der Konfiguration und im Code wirksam — Anpassungen nur mit Fachkenntnis.

---

## 8. Datenablage

Aufgenommene Rohdaten können (je nach aktivierter Aufnahmefunktion im Worker) unter **`save_dir/cam1`** und **`save_dir/cam2`** im Arbeitsverzeichnis landen. Speicherplatz und Datenschutz bei Bedarf beachten.

---

## 9. Offene Punkte für die nächste Ausbaustufe dieses Handbuchs

- [ ] Exakte Produktbezeichnungen der Kameras und des Projektors aus dem Lieferumfang eintragen.
- [ ] Fotos: korrekter Aufbau, Lage des ChArUco-Musters, Sicht auf GUI und Projektor.
- [ ] Schritt-für-Schritt-Video oder Checkliste zum Ausdrucken.
- [ ] Support-Kontakt und Garantiehinweise.
- [ ] Klarstellung, ob und wie **Aufnahme (Recording)** in Ihrer ausgelieferten Version für Anwender sichtbar geschaltet ist (im Referenzcode sind Teile der UI absichtlich verborgen).

---

*Stand Entwurf, abgeleitet aus der Referenzimplementierung (`src/main.py`, `src/camera_app.py`, `src/initialization_controller.py`, `src/projector_controller.py`, `src/gui_persistent_config.py`).*
