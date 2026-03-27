# Benutzerhandbuch

---

## 1. Wofür ist das System gedacht?

Das System dient der **Markierung von Venen am Unterarm oder Handrücken** mithilfe von **zwei Kameras** (eine
für sichtbares Licht / RGB, eine für Nahinfrarot / NIR) und einem **Projektor** (Beamer).

Aus den Kamerabildern wird eine **Venenmaske** berechnet und auf die **Projektionsfläche** gelegt, sodass Venenverläufe
dort angezeigt werden können — vorausgesetzt, die räumliche **Kalibrierung** zwischen Projektor und Kameras ist korrekt
eingestellt (**Bildregistrierung**) und ein **Leerbild** ohne Hand wurde einmal aufgenommen (**System initialisieren**).

**Das System ersetzt keine fachliche Beurteilung** und ist kein Ersatz für die klinische oder medizinische Diagnostik.
Es dient lediglich als Hilfestellung für die Venenerkennung, und ist zur Unterstützung des medizinischen Fachpersonals
designt.

---

## 2. Häufige Gründe für Fehlerkennungen

**Starke Behaarung** am Unterarm kann die Bildauswertung beeinträchtigen:

- Es kann zu schlechterer Venenerkennung kommen, da die Venen von den Haaren verdeckt werden.
- Es können Fehlerkennungen auftreten, wobei Haare oder Schatten als Venen markiert werden.

Die Software versucht, Haare in zu berücksichtigen, aus technischen Gründen kann jedoch keine Verwechslung von Haaren
und Venen ausgeschlossen werden.
Wir empfehlen daher das Gerät bzw. diese Anwendung nur bei keiner bis mäßiger Körperbehaarung im Messbereich
einzusetzen. Insbesondere bei starker, dunkler Körperbehaarung wird die Venenerkennung inakkurat.

**Schlechte Beleuchtung und Kameraeinstellungen** beeinträchtigen die Auswertung. Insbesondere:

- Schatten beeinträchtigen die Erkennung der Hand / des Unterarms und können fälschlicherweise als Venen erkannt werden.
- Überbelichtung insbesondere der Infrarotkamera führt dazu, dass keine Strukturen erkannt werden können.
- Unscharfe Bilder beider Kameras verschlechtern das Ergebnis.

Das System nutzt den Projektor (Beamer) als Lichtquelle für die RGB-Kamera und eine Infrarotlampe für die
Infrarotkamera. Sollten dennoch die Vorschaubilder (zu sehen links in der Benutzeroberfläche) zu dunkel oder zu hell
sein empfehlen wir, die Blendeneinstellung der entsprechenden Kamera zu justieren (oberes Verstellrad an der jeweiligen
Kamera), bis die Hand / der Unterarm in beiden Bildern klar erkennbar ist.
Sollte eines der Bilder unscharf sein, können Sie die Kameras mit dem unteren Verstellrad fokussieren. Die Hand /
der Unterarm sollten scharf abgebildet werden.

**Sehnen und Hautfalten** werden häufig fälschlicherweise als Venen erkannt, da das System nach länglichen,
zusammenhängenden Strukturen sucht. Dementsprechend ist insbesondere im Bereich des Handgelenks vorsicht geboten.

---

## 3. Hardware Informationen

### 3.1 Lieferumfang:

| Komponente                    | Beschreibung                                                                                           |
|-------------------------------|--------------------------------------------------------------------------------------------------------|
| **RGB-Kamera**                | Liefert Bilder im Bereich des Sichtbaren Lichts als Rot-, Grün-, und Blauwerte (RGB)                   |
| **Infrarotkamera**            | Liefert Bilder im Nahinfrarotbereich (NIR)                                                             |
| **Beamer**                    | Projiziert die erkannten Venen auf die Hand / den Unterarm                                             |
| **Infrarotlampe**             | Beleuchtet die Zielregion im Infrarotbereich (nicht für den Menschen sichtbar)                         |
| **Halterung Modell "Wålter"** | Grün, Plastik, mit dazugehörigen Schrauben; zur Montur der Kameras, des Beamers, und der Infrarotlampe |
| **Metallrahmen**              | Zur Montur der Halterung                                                                               |

### 3.2 Erforderliche Hardware:

| Komponente                             | Beschreibung                                                                                                    |
|----------------------------------------|-----------------------------------------------------------------------------------------------------------------|
| **Rechner mit Windows Betriebssystem** | Die mitgelieferte Software unterstützt nur Windows Betriebssysteme und funktioniert nicht auf anderen Computern |
| **2 USB 3.0-Anschlüsse**               | Die Kameras benötigen stabile und schnelle USB Verbindungen, idealerweise USB 3.0 (blaue USB-Anschlüsse)        |

### Für Hardware Setup, Installation und Start der Software siehe Installationsanleitung.

---

## 4. Programmstart und typische Fehlermeldungen

### 4.1 Zwei Kameras erforderlich

Beim Start prüft die Software, ob genau zwei Kameras gefunden werden. Wenn weniger angeschlossen sind, erscheint
eine Fehlermeldung (sinngemäß: *Es werden zwei Kameras benötigt*) und das Programm beendet sich.

**Was tun:** Zweite Kamera anschließen, Treiber/SDK prüfen, ggf. andere USB-Ports Anschlüsse benutzen,
dann erneut starten.

### 4.2 Kamera-Initialisierung schlägt fehl

Wenn die Kameras nicht geöffnet werden können, erscheint ein Hinweis zur IDS-Kamera / CamManager.

**Was tun:** Andere USB-Anschlüsse, Kabel, IDS-Konfiguration; sicherstellen, dass keine andere Software die Kameras
blockiert.

### 4.3 Kein Live-Bild

Die Anwendung startet den Livestream der Kameras automatisch nach dem Öffnen. Kurz warten, bis in der GUI Bilder
erscheinen.

Falls eine Meldung *„Kein Bild verfügbar. Bitte Live starten und kurz warten.“* erscheint: kurz warten und den Ablauf
wiederholen; bei anhaltenden Problemen Kameras und Verbindung prüfen.

---

## 5. Die Benutzeroberfläche in wenigen Worten

### 5.1 Drei Live Videos

| Bildtitel                       | Bedeutung für Sie                                                                                                                                                                                                                            |
|---------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Farbbild**                    | Normales Farbbild der ersten Kamera — dient u.a. zur Hand-Erkennung gegenüber dem gespeicherten Leerbild. Live Vorschau für Sie zum überprüfen der Kamerafunktion- und Einstellung                                                           |
| **Infrarotbild**                | Rohbild der Nahinfrarotkamera. Die Venen sind auf diesem Bild für Sie klar erkennbar. Sie können sich an dem Infrarotbild orientieren, um die Venen des Patienten zu finden, falls die Venenerkennung keine ausreichenden Ergebnisse liefert |
| **Berechnete Venendarstellung** | Ergebnis der Venenerkennung. Grundlegendes Bild wird in der Weiß-Phase der Projektion aufgenommen.                                                                                                                                           |

### 5.2 Wichtige Schaltflächen

Im oberen Bereich des Fensters befinden sich folgende Schaltflächen zur Bedienung der Anwendung:

- **„Projektion ausrichten“**  
  Richtet Projektor und Kameras räumlich aufeinander aus. Muss vor der ersten Nutzung und nach Änderung von Aufbau
  oder Zoom durchgeführt werden.

- **„Kameras initialisieren“** (erscheint erst, wenn eine Bildregistrierung vorliegt)  
  Startet einen Countdown von drei Sekunden auf dem Projektor-Fenster. In dieser Zeit muss der Projektionsbereich frei
  sein. Anschließend wird ein Leerbild (Hintergrund) aufgenommen, dieses dient als Grundlage für die Erkennung der
  Hand / des Unterarms.

- **„Kameras erneut initialisieren“**  
  Erscheint, wenn bereits ein Hintergrund gespeichert ist. Immer, wenn sich der Hintergrund oder die Beleuchtung
  geändert hat, sollten Sie die Kamera Initialisierung wiederholen.

- **„Venenprojektion aus“**  
  Schaltet die Projektion der Venen über den Beamer aus. Wir empfehlen, die Projektion abzuschalten, falls die
  Venenerkennung bei Ihrem Patienten keine hilfreichen Ergebnisse liefert. In diesem Fall können sie die Beleuchtung und
  das Live-Infrarotbild nutzen, um das Finden der Venen zu erleichtern. Ein erneutes betätigen der Schaltfläche schaltet
  die Venenprojektion wieder an.

### 5.3 Statuszeile

Die Statuszeile befindet sich unter den Schaltflächen und hilft Ihnen bei der Bedienung des Programms, indem der nächste
erforderliche Schritt angezeigt wird, z.B.:

- Bildregistrierung erforderlich …
- System initialisieren … Countdown auf dem Projektor …

### 5.4 Projektor-Hinweise

Vor Abschluss der Einrichtung kann der Projektor große Texte zeigen, z. B.:

- **„BILDREGISTRIERUNG ERFORDERLICH“**
- **„SYSTEM INITIALISIEREN“** mit dem Zusatz, den Bereich freizuhalten

Folgen Sie den Anweisungen auf dem Projektor.

---

## 6. Standardbetrieb (Schritt für Schritt)

1. **Hardware Aufbauen und Einschalten**  
   Sicherstellen, dass Kameras, Infrarotlicht und Projektor korrekt montiert, angeschlossen und eingeschaltet sind.
   Siehe Installationsanleitung für detaillierte Anleitung.

2. **Bei Programmstart**  
   Warten Sie, bis beide Live-Vorschauen Bilder zeigen. Bei einer dunklen Unterlage kann das Farbbild schwarz wirken,
   das Infrarotbild wird bei den meisten Unterlagen grau erscheinen.

3. **Beamer Prüfen**  
   Der Beamer sollte einen beim Start Einrichtungshinweise anzeigen. Folgen Sie den Anweisungen des Beamers.

4. **Projektion Ausrichten**
   Folgen Sie den Anweisungen auf dem Bildschirm:
    - Sie werden aufgefordert, das Kalibrierblatt auf die Fläche zu legen. Die Bildregistrierung erfolgt mithilfe eines
      schwarzen Musters, welches am besten auf einem weißen Hintergrund erkennbar ist. Daher sollte für diesen Schritt
      die Projektionsfläche von einem weißen Blatt Paper bedeckt werden. Beachten Sie außerdem, dass der Beamer für eine
      bestimmte Höhe eingestellt wird. Benutzen Sie zur Kalibrierung am besten eine Unterlage, die möglichst genau der
      Dicke des Unterarms / der Hand entspricht.
    - Mit **OK** bestätigen Sie, dass die Kalibrierunterlage in position ist. Warten Sie ab, bis das Program eine
      weitere Rückmeldung gibt.
    - Es erscheint eine Meldung mit Anzahl gemeinsamer Punkte und Fehlergrößen (RMS) in Pixeln — bei sehr schlechten
      Werten Registrierung wiederholen.

5. **„Kameras initialisieren“**
    - Erfassten Bereich freiräumen und Initialisierung starten
    - 3 Sekunden Countdown abwarten, danach erfolgt die Hintergrundaufnahme. Dafür wird kurz ganzflächig weiß
      projiziert, um die bestmögliche Beleuchtung für die Aufnahme zu erzielen. Sie brauchen nichts weiter tun, der
      Prozess ist vollkommen automatisch.

6. **Normalbetrieb**  
   Hand in den Aufnahmebereich legen: Die Software nutzt die Differenz zum zuvor aufgenommen Bild des Hintergrunds für
   die **Handmaske** und berechnet
   die **Venenmaske** für die Projektion aus Bildern der Infrarotkamera. Dafür wird zyklisch kurz ganzflächig weiß
   projiziert. Die Venenprojektion wird dann berechnet und nach dem nächsten Weißflash angezeigt. Da die Berechnung
   nicht augenblicklich erfolgen kann, bitten Sie ihren Patienten darum, stillzuhalten, um die besten Ergebnisse zu
   erziehlen.

7. **Neu einrichten, wenn nötig**
   Sollten sie den Aufbau oder den Objektivzoom oder die Unterlage geändert haben, ist eine erneute Ausrichtung der
   Projektion nötig. Die Kameras sollten jedes Mal, wenn sich die Unterlage oder Beleuchtung geändert hat, erneut
   initialisiert werden. Dieser Prozess ist schnell und einfach durchgeführt.

---

## 7. Tipps zur Verbesserung des Ergebnisses

- Benutzen Sie eine nicht-spiegelnde und möglichst dunkle Unterlage für die Projektionsfläche. Reflexionen können die
  Bilder beeinträchtigen.
- Die Venenerkennung wurde in einem Raum optimiert, in dem der Beamer die Hauptlichtquelle in der Projektionsfläche war.
  Zu helle Beleuchtung, insbesondere direktes, farbiges Licht, kann die Ergebnisse verschlechtern.
- Achten Sie darauf, dass die Halterung auf einer ebenen Fläche steht und weder verrutschen noch wackeln kann.
- Die Infrarotkamera macht Venen fürs bloße Auge besser sichtbar. Abgesehen von der Venenprojektion können Sie sich and
  dem Livebild der Infrarotkamera orientieren, um die Venen des Patienten zu finden.
