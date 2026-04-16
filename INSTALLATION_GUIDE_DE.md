# Installationsanleitung

---

## 1. Hardware Setup

### 1.1 Lieferumfang

| Komponente                    | Beschreibung                                                                                           |
|-------------------------------|--------------------------------------------------------------------------------------------------------|
| **RGB-Kamera**                | Liefert Bilder im Bereich des Sichtbaren Lichts als Rot-, Grün-, und Blauwerte (RGB)                   |
| **Infrarotkamera**            | Liefert Bilder im Nahinfrarotbereich (NIR)                                                             |
| **Beamer**                    | Projiziert die erkannten Venen auf die Hand / den Unterarm                                             |
| **Infrarotlampe**             | Beleuchtet die Zielregion im Infrarotbereich (nicht für den Menschen sichtbar)                         |
| **Halterung Modell "Wålter"** | Grün, Plastik, mit dazugehörigen Schrauben; zur Montur der Kameras, des Beamers, und der Infrarotlampe |
| **Metallrahmen**              | Zur Montur der Halterung                                                                               |
| **Schrauben**                 | Zur Montur                                                                                             |

![Kameras und Beamer](save_dir/hardware_pictures/Walter%20bottom%20view%20annotated%202.png "Hardware Setup")

### 1.2 Erforderliche Hardware:

| Komponente                             | Beschreibung                                                                                                    |
|----------------------------------------|-----------------------------------------------------------------------------------------------------------------|
| **Rechner mit Windows Betriebssystem** | Die mitgelieferte Software unterstützt nur Windows Betriebssysteme und funktioniert nicht auf anderen Computern |
| **2 USB 3.0-Anschlüsse**               | Die Kameras benötigen stabile und schnelle USB Verbindungen, idealerweise USB 3.0 (blaue USB-Anschlüsse)        |

### 1.3 Aufbauanleitung

1. Setzen Sie den Beamer in die dafür vorgesehene Halterung wie oben abgebildet und fixieren Sie ihn mit den
   mitgelieferten Schrauben.
2. Setzen Sie die Infrarotkamera in die Halterung auf der Seite, wo sich die Lampe des Beamers befindet, ein und
   fixieren sie diese mit den dazugehörigen Schrauben.
3. Setzen Sie die RGB-Kamera in die Halterung auf der Seite, wo sich die Lüftung des Beamers befindet, ein und fixieren
   sie diese mit den dazugehörigen Schrauben.
4. Befestigen Sie die Infrarotlampe an dem verstellbaren Scharnier.
5. Schieben Sie die Halterung von Wålter seitlich in die Schiene des Metallrahmens ein.
6. Bauen Sie den Metallrahmen zusammen. Dieser besteht aus zwei Seitenteilen und einem Kopfteil mit Schiene.
7. Hängen Sie Wålter an die Halterung im Rahmen. Dafür einfach die trapezförmige Lücke auf der Unterseite von Wålter
   von oben auf die trapezförmige Halterung schieben und danach festschrauben.
8. Verkabeln Sie die Geräte:
    - Infrarotlampe: Anschluss an Steckdose
    - Kameras: Industrial Type Mikro-USB (Kamera) zu USB 3.0 (Ihr Computer), die Verbindung dient sowohl der
      Datenübertragung als auch der Stromversorgung. Damit die Verbindung möglichst stabil ist empfehlen wir, USB 3.0
      Anschlüsse zu verwenden und die Stecker an Kameraseite festzuschrauben.
    - Beamer: Anschluss an Steckdose, HDMI Kabel zu Ihrem Computer

![Kameras und Beamer](save_dir/hardware_pictures/Walter%20top%20view.png "Hardware Setup")
---

## 2. Installation und Start der Software

Dieses Produkt befindet sich noch in Entwicklung, deshalb existiert zu diesem Zeitpunkt keine ausführbare
Installationsdatei oder Software. In einer Python-Umgebung die Datei `main.py` im Ordner `src` ausführen. Auf dem
Rechner müssen die **IDS-SDK-Bibliotheken** erreichbar sein. Im Code sind dafür feste Pfade unter Windows
hinterlegt — bei abweichender Installation ggf. anpassen oder Umgebung wie vom Lieferanten dokumentiert einrichten.
