# Lego Duplo Benchmark

Wie gut erkennen aktuelle LLMs Duplo-Steine auf Fotos, verglichen mit selbst trainierten Modellen? Und reichen synthetische Trainingsdaten dafür aus?

Entstanden in einer Projektgruppe an der Universität Bonn.

## Ergebnisse

Getestet auf 47 Bildern mit insgesamt 188 Duplo-Steinen:

| Modell | Korrekt | Falsch | Nicht erkannt |
|---|---:|---:|---:|
| ChatGPT 5.2 | 71,0 % | 22,5 % | 6,5 % |
| Gemini 3 | 69,7 % | 21,3 % | 9,0 % |
| **YOLO11: synthetische + reale Daten** | 68,1 % | 14,4 % | 17,5 % |
| Qwen 3 | 57,4 % | 23,9 % | 18,7 % |
| Claude Sonnet 4.6 | 56,9 % | 29,8 % | 13,3 % |
| Grok | 50,5 % | 41,5 % | 8,0 % |
| Mistral | 50,5 % | 36,7 % | 12,8 % |
| **YOLO11: nur reale Daten** | 44,1 % | 34,6 % | 21,3 % |
| **YOLO11: nur synthetische Daten** | 12,2 % | 36,7 % | 51,1 % |

Synthetische Daten allein reichen nicht aus. Zusammen mit nur 90 echten Fotos liegt das eigene Modell aber fast gleichauf mit den besten LLMs.

![Benchmark-Diagramm](data/duplo_benchmark2.png)

## Modelle

- **Objekterkennung (YOLO11s):** 24 Steintypen, trainiert mit 9.700 PyVista-Renderings und/oder 90 echten Fotos
- **Klassifikation (ResNet50):** ein Modell für den Steintyp (49 Klassen), eines für die Farbe (24 Klassen)

## App starten

Die App läuft nur unter Windows. Entwickelt mit Python 3.12.

```bash
git clone https://github.com/laurenzwen/lego-duplo-benchmark.git
cd lego-duplo-benchmark
pip install torch torchvision ultralytics opencv-python pillow numpy
python app.py
```

Modus wählen, dann über „Bild laden“ ein Foto öffnen, zum Beispiel aus `test_bilder/`:

- **YOLO:** zeigt die Ergebnisse der drei YOLO-Modelle nebeneinander
- **ResNet50:** bestimmt Typ und Farbe eines einzelnen Steins

## Aufbau

| Pfad | Inhalt |
|---|---|
| `app.py` | App mit grafischer Oberfläche |
| `model/` | YOLO-Modelle mit Trainingsverlauf: `model_obj_synthetic` (synthetisch), `model_obj_realreal3` (real), `model_obj_real3` (beides) |
| `model49_p.pth`, `model25_c.pth` | ResNet50-Modelle für Typ und Farbe |
| `data/obj_one_14.py`, `data/obj_two_14.py` | Skripte zum Erzeugen von Renderings (benötigen STL-Dateien, die nicht enthalten sind) |
| `data/promp.tex` | Prompt für die LLMs |
| `data/diagramm.py` | Erstellt das Benchmark-Diagramm |
| `test_bilder/` | Beispielbilder |
