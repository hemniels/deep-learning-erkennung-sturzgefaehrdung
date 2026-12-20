# Deep Learning Methoden zur Analyse von Zeitreihendaten zur Vorhersage des Sturzrisikos älterer Personen

In diesem Repository findet sich der Code begeleitend zur Abschlussarbeit.
Das passende Paper ist als Report zugefügt. Die Notebooks sollten die requirements installieren, ansonsten liegt auch eine requirements.txt vor. Wichtig ist immer .dat und .hea zusammen in den gleichen Ordner zu legen (standard: data/raw)
Verwendung:
1. .hea und .dat Daten in den data/raw Ordner einfügen
    - Anmerkung: Wenn nur die Notebooks ausgeführt werden sollen finden sich bereits ein Standardmäßiger Tensor (torch: .pt file) und ein scaler.pkl File generiert mit dem Script aus Patient: CO001
2. anomaly_detection.ipynb und/oder forecstaing.ipynb notebook ausführen um modelle zu trainieren, falls nicht vorhanden oder direkt zu evaluieren. (hyperparamter sind im ordner models/configs)
    - Anmerkung: Beide Notebooks sind standardmäßig im Repository mit den Werten zu finden die im report angegeben sind bzgl. Trainings Runs.
3. inference.sh ausführbar machen mit chmod +x inference.sh
4. inferenz wird mit Patienten-Daten aus data/raw ausgeführt: ./inference <task> <model> (standard: anomaly, transformer)
5. output graph-plot und eine .tex tabelle für latex sind im ordner output/inference_results für jew. die durchsuchte datei