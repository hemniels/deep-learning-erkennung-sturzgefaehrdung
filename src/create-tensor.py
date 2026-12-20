import os
import glob
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
import joblib
import wfdb
import argparse

def load_raw_data(data_dir, percentage=1.0):
    """
    Lädt alle WFDB-Aufnahmen und schneidet sie auf den angegebenen Prozentsatz zu.
    """
    all_recordings = []
    hea_files = glob.glob(os.path.join(data_dir, "*.hea"))
    
    if not hea_files:
        raise FileNotFoundError(f"Keine .hea Dateien in {data_dir} gefunden.")
        
    print(f"Lade {len(hea_files)} Aufnahmen (Nutze {percentage*100:.1f}% der Daten)...")
    
    for hea_file in hea_files:
        record_name = os.path.splitext(hea_file)[0]
        
        try:
            signals, fields = wfdb.rdsamp(record_name)

            num_samples = int(len(signals) * percentage)
            signals = signals[:num_samples]
            
            if np.isnan(signals).any():
                import pandas as pd
                df = pd.DataFrame(signals)
                df = df.fillna(method='ffill').fillna(method='bfill').fillna(0)
                signals = df.values
                
            all_recordings.append(signals)
            
        except Exception as e:
            print(f"Fehler beim Laden von {record_name}: {e}")
            
    return all_recordings

def create_sequences(data, seq_length, stride):
    """
    Erstellt Sliding Windows ohne hohen RAM-Verbrauch durch Pre-Allokation.         
    1. Berechne exakt, wie viele Sequenzen wir am Ende haben werden
    2. Reserviere den Speicherplatz EINMAL im Voraus (float32 spart 50% RAM gegenüber float64)   
    3. Fülle das Array Sequenz für Sequenz (keine temporären Listen!)
    """
    num_features = data[0].shape[1]

    total_sequences = 0
    for recording in data:
        if len(recording) >= seq_length:
            total_sequences += (len(recording) - seq_length) // stride + 1
            
    if total_sequences == 0:
        raise ValueError("Aufnahmen sind kürzer als seq_length!")
        
    print(f"Erstelle {total_sequences} Sequenzen")

    sequences_np = np.empty((total_sequences, seq_length, num_features), dtype=np.float32)

    idx = 0
    for recording in data:
        if len(recording) < seq_length:
            continue

        num_seqs_rec = (len(recording) - seq_length) // stride + 1 # Erstelle die Indizes für das Sliding Window der Aufnahme
        
        for i in range(num_seqs_rec):
            start = i * stride
            end = start + seq_length
            sequences_np[idx] = recording[start:end]
            idx += 1
            
    return sequences_np

def preprocess_and_save_tensor(data_dir, output_dir, seq_length, stride, percentage):
    """     
    1. Rohdaten laden (nur der gewählte Prozentsatz) 
    2. Globaler Fit des Scalers             
    3. Transformation durchführen (in-place, um RAM zu sparen)
    4. Speichereffiziente Sequenz-Erstellung
    5. In PyTorch Tensor umwandeln (teilt den Speicher mit Numpy, keine Kopie!)
    6. Tensor speichern
    """
    os.makedirs(output_dir, exist_ok=True)

    raw_recordings = load_raw_data(data_dir, percentage)
    num_features = raw_recordings[0].shape[1]
    print(f"Gefundene Features (Kanäle) pro Timestep: {num_features}")

    print("Fitting Scaler...")
    scaler = StandardScaler()
    combined_data = np.concatenate(raw_recordings, axis=0)
    scaler.fit(combined_data)
    

    scaler_path = os.path.join(output_dir, "scaler.pkl") # Scaler speichern
    joblib.dump(scaler, scaler_path)
    print(f"Scaler gespeichert unter: {scaler_path}")

    scaled_recordings = []
    for rec in raw_recordings:

        scaled_rec = scaler.transform(rec).astype(np.float32) 
        scaled_recordings.append(scaled_rec)
        
    del combined_data  # Speicher freigeben

    sequences_np = create_sequences(scaled_recordings, seq_length, stride)
    print(f"Form des Numpy Arrays: {sequences_np.shape}") 

    tensor_data = torch.from_numpy(sequences_np)
    print(f"Form des Torch Tensors: {tensor_data.shape}")

    tensor_path = os.path.join(output_dir, "ltmm_sequences.pt")
    torch.save(tensor_data, tensor_path)
    print(f"Erfolgreich! Tensor gespeichert unter: {tensor_path}")

if __name__ == "__main__":
    # --- KONFIGURATION ÜBER ARGUMENTE ---
    parser = argparse.ArgumentParser(description="LTMM Datensatz Preprocessing")
    parser.add_argument("--data_dir", type=str, default="data/raw", 
                        help="Pfad zum Ordner mit den .dat/.hea Dateien")
    parser.add_argument("--output_dir", type=str, default="/data/processed", 
                        help="Pfad für den Output")
    parser.add_argument("--seq_length", type=int, default=128, 
                        help="Länge der Zeitreihen-Fenster")
    parser.add_argument("--stride", type=int, default=64, 
                        help="Schrittweite des Sliding Windows")
    parser.add_argument("--percentage", type=float, default=1.0, 
                        help="Anteil der Zeitreihe, der verarbeitet wird (0.0 bis 1.0). Bsp: 0.35 für 35%")
    
    args = parser.parse_args()

    preprocess_and_save_tensor(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        seq_length=args.seq_length,
        stride=args.stride,
        percentage=args.percentage
    )