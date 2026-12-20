import os
import glob
import numpy as np
import torch
import wfdb
import joblib
import argparse
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
from models import LSTMAutoEncoder, DecoderOnlyTransformer

def load_and_prep_patient(record_path, scaler, seq_len, stride):
    """
    Lädt eine einzelne Patientendatei (.hea/.dat), wendet den Scaler an 
    und erstellt Sliding Windows (Pre-Allokation wie in create-tensor.py).
    """
    try:
        signals, fields = wfdb.rdsamp(record_path)
    except Exception as e:
        print(f"Fehler beim Laden von {record_path}: {e}")
        return None, None
    df = pd.DataFrame(signals)
    df = df.ffill().bfill().fillna(0)
    signals = df.values

    signals_scaled = scaler.transform(signals).astype(np.float32)

    if len(signals_scaled) < seq_len:
        print(f"Patient {os.path.basename(record_path)} zu kurz. Übersprungen.")
        return None, None
        
    N = (len(signals_scaled) - seq_len) // stride + 1
    num_features = signals_scaled.shape[1]
    sequences_np = np.empty((N, seq_len, num_features), dtype=np.float32)
    
    for i in range(N):
        start = i * stride
        end = start + seq_len
        sequences_np[i] = signals_scaled[start:end]
        
    return torch.from_numpy(sequences_np), signals_scaled

def run_inference(model, tensor_data, device, batch_size=64):
    """Führt das Modell auf dem Patiententensor aus."""
    model.eval()
    all_preds = []
    
    with torch.no_grad():
        for i in tqdm(range(0, len(tensor_data), batch_size), desc="Inferenz", leave=False):
            batch = tensor_data[i:i+batch_size].to(device)
            pred = model(batch)
            all_preds.append(pred.cpu())
            
    return torch.cat(all_preds, dim=0)

def plot_and_save(errors, threshold, record_name, output_dir, task):
    """Speichert den Fehlerverlauf als PNG-Datei."""
    plt.figure(figsize=(12, 4))
    plt.plot(errors, label='Rekonstruktionsfehler (MSE)', color='blue', alpha=0.7)
    plt.axhline(threshold, color='red', linestyle='--', label=f'Schwellenwert (τ={threshold:.4f})')
    
    if task == 'anomaly':
        anomalies = np.where(errors > threshold)[0]
        plt.scatter(anomalies, errors[anomalies], color='red', s=15, label='Detektierte Anomalie')
    
    plt.title(f"Analyse für Patient: {record_name} ({task.capitalize()})")
    plt.xlabel("Fenster-Index")
    plt.ylabel("MSE Fehler")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plot_path = os.path.join(output_dir, f"{record_name}_{config['model']}_{task}_plot.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close() # Speicher freigeben

def export_latex_table(patient_name, task, stats_dict, output_dir):
    """Generiert eine LaTeX-Tabelle mit den Inferenz-Statistiken."""
    tex_path = os.path.join(output_dir, f"{patient_name}_{config['model']}_{task}_report.tex")
    
    with open(tex_path, 'w') as f:
        f.write("\\begin{table}[H]\n")
        f.write("\\centering\n")
        f.write(f"\\caption{{Inferenz-Ergebnisse für Patient: {patient_name} ({task.capitalize()})}}\n")
        f.write(f"\\label{{tab:infer_{patient_name}_{task}}}\n")
        f.write("\\begin{tabular}{@{}ll@{}}\n\\toprule\n")
        f.write("Metrik & Wert \\\\ \\midrule\n")
        
        for key, value in stats_dict.items():
            f.write(f"{key} & {value} \\\\\n")
            
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

if __name__ == "__main__":
    """
    1. Checkpoint und Scaler laden
    2. Modell instanziieren    
    3. Alle Patientendateien finden    
    4. Schleife über alle Patienten
    """
    parser = argparse.ArgumentParser(description="Batch-Inferenz für mehrere Patienten")
    parser.add_argument("--checkpoint", type=str, required=True, help="Pfad zur .pth Modelldatei")
    parser.add_argument("--scaler", type=str, default="data/processed/scaler.pkl", help="Pfad zur scaler.pkl")
    parser.add_argument("--data_dir", type=str, default="data/raw", help="Ordner mit den .hea/.dat Patientendateien")
    parser.add_argument("--output_dir", type=str, default="output/inference", help="Ordner für Output (Plots & Tabellen)")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--stride", type=int, default=128, help="Stride für Fensterung (höher = schneller)")
    parser.add_argument("--threshold", type=float, default=None, help="Manueller Threshold für Anomalie. Wenn None: 3-Sigma.")
    
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    os.makedirs(args.output_dir, exist_ok=True)
    

    print(f"Lade Checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    scaler = joblib.load(args.scaler)
    config = checkpoint['config']
    
    input_dim = checkpoint['input_dim']
    seq_len = checkpoint['seq_len']
    task = config['task']

    print(f"Modell: {config['model'].upper()} | Task: {task.upper()} | Seq_Len: {seq_len}")
    

    if config['model'] == 'lstm':
        model = LSTMAutoEncoder(input_dim, config['hidden_dim'], config['num_layers']).to(device)
    else:
        model = DecoderOnlyTransformer(
            input_dim=input_dim, 
            d_model=config['hidden_dim'], 
            n_heads=config['n_heads'], 
            num_layers=config['num_layers'],
            patch_len=config['patch_len']
        ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])

    hea_files = glob.glob(os.path.join(args.data_dir, "*.hea"))
    if not hea_files:
        raise FileNotFoundError(f"Keine .hea Dateien in {args.data_dir} gefunden.")
        
    print(f"Starte Inferenz für {len(hea_files)} Patienten...\n")

    for hea_file in hea_files:
        record_path = os.path.splitext(hea_file)[0]
        record_name = os.path.basename(record_path)
        
        print(f"--- Verarbeite Patient: {record_name} ---")
        
        patient_tensor, _ = load_and_prep_patient(record_path, scaler, seq_len, args.stride)
        if patient_tensor is None:
            continue
            
        preds = run_inference(model, patient_tensor, device, args.batch_size)
        
        stats = {}
        
        # Auswertung
        if task == 'anomaly':
            min_len = min(preds.shape[1], patient_tensor.shape[1])
            preds = preds[:, :min_len, :]
            targets = patient_tensor[:, :min_len, :]
            
            errors = torch.mean((preds - targets) ** 2, dim=(1, 2)).numpy()
            
            if args.threshold is not None:
                tau = args.threshold
                stats["Schwellenwert (Manuell)"] = f"{tau:.4f}"
            else:
                mu = np.mean(errors)
                sigma = np.std(errors)
                tau = mu + 3 * sigma
                stats["Schwellenwert (Mean + 3*Std)"] = f"{tau:.4f}"
                
            num_anomalies = np.sum(errors > tau)
            anomaly_percentage = (num_anomalies / len(errors)) * 100
            
            stats["Anzahl analysierter Fenster"] = f"{len(errors)}"
            stats["Anzahl Anomalien"] = f"{num_anomalies}"
            stats["Anomalien-Anteil"] = f"{anomaly_percentage:.2f} \\%"
            stats["Maximaler Fehler (MSE)"] = f"{np.max(errors):.4f}"
            stats["Durchschnittlicher Fehler (MSE)"] = f"{np.mean(errors):.4f}"
            
            plot_and_save(errors, tau, record_name, args.output_dir, task)
            
        elif task == 'forecast':
            min_len = min(preds.shape[1], patient_tensor.shape[1]-1)
            preds = preds[:, :min_len, :]
            targets = patient_tensor[:, 1:min_len+1, :]
            
            errors = torch.mean((preds - targets) ** 2, dim=(1, 2)).numpy()
            mae = torch.mean(torch.abs(preds - targets)).numpy()
            
            stats["Anzahl analysierter Fenster"] = f"{len(errors)}"
            stats["Durchschnittlicher Fehler (MSE)"] = f"{np.mean(errors):.4f}"
            stats["Maximaler Fehler (MSE)"] = f"{np.max(errors):.4f}"
            stats["Mean Absolute Error (MAE)"] = f"{np.mean(mae):.4f}"
            

            sample_idx = 0    # Für Forecast speichern wir den Plot des ersten Fensters
            feature_idx = 0
            y_true = targets[sample_idx, :, feature_idx].numpy()
            y_pred = preds[sample_idx, :, feature_idx].numpy()
            
            plt.figure(figsize=(12, 4))
            plt.plot(y_true[:min_len], label="Tatsächlich", color='blue')
            plt.plot(y_pred[:min_len], label="Vorhersage", color='red', linestyle='dashed')
            plt.title(f"Vorhersage Patient {record_name}")
            plt.legend()
            plot_path = os.path.join(args.output_dir, f"{record_name}_{config['model']}_{task}_plot.png")
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            plt.close()


        export_latex_table(record_name, task, stats, args.output_dir)
        print(f"Fertig mit {record_name}. Plot und Tabelle gespeichert.\n")
        
    print("Inferenz für alle Patienten abgeschlossen!")