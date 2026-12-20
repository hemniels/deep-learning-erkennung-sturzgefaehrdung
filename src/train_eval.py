import torch
import torch.optim as optim
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import argparse
import json
import os
import numpy as np
from tqdm import tqdm
from models import LSTMAutoEncoder, DecoderOnlyTransformer
from dataset import load_and_prepare_data

def train_epoch(model, loader, optimizer, criterion, device, epoch_num, total_epochs, l1_lambda=0.0):
    """
    Trainings Funktion.
    Setzt model auf train, initialisiert die werte auf der GPU
    if pred shape check um sicher zu stellen dass für transformer keine mismatches entstehen
    criterion loss
    l1 regularisierung für linear Layer und embeddings.
    gradient clipping um explodierenden gradienten vorzubeugen.
    """
    model.train()
    total_loss = 0
    
    pbar = tqdm(loader, desc=f"Epoch {epoch_num}/{total_epochs} [Train]", leave=False)
    for x, y in pbar:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        pred = model(x)
        
        if pred.shape[1] != y.shape[1]:
            y = y[:, :pred.shape[1], :]
            
        loss = criterion(pred, y)
        
        if l1_lambda > 0:
            l1_penalty = sum(p.abs().sum() for p in model.parameters() if p.requires_grad)
            loss = loss + l1_lambda * l1_penalty
            
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        total_loss += loss.item()
        pbar.set_postfix({'batch_loss': f"{loss.item():.4f}"})
        
    return total_loss / len(loader)

def evaluate(model, loader, criterion, device, desc="Evaluierung"):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        pbar = tqdm(loader, desc=desc, leave=False)
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            
            if pred.shape[1] != y.shape[1]: # transformer shape check siehe train_epoch
                y = y[:, :pred.shape[1], :]
                
            loss = criterion(pred, y)
            total_loss += loss.item()
            pbar.set_postfix({'batch_loss': f"{loss.item():.4f}"})
            
    return total_loss / len(loader)

def calculate_anomaly_scores(model, loader, device):
    """
    Berechne anomalie Scores funktion. Fehler wert ist MSE
    """
    model.eval()
    all_errors = []
    with torch.no_grad():
        pbar = tqdm(loader, desc="Berechne Anomalie-Scores", leave=False)
        for x, y in pbar:
            x = x.to(device)
            pred = model(x)
            if pred.shape[1] != x.shape[1]:
                x = x[:, :pred.shape[1], :]
            errors = torch.mean((pred - x) ** 2, dim=(1, 2))
            all_errors.extend(errors.cpu().numpy())
    return np.array(all_errors)

if __name__ == "__main__":
    """
    Train / Eval main methode.
    argsparser um model und aufgabe passend auszuwählen, sowie hyperparamter von der konsole zu setzen.
    
    """
    parser = argparse.ArgumentParser(description="LTMM Training & Evaluation")
    # -- Configuration
    parser.add_argument("--config", type=str, default=None, help="Pfad zur JSON Config Datei")
    parser.add_argument("--tensor_path", type=str, default="data/processed/ltmm_sequences.pt")
    parser.add_argument("--model", type=str, choices=["lstm", "transformer"], default="lstm")
    parser.add_argument("--task", type=str, choices=["anomaly", "forecast"], default="anomaly")
    # -- hyperparameters
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--patch_len", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout Rate für Regularisierung")
    parser.add_argument("--l1_lambda", type=float, default=0.0, help="L1 Regularisierung Faktor (z.B. 1e-5 für LSTM)")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="L2 Weight Decay (z.B. 0.01 für Transformer)")
    
    args = parser.parse_args()
    

    if args.config and os.path.exists(args.config):    # JSON Config laden, falls vorhanden
        with open(args.config, 'r') as f:
            config = json.load(f)
            
            for key, value in config.items(): # Überschreibe Args mit Werten aus der JSON Cfg
                setattr(args, key, value)
        print(f"Konfiguration aus {args.config} geladen.")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Nutze Device: {device}")
    
    train_loader, val_loader, test_loader, input_dim, seq_len = load_and_prepare_data( # Data Preprartion
        args.tensor_path, args.batch_size, args.task
    )

    # initialisiere Modell
    if args.model == "lstm":
        model = LSTMAutoEncoder(input_dim, args.hidden_dim, args.num_layers, dropout=args.dropout).to(device)
    else:
        model = DecoderOnlyTransformer(
            input_dim=input_dim, 
            d_model=args.hidden_dim, 
            n_heads=args.n_heads, 
            num_layers=args.num_layers,
            patch_len=args.patch_len,
            dropout=args.dropout
        ).to(device)
    print(f"\nModell: {args.model.upper()} | Task: {args.task.upper()}")

    # Initialisiere optimizer/scheduler und criterion
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    criterion = nn.MSELoss()
    current_l1 = args.l1_lambda if args.model == "lstm" else 0.0 # Setze L1 Lambda nur für LSTM, für Transformer lassen wir es auf 0.0 (Weight Decay reicht hier)
    
    print("\nStarte Training")
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, epoch, args.epochs, l1_lambda=current_l1)
        val_loss = evaluate(model, val_loader, criterion, device, desc=f"Epoch {epoch}/{args.epochs} [Val]")
        
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f"Epoch {epoch}/{args.epochs} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | LR: {current_lr:.7f}")
       
    print("\nEvaluation auf Testset...")
    test_loss = evaluate(model, test_loader, criterion, device, desc="Testset Evaluierung")
    print(f"Test Loss (MSE): {test_loss:.6f}")
    
    if args.task == "anomaly":
        errors = calculate_anomaly_scores(model, test_loader, device)        # berechne Anomalie Scores
        threshold = np.mean(errors) + 3 * np.std(errors)                     # 3 Sigma Rule nach dem Training angewandt
        print(f"Vorgeschlagener Anomalie-Schwellenwert: {threshold:.6f}")

    save_path = f"models/{args.model}_{args.task}_model.pth"
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': vars(args), # Speichert alle Hyperparameter
        'input_dim': input_dim,
        'seq_len': seq_len
    }, save_path)
    print(f"\nModell erfolgreich gespeichert unter: {save_path}")