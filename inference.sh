#!/bin/bash

# --- Standard Konfiguration ---
TASK="anomaly"
MODEL="transformer"

# Lese Parameter aus dem Terminal, falls vorhanden
# $1 ist das erste Argument (Task), $2 ist das zweite (Modell)
if [ ! -z "$1" ]; then
    TASK=$1
fi

if [ ! -z "$2" ]; then
    MODEL=$2
fi

# --- Pfade definieren ---
CHECKPOINT="models/${MODEL}_${TASK}_model.pth"
SCALER="data/processed/scaler.pkl"
DATA_DIR="data/raw"
OUTPUT_DIR="output/inference_results"
STRIDE=128

# --- Prüfungen ---
if [ ! -f "$CHECKPOINT" ]; then
    echo "FEHLER: Modell-Checkpoint nicht gefunden unter: $CHECKPOINT"
    echo "Stelle sicher, dass du das Modell trainiert hast."
    exit 1
fi

if [ ! -f "$SCALER" ]; then
    echo "FEHLER: Scaler nicht gefunden unter: $SCALER"
    echo "Führe zuerst das Preprocessing aus."
    exit 1
fi

# --- Skript ausführen ---
echo "Starte Inferenz..."
echo "Task:       $TASK"
echo "Modell:     $MODEL"
echo "Checkpoint: $CHECKPOINT"

python3.12 src/inference.py \
    --checkpoint "$CHECKPOINT" \
    --scaler "$SCALER" \
    --data_dir "$DATA_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --stride $STRIDE

echo "Inferenz abgeschlossen! Ergebnisse in: $OUTPUT_DIR"