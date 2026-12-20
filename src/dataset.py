import torch
from torch.utils.data import DataLoader, TensorDataset

def load_and_prepare_data(tensor_path, batch_size, task):
    """
    Hilfsfunktion um für die passende Aufgabe/Modell ein Dataset vorzubereiten.
    """
    print(f"Lade Tensor von: {tensor_path}")
    data = torch.load(tensor_path)
    
    n = len(data)
    train_data = data[:int(n * 0.8)]
    val_data = data[int(n * 0.8):int(n * 0.9)]
    test_data = data[int(n * 0.9):]
    
    if task == "anomaly":
        train_ds = TensorDataset(train_data, train_data)
        val_ds = TensorDataset(val_data, val_data)
        test_ds = TensorDataset(test_data, test_data)
    elif task == "forecast":
        train_ds = TensorDataset(train_data[:, :-1, :], train_data[:, 1:, :])
        val_ds = TensorDataset(val_data[:, :-1, :], val_data[:, 1:, :])
        test_ds = TensorDataset(test_data[:, :-1, :], test_data[:, 1:, :])
    else:
        raise ValueError("Task muss 'anomaly' oder 'forecast' sein.")
        
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    
    input_dim = data.shape[2]
    seq_len = data.shape[1]
    
    return train_loader, val_loader, test_loader, input_dim, seq_len