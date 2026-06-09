import os, time
import numpy as np
import wfdb
import torch
import torch.nn as nn
import torch.optim as optim

from scipy.signal import butter, filtfilt
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

# ───────── WINDOWS FIX ─────────
import multiprocessing
multiprocessing.set_start_method("spawn", force=True)

# ───────── GPU ─────────
torch.backends.cudnn.benchmark = True
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ───────── CONFIG ─────────
FS = 2048
WINDOW_S = 0.25
N_CHANNELS = 7
N_CLASSES = 16

# ───────── PREPROCESS ─────────
def bandpass_filter(signal):
    nyq = 0.5 * FS
    b, a = butter(4, [20/nyq, 500/nyq], btype='band')
    return filtfilt(b, a, signal, axis=0)

def preprocess(signal):
    signal = bandpass_filter(signal)
    return (signal - signal.mean(0)) / (signal.std(0) + 1e-8)

def window_signal(signal):
    win_len = int(FS * WINDOW_S)
    n = len(signal) // win_len
    return signal[:n*win_len].reshape(n, win_len, -1)

# ───────── AUGMENTATION ─────────
def augment(x):
    noise = np.random.normal(0, 0.02, x.shape)
    scale = np.random.uniform(0.9, 1.1)
    shift = np.roll(x, np.random.randint(5), axis=0)
    return (x + noise) * scale + shift

# ───────── LOADER ─────────
def load_session1(path="Session1"):
    X_all, y_all = [], []

    print("\n[LOADING DATA]\n")

    for participant in os.listdir(path):
        part_path = os.path.join(path, participant)
        if not os.path.isdir(part_path):
            continue

        print(f"📁 {participant}")

        for root, _, files in os.walk(part_path):
            for f in files:
                if f.endswith(".hea"):
                    rec = f.replace(".hea", "")

                    try:
                        label = int(rec.split("gesture")[1].split("_")[0])

                        record = wfdb.rdrecord(os.path.join(root, rec))
                        emg = record.p_signal[:, :N_CHANNELS]

                        emg = preprocess(emg)
                        windows = window_signal(emg)

                        if len(windows) == 0:
                            continue

                        labels = np.full(len(windows), label)

                        X_all.append(windows)
                        y_all.append(labels)

                    except:
                        continue

    X = np.vstack(X_all)
    y = np.hstack(y_all)

    print("\n✅ DATA READY:", X.shape, y.shape)
    return X, y

# ───────── DATASET ─────────
class EMGDataset(Dataset):
    def __init__(self, X, y, augment_flag=False):
        self.X = X
        self.y = y
        self.augment_flag = augment_flag

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        if self.augment_flag:
            x = augment(x)

        return torch.tensor(x, dtype=torch.float32), torch.tensor(self.y[idx], dtype=torch.long)

# ───────── MODEL ─────────
class Model(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv1d(N_CHANNELS, 64, 5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Conv1d(64, 128, 3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.Conv1d(128, 256, 3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),

            nn.MaxPool1d(2)
        )

        self.lstm = nn.LSTM(256, 128, num_layers=3,
                            batch_first=True, bidirectional=True, dropout=0.4)

        self.attention = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

        self.fc = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, N_CLASSES)
        )

    def forward(self, x):
        x = x.permute(0,2,1)
        x = self.conv(x)

        x = x.permute(0,2,1)
        x,_ = self.lstm(x)

        attn = torch.softmax(self.attention(x), dim=1)
        x = torch.sum(attn * x, dim=1)

        return self.fc(x)

# ───────── TRAIN ─────────
def train(model, loader, optimizer, scaler, criterion):
    model.train()
    total_loss = 0

    for Xb, yb in loader:
        Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)

        optimizer.zero_grad()

        with torch.amp.autocast("cuda"):
            out = model(Xb)
            loss = criterion(out, yb)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

    return total_loss / len(loader)

def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for Xb, yb in loader:
            Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
            pred = torch.argmax(model(Xb), dim=1)

            correct += (pred == yb).sum().item()
            total += yb.size(0)

    return 100 * correct / total

# ───────── MAIN ─────────
def main():
    X, y = load_session1("Session1")

    y = y.astype(int) - 1
    valid = (y >= 0) & (y < N_CLASSES)
    X, y = X[valid], y[valid]

    print("\n[CLASS DISTRIBUTION]")
    print(np.bincount(y))

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    class_counts = np.bincount(y_tr)
    class_weights = 1.0 / (class_counts + 1e-6)
    sample_weights = class_weights[y_tr]

    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    weights = compute_class_weight("balanced", classes=np.unique(y), y=y)
    full_weights = np.ones(N_CLASSES)
    for i, c in enumerate(np.unique(y)):
        full_weights[c] = weights[i]

    weights = torch.tensor(full_weights, dtype=torch.float32).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)

    train_loader = DataLoader(
        EMGDataset(X_tr, y_tr, augment_flag=True),
        batch_size=256,
        sampler=sampler,
        num_workers=0,
        pin_memory=True
    )

    test_loader = DataLoader(
        EMGDataset(X_te, y_te),
        batch_size=256,
        num_workers=0
    )

    model = Model().to(DEVICE)

    optimizer = optim.AdamW(model.parameters(), lr=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)
    scaler = torch.cuda.amp.GradScaler()

    best_acc = 0

    print("\n[TRAINING]\n")

    for epoch in range(30):
        loss = train(model, train_loader, optimizer, scaler, criterion)
        acc  = evaluate(model, test_loader)

        scheduler.step()

        print(f"Epoch {epoch+1}: Loss={loss:.4f}, Acc={acc:.2f}%")

        # 🔥 SAVE BEST MODEL
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), "best_model.pth")
            print("💾 Saved BEST model")

    # 🔥 SAVE FINAL MODEL
    torch.save(model.state_dict(), "model.pth")
    print("\n💾 Final model saved as model.pth")

    # 🔥 SAVE METRICS
    with open("training_log.txt", "w") as f:
        f.write(f"Best Accuracy: {best_acc:.2f}%\n")

    print("📄 Training log saved")

if __name__ == "__main__":
    main()