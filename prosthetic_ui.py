import os, time
import numpy as np
import wfdb
import torch
import torch.nn as nn

from scipy.signal import butter, filtfilt
import tkinter as tk
from collections import deque

# ───────── CONFIG ─────────
FS = 2048
WINDOW_S = 0.25
N_CHANNELS = 7
N_CLASSES = 16

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ───────── PREPROCESS ─────────
def bandpass_filter(signal):
    nyq = 0.5 * FS
    b, a = butter(4, [20/nyq, 500/nyq], btype='band')
    return filtfilt(b, a, signal, axis=0)

def preprocess(signal):
    signal = bandpass_filter(signal)
    return (signal - signal.mean(0)) / (signal.std(0) + 1e-8)

# ───────── MODEL (SAME AS TRAINING) ─────────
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

# ───────── LOAD MODEL ─────────
model = Model().to(DEVICE)
model.load_state_dict(torch.load("model.pth", map_location=DEVICE))
model.eval()

# ───────── LOAD RANDOM SIGNAL ─────────
def get_random_signal():
    files = []
    for root, _, fs in os.walk("Session1"):
        for f in fs:
            if f.endswith(".hea"):
                files.append(os.path.join(root, f.replace(".hea","")))

    rec = np.random.choice(files)
    record = wfdb.rdrecord(rec)
    return record.p_signal[:, :N_CHANNELS]

raw_signal = get_random_signal()

# ───────── UI SETUP ─────────
root = tk.Tk()
root.title("🦾 Prosthetic Control System")

label = tk.Label(root, text="Gesture: --", font=("Arial", 28))
label.pack(pady=20)

confidence = tk.Label(root, text="Confidence: --", font=("Arial", 20))
confidence.pack()

bar = tk.Canvas(root, width=300, height=30, bg="black")
bar.pack(pady=20)

# ───────── REAL-TIME LOOP ─────────
win = int(FS * WINDOW_S)
step = win // 2
ptr = 0
buffer = deque(maxlen=5)

def update():
    global ptr

    if ptr + win >= len(raw_signal):
        return

    w = raw_signal[ptr:ptr+win]
    ptr += step

    w = preprocess(w)
    x = torch.tensor(w, dtype=torch.float32).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        out = model(x)
        prob = torch.softmax(out, dim=1)
        conf, pred = torch.max(prob, dim=1)

    buffer.append(pred.item())
    final = max(set(buffer), key=buffer.count)

    # UI update
    label.config(text=f"Gesture: {final}")
    confidence.config(text=f"Confidence: {conf.item():.2f}")

    bar.delete("all")
    bar.create_rectangle(0, 0, conf.item()*300, 30, fill="lime")

    root.after(50, update)

update()
root.mainloop()