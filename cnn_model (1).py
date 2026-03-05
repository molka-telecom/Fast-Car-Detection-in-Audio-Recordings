import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import torchaudio
import torchaudio.transforms as T
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# CONFIGURATION
# ============================================================
AUDIO_DIR = "segments_20251027"
ANNOT_FILE = "annotations_final.csv"
SAMPLE_RATE = 48000
SEGMENT_DURATION = 10
N_MELS = 64
N_FFT = 1024
BATCH_SIZE = 16
NUM_EPOCHS = 20
PATIENCE = 5

# ============================================================
# DATASET
# ============================================================
class AudioDataset(Dataset):
    def __init__(self, df, audio_dir):
        self.df = df.reset_index(drop=True)
        self.audio_dir = audio_dir
        self.mel_transform = T.MelSpectrogram(
            sample_rate=SAMPLE_RATE,
            n_fft=N_FFT,
            n_mels=N_MELS
        )
        self.db_transform = T.AmplitudeToDB()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = os.path.join(self.audio_dir, row["name"])
        waveform, sr = torchaudio.load(path)
        start_sample = int(row["start"] * sr)
        end_sample = start_sample + int(SEGMENT_DURATION * sr)
        waveform = waveform[:, start_sample:end_sample]
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        expected = int(SEGMENT_DURATION * sr)
        if waveform.shape[1] < expected:
            waveform = torch.nn.functional.pad(waveform, (0, expected - waveform.shape[1]))
        else:
            waveform = waveform[:, :expected]
        mel = self.mel_transform(waveform)
        mel = self.db_transform(mel)
        mel = (mel - mel.mean()) / (mel.std() + 1e-8)
        label = torch.tensor(row["label"], dtype=torch.float32)
        return mel, label


# ============================================================
# MODELE CNN
# ============================================================
class CarCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x).squeeze()


# ============================================================
# CHARGEMENT DES DONNEES
# ============================================================
df = pd.read_csv(ANNOT_FILE)
print("Total segments:", len(df))
print("Voiture:", len(df[df["label"]==1]), "| Pas voiture:", len(df[df["label"]==0]))

# Division 70% train / 15% val / 15% test
train_df, temp_df = train_test_split(df, test_size=0.30, random_state=42, stratify=df["label"])
val_df, test_df   = train_test_split(temp_df, test_size=0.50, random_state=42, stratify=temp_df["label"])

print(f"Train : {len(train_df)} | Validation : {len(val_df)} | Test : {len(test_df)}")

# ============================================================
# SPECTROGRAMMES EXEMPLES (comme le code original)
# ============================================================
print("\nGeneration des spectrogrammes exemples...")
ds_full = AudioDataset(df, AUDIO_DIR)
fig, axes = plt.subplots(2, 2, figsize=(14, 8))
fig.suptitle("Exemples de spectrogrammes MEL", fontsize=16)

car_indices   = df[df["label"]==1].index[:2].tolist()
nocar_indices = df[df["label"]==0].index[:2].tolist()
examples = [(car_indices[0],   "Voiture"),
            (car_indices[1],   "Voiture"),
            (nocar_indices[0], "Pas voiture"),
            (nocar_indices[1], "Pas voiture")]

for ax, (idx, title) in zip(axes.flatten(), examples):
    mel, label = ds_full[idx]
    im = ax.imshow(mel[0].numpy(), origin="lower", aspect="auto", cmap="inferno")
    ax.set_title(f"{title} | fichier: {df.iloc[idx]['name']}\n"
                 f"start={df.iloc[idx]['start']}s | "
                 f"anthropophony={df.iloc[idx]['anthropophony']:.2f}")
    ax.set_xlabel("Temps")
    ax.set_ylabel("Frequences MEL")
    plt.colorbar(im, ax=ax)

plt.tight_layout()
plt.savefig("spectrogrammes_exemples.png", dpi=150)
plt.show()
print("Spectrogrammes sauvegardes dans spectrogrammes_exemples.png")

# ============================================================
# DATALOADERS
# ============================================================
train_ds = AudioDataset(train_df, AUDIO_DIR)
val_ds   = AudioDataset(val_df,   AUDIO_DIR)
test_ds  = AudioDataset(test_df,  AUDIO_DIR)

train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE)
test_dl  = DataLoader(test_ds,  batch_size=BATCH_SIZE)

# ============================================================
# ENTRAINEMENT AVEC VALIDATION ET EARLY STOPPING
# ============================================================
model     = CarCNN()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.BCELoss()

train_losses, val_losses = [], []
train_accs,   val_accs   = [], []
best_val_loss    = float('inf')
best_epoch       = None
patience_counter = 0

print(f"\nEntrainement CNN ({NUM_EPOCHS} epochs, patience={PATIENCE})...")
print("-" * 55)

for epoch in range(1, NUM_EPOCHS + 1):

    # --- TRAIN ---
    model.train()
    total_loss, correct, total = 0, 0, 0
    for xb, yb in train_dl:
        optimizer.zero_grad()
        pred = model(xb)
        loss = criterion(pred, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        correct += ((pred > 0.5).int() == yb.int()).sum().item()
        total += yb.size(0)
    t_loss = total_loss / len(train_dl)
    t_acc  = 100. * correct / total

    # --- VALIDATION ---
    model.eval()
    v_loss_total, v_correct, v_total = 0, 0, 0
    with torch.no_grad():
        for xb, yb in val_dl:
            pred = model(xb)
            v_loss_total += criterion(pred, yb).item()
            v_correct += ((pred > 0.5).int() == yb.int()).sum().item()
            v_total += yb.size(0)
    v_loss = v_loss_total / len(val_dl)
    v_acc  = 100. * v_correct / v_total

    train_losses.append(t_loss)
    val_losses.append(v_loss)
    train_accs.append(t_acc)
    val_accs.append(v_acc)

    # Early stopping
    if v_loss < best_val_loss:
        best_val_loss = v_loss
        best_epoch    = epoch
        patience_counter = 0
        torch.save(model.state_dict(), "car_cnn_best.pth")
        marker = " <- MEILLEUR"
    else:
        patience_counter += 1
        marker = f" (patience {patience_counter}/{PATIENCE})"

    print(f"Epoch {epoch:2d}/{NUM_EPOCHS} - "
          f"Train Loss: {t_loss:.4f} | Train Acc: {t_acc:.1f}% | "
          f"Val Loss: {v_loss:.4f} | Val Acc: {v_acc:.1f}%{marker}")

    if patience_counter >= PATIENCE:
        print(f"\nEarly stopping a l'epoch {epoch} (meilleur : epoch {best_epoch})")
        break

# ============================================================
# EVALUATION FINALE SUR TEST
# ============================================================
print(f"\nMeilleur epoch : {best_epoch} (Val Loss = {best_val_loss:.4f})")
print("Chargement du meilleur modele...")
model.load_state_dict(torch.load("car_cnn_best.pth"))

model.eval()
all_preds, all_labels, all_probs = [], [], []
with torch.no_grad():
    for xb, yb in test_dl:
        pred = model(xb)
        all_probs.extend(pred.tolist())
        all_preds.extend((pred > 0.5).int().tolist())
        all_labels.extend(yb.int().tolist())

print("\nResultats:")
print(classification_report(all_labels, all_preds, target_names=["Pas voiture", "Voiture"]))
print(confusion_matrix(all_labels, all_preds))

# ============================================================
# COURBES LOSS (style exemple : 2 graphiques cote a cote)
# ============================================================
epochs_range = range(1, len(train_losses) + 1)

fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
fig2.suptitle('CNN - Detection de voitures (Train / Validation / Test)',
              fontsize=13, fontweight='bold')

# Gauche : toutes les epochs avec ligne overfitting
ax1.plot(epochs_range, train_losses, 'b-o', linewidth=2,
         markersize=5, label="Perte d'Entrainement")
ax1.plot(epochs_range, val_losses, 'r-o', linewidth=2,
         markersize=5, label="Perte de Validation")
if best_epoch:
    ax1.axvline(x=best_epoch, color='black', linestyle='--',
                linewidth=1.5, label='Debut du Surapprentissage')
ax1.set_title(f'Demonstration du Surapprentissage (Overfitting) - {len(train_losses)} Epoques',
              fontsize=11, fontweight='bold')
ax1.set_xlabel('Epoque', fontsize=10)
ax1.set_ylabel('Loss', fontsize=10)
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3)

# Droite : jusqu'au meilleur epoch
ep = best_epoch if best_epoch else len(train_losses)
ax2.plot(range(1, ep+1), train_losses[:ep], 'o--', color='#2ecc71',
         linewidth=2, markersize=6, label="Perte d'Entrainement")
ax2.plot(range(1, ep+1), val_losses[:ep], 'o-', color='#27ae60',
         linewidth=2, markersize=6, label="Perte de Validation")
ax2.set_title('Convergence Optimisee avec Early Stopping - Version Finale',
              fontsize=11, fontweight='bold')
ax2.set_xlabel('Epoque', fontsize=10)
ax2.set_ylabel('Loss', fontsize=10)
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("courbes_loss.png", dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# ACCURACY + MATRICE DE CONFUSION
# ============================================================
fig3, axes3 = plt.subplots(1, 2, figsize=(13, 5))
fig3.suptitle('CNN - Accuracy et Evaluation Finale', fontsize=13, fontweight='bold')

axes3[0].plot(epochs_range, train_accs, 'b-o', label='Train Accuracy', linewidth=2)
axes3[0].plot(epochs_range, val_accs,   'r-o', label='Val Accuracy',   linewidth=2)
if best_epoch:
    axes3[0].axvline(x=best_epoch, color='black', linestyle='--',
                     label=f'Best epoch ({best_epoch})')
axes3[0].set_title('Accuracy Train / Validation')
axes3[0].set_xlabel('Epoque')
axes3[0].set_ylabel('Accuracy (%)')
axes3[0].legend()
axes3[0].grid(True, alpha=0.3)

cm = confusion_matrix(all_labels, all_preds)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes3[1],
            xticklabels=['Pas voiture (0)', 'Voiture (1)'],
            yticklabels=['Pas voiture (0)', 'Voiture (1)'])
axes3[1].set_title('Matrice de Confusion (Test)')
axes3[1].set_ylabel('Vrai label')
axes3[1].set_xlabel('Label predit')

plt.tight_layout()
plt.savefig("courbes_accuracy.png", dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# TEST VISUEL : 8 exemples (comme le code original)
# ============================================================
print("\nGeneration du test visuel...")
test_ds_plot = AudioDataset(test_df, AUDIO_DIR)
fig4, axes4 = plt.subplots(2, 4, figsize=(20, 8))
fig4.suptitle("Test du modele CNN sur des exemples du test set", fontsize=16)

for i, ax in enumerate(axes4.flatten()):
    mel, label = test_ds_plot[i]
    prob  = all_probs[i] if i < len(all_probs) else 0
    pred  = 1 if prob > 0.5 else 0
    true  = int(label.item())
    correct = "OK" if pred == true else "ERREUR"
    color   = "green" if pred == true else "red"
    ax.imshow(mel[0].numpy(), origin="lower", aspect="auto", cmap="inferno")
    ax.set_title(
        f"Vrai: {'Voiture' if true==1 else 'Pas voiture'}\n"
        f"Pred: {'Voiture' if pred==1 else 'Pas voiture'} ({prob:.2f})\n"
        f"{correct}",
        color=color, fontsize=9
    )
    ax.set_xlabel("Temps")
    ax.set_ylabel("Freq MEL")

plt.tight_layout()
plt.savefig("test_predictions.png", dpi=150)
plt.show()
print("Test visuel sauvegarde dans test_predictions.png")

# ============================================================
# SAUVEGARDE FINALE
# ============================================================
torch.save(model.state_dict(), "car_cnn.pth")
print("Modele CNN sauvegarde dans car_cnn.pth")
print("\nFichiers generes :")
print("  spectrogrammes_exemples.png")
print("  courbes_loss.png")
print("  courbes_accuracy.png")
print("  test_predictions.png")
print("  car_cnn_best.pth  (meilleur modele)")
print("  car_cnn.pth       (modele final)")