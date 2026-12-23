import numpy as np
import torch
import torch.nn as nn
from midiutil import MIDIFile

# Step 1: Define a simple musical sequence (MIDI note numbers: C4=60 to C5=72)
# Using C major scale notes as our training melody pattern
scale_notes = [60, 62, 64, 65, 67, 69, 71, 72]
training_melody = [
    60, 64, 67, 72, 71, 69, 67, 65,
    64, 62, 60, 62, 64, 65, 67, 64,
    67, 69, 71, 72, 69, 67, 64, 62,
    60, 62, 64, 67, 65, 64, 62, 60,
]

# Convert notes to indices (0 to 7)
note_to_idx = {note: idx for idx, note in enumerate(scale_notes)}
idx_to_note = {idx: note for note, idx in note_to_idx.items()}
vocab_size = len(scale_notes)

# Step 2: Prepare training sequences (input: 4 notes -> target: next note)
seq_length = 4
X_data, y_data = [], []
for i in range(len(training_melody) - seq_length):
    seq_in = [note_to_idx[n] for n in training_melody[i : i + seq_length]]
    seq_out = note_to_idx[training_melody[i + seq_length]]
    X_data.append(seq_in)
    y_data.append(seq_out)

X = torch.tensor(X_data, dtype=torch.long)
y = torch.tensor(y_data, dtype=torch.long)

# Step 3: Build a simple LSTM model
class MusicLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=16, hidden_dim=32):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

model = MusicLSTM(vocab_size)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.02)

# Step 4: Train the model
print("Training AI model to learn melody patterns...")
for epoch in range(150):
    optimizer.zero_grad()
    outputs = model(X)
    loss = criterion(outputs, y)
    loss.backward()
    optimizer.step()

print(f"Training complete! Final loss: {loss.item():.4f}")

# Step 5: Generate new music (32 notes)
generated_indices = [note_to_idx[n] for n in training_melody[:seq_length]]
model.eval()
with torch.no_grad():
    for _ in range(32):
        inp = torch.tensor([generated_indices[-seq_length:]], dtype=torch.long)
        logits = model(inp)
        probs = torch.softmax(logits[0] / 0.9, dim=0).numpy()  # Slight randomness
        next_idx = np.random.choice(range(vocab_size), p=probs)
        generated_indices.append(int(next_idx))

generated_notes = [idx_to_note[i] for i in generated_indices]

# Step 6: Save generated notes as a MIDI file
midi = MIDIFile(1)
track = 0
time = 0
midi.addTrackName(track, time, "AI Generated Melody")
midi.addTempo(track, time, 120)

for i, pitch in enumerate(generated_notes):
    duration = 0.5  # Half-beat per note
    midi.addNote(track, 0, pitch, time + i * duration, duration, 100)

output_file = "generated_music.mid"
with open(output_file, "wb") as f:
    midi.writeFile(f)

print(f"Saved new AI music to '{output_file}'! ({len(generated_notes)} notes)")