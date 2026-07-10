import json
import random
import glob
import numpy as np

from music21 import stream, note, chord, tempo, instrument

# TensorFlow / Keras
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Embedding
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)

# ============================================================
# CONFIG - tweak these
# ============================================================
DATASET_JSON = "music_dataset.json"   # the single dataset file
LOAD_FROM_MIDI_FOLDER = None          # e.g. "my_midis/" to use your own .mid files instead
SEQUENCE_LENGTH = 16                  # how many past notes the model sees to predict the next one
EPOCHS = 60                           # increase for a real training run (e.g. 150-300)
BATCH_SIZE = 64
LSTM_UNITS = 128
EMBEDDING_DIM = 64
GENERATE_LENGTH = 100                 # number of notes/chords in the generated piece
TEMPERATURE = 0.9                     # >1 = more random/creative, <1 = more conservative
OUTPUT_MIDI = "generated_music.mid"


# ============================================================
# 1. LOAD DATA
# ============================================================
def load_sequences_from_json(path):
    with open(path, "r") as f:
        data = json.load(f)
    return data["sequences"]


def load_sequences_from_midi_folder(folder):
    """Optional: parse your own MIDI files into the same token format as the JSON dataset."""
    from music21 import converter
    sequences = []
    for file in glob.glob(f"{folder}/*.mid") + glob.glob(f"{folder}/*.midi"):
        try:
            midi = converter.parse(file)
            notes_to_parse = midi.flatten().notes
            seq = []
            for el in notes_to_parse:
                if isinstance(el, note.Note):
                    seq.append(f"{el.pitch.nameWithOctave}-{el.quarterLength}")
                elif isinstance(el, chord.Chord):
                    pitches = ".".join(p.nameWithOctave for p in el.pitches)
                    seq.append(f"{pitches}-{el.quarterLength}")
            if len(seq) >= SEQUENCE_LENGTH + 1:
                sequences.append(seq)
        except Exception as e:
            print(f"Skipping {file}: {e}")
    return sequences


print("Loading dataset...")
if LOAD_FROM_MIDI_FOLDER:
    all_sequences = load_sequences_from_midi_folder(LOAD_FROM_MIDI_FOLDER)
else:
    all_sequences = load_sequences_from_json(DATASET_JSON)
print(f"Loaded {len(all_sequences)} sequences, "
      f"{sum(len(s) for s in all_sequences)} total events.")


# ============================================================
# 2. PREPROCESS: build vocabulary and training windows
# ============================================================
all_tokens = [tok for seq in all_sequences for tok in seq]
vocab = sorted(set(all_tokens))
vocab_size = len(vocab)
token_to_int = {tok: i for i, tok in enumerate(vocab)}
int_to_token = {i: tok for tok, i in token_to_int.items()}
print(f"Vocabulary size: {vocab_size} unique note/chord tokens.")

network_input = []
network_output = []

for seq in all_sequences:
    encoded = [token_to_int[t] for t in seq]
    for i in range(len(encoded) - SEQUENCE_LENGTH):
        network_input.append(encoded[i:i + SEQUENCE_LENGTH])
        network_output.append(encoded[i + SEQUENCE_LENGTH])

X = np.array(network_input)
y = to_categorical(network_output, num_classes=vocab_size)
print(f"Training windows: {X.shape[0]} sequences of length {SEQUENCE_LENGTH}.")


# ============================================================
# 3. BUILD THE LSTM MODEL
# ============================================================
model = Sequential([
    Embedding(input_dim=vocab_size, output_dim=EMBEDDING_DIM, input_length=SEQUENCE_LENGTH),
    LSTM(LSTM_UNITS, return_sequences=True),
    Dropout(0.3),
    LSTM(LSTM_UNITS),
    Dropout(0.3),
    Dense(LSTM_UNITS, activation="relu"),
    Dense(vocab_size, activation="softmax"),
])
model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
model.summary()


# ============================================================
# 4. TRAIN
# ============================================================
print("\nTraining model...")
early_stop = EarlyStopping(monitor="loss", patience=8, restore_best_weights=True)
history = model.fit(
    X, y,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stop],
    verbose=2,
)


# ============================================================
# 5. GENERATE A NEW SEQUENCE
# ============================================================
def sample_with_temperature(preds, temperature=1.0):
    preds = np.asarray(preds).astype("float64")
    preds = np.log(preds + 1e-9) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    probas = np.random.multinomial(1, preds, 1)
    return int(np.argmax(probas))


print("\nGenerating new music...")
start_idx = random.randint(0, len(network_input) - 1)
pattern = list(network_input[start_idx])
generated_tokens = []

for _ in range(GENERATE_LENGTH):
    input_seq = np.array(pattern[-SEQUENCE_LENGTH:]).reshape(1, SEQUENCE_LENGTH)
    prediction = model.predict(input_seq, verbose=0)[0]
    next_idx = sample_with_temperature(prediction, TEMPERATURE)
    generated_tokens.append(int_to_token[next_idx])
    pattern.append(next_idx)

print(f"Generated {len(generated_tokens)} notes/chords.")


# ============================================================
# 6. CONVERT GENERATED SEQUENCE -> MIDI FILE
# ============================================================
def token_to_music21(token):
    pitch_part, dur_part = token.rsplit("-", 1)
    qlen = float(dur_part)
    if "." in pitch_part:
        pitches = pitch_part.split(".")
        c = chord.Chord(pitches, quarterLength=qlen)
        return c
    else:
        n = note.Note(pitch_part, quarterLength=qlen)
        return n


output_stream = stream.Stream()
output_stream.append(tempo.MetronomeMark(number=110))
output_stream.append(instrument.Piano())

offset = 0.0
for token in generated_tokens:
    el = token_to_music21(token)
    el.offset = offset
    output_stream.append(el)
    offset += el.quarterLength

output_stream.write("midi", fp=OUTPUT_MIDI)
print(f"\nSaved generated piece to: {OUTPUT_MIDI}")
print("Open this .mid file in any DAW, MuseScore, VLC, or an online MIDI player to listen.")