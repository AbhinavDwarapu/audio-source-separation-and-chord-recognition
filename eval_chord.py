import torch
import librosa
import soundfile as sf
import numpy as np
from music21 import converter


def to_mono(y): return y.mean(axis=1) if y.ndim > 1 else y
def normalize(x): return x / (np.max(np.abs(x)) + 1e-8)

def build_label_to_index(dataset):
    labels = set()
    # Skip broken track
    for tid in dataset.track_ids:
        if tid != "974":
            labels.update(dataset.track(tid).chords_majmin.labels)
    return {label: id for id, label in enumerate(sorted(labels))}

# Process chord names to match the Billboard dataset ones
def chord_to_label(chord_data):
    if chord_data.isTriad() or chord_data.isSeventh():
        root = chord_data.root().name.replace('-', 'b').replace('#', '#')
        quality = chord_data.quality
        return f"{root}:{quality}" if quality not in ['major', 'minor'] else f"{root}:{'maj' if quality == 'major' else 'min'}"
    return "N"

def extract_segments(midi_path):
    chords = converter.parse(midi_path).chordify()
    return [(float(c.offset), float(c.offset + c.quarterLength), chord_to_label(c) if len(c.pitches) >= 3 else 'N')
            for c in chords.flat.getElementsByClass('Chord')]

def quantize_segments(segments, duration, frame_rate, label_to_index):
    n_frames = int(duration * frame_rate)
    labels = np.full(n_frames, label_to_index['N'])
    for start, end, label in segments:
        labels[int(start * frame_rate):int(end * frame_rate)] = label_to_index.get(label, label_to_index['N'])
    return labels

# The McGill dataset has a 24 bin chromagram, 12 chromagram and 12 bass chromagram, this imitates that behaviour
def compute_chroma(y, sr):
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    bass_chroma = librosa.feature.chroma_cqt(y=librosa.effects.harmonic(y), sr=sr)
    return np.vstack([chroma, bass_chroma]).T

def predict_chords(audio_path, model, device):
    y, sr = sf.read(audio_path)
    chroma = compute_chroma(to_mono(y), sr)
    chroma_tensor = torch.tensor(chroma, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        return model(chroma_tensor).argmax(dim=-1).squeeze(0).cpu().numpy()
    