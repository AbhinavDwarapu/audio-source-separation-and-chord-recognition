import torch
from torch import nn
from torch.utils.data import Dataset
import numpy as np

class ChordEstimator(nn.Module):
    def __init__(self, num_classes=25, lstm_hidden_size=96, lstm_num_layers=2, dropout_rate=0.4):
        super().__init__()

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)

        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.biLSTM = nn.LSTM(bidirectional=True, input_size=1536, hidden_size=lstm_hidden_size, num_layers=lstm_num_layers, batch_first=True, dropout=dropout_rate)

        self.fc = nn.Linear(lstm_hidden_size * 2, num_classes)
    
    def forward(self, x):
        x = self.dropout(self.relu(self.conv1(x)))
        x = self.dropout(self.relu(self.conv2(x)))

        # Reshape for LSTM input
        B, C, T, F = x.shape
        x = x.permute(0, 2, 1, 3).contiguous().view(B, T, C * F)

        x, _ = self.biLSTM(x)
        x = self.dropout(x)

        x = self.fc(x)
        return x

class BillboardChordDataset(Dataset):
    def __init__(self, billboard_set, frame_count=2458, label_to_index=None):
        self.dataset = billboard_set
        # Exclude the broken track ID 974
        self.track_ids = [tid for tid in billboard_set.track_ids if tid != "974"]
        self.n_frames = frame_count
        self.label_to_index = label_to_index or self._build_label_vocab()

    def _build_label_vocab(self):
        """Collect all unique chord labels in the dataset."""
        labels = set()
        for tid in self.track_ids:
            chords = self.dataset.track(tid).chords_majmin
            for label in chords.labels:
                labels.add(label)
        return {label: index for index, label in enumerate(sorted(labels))}

    def _quantize_chromagram(self, chromagram, duration):
        timestamps = chromagram[:, 0]
        features = chromagram[:, 1:]

        frame_times = np.linspace(0, duration, self.n_frames)
        quantized = np.zeros((self.n_frames, 24))

        for i, frame_time in enumerate(frame_times):
            index = np.argmin(np.abs(timestamps - frame_time))
            quantized[i] = features[index]
        return quantized
    def _quantize_chords(self, chords, duration):
        """
        chords: ChordData retrieved from mirdata
        duration: total duration of the track in seconds
        Returns:
            frame_labels: np.ndarray of shape (n_frames,), each element is an int index
        """
        frame_times = np.linspace(0, duration, self.n_frames)
        frame_labels = np.zeros(self.n_frames, dtype=np.int64)

        intervals = chords.intervals
        labels = chords.labels

        for (start, end), label in zip(intervals, labels):
            label_index = self.label_to_index.get(label, 0)
            for i, frame_time in enumerate(frame_times):
                if start <= frame_time < end:
                    frame_labels[i] = label_index

        return frame_labels

    def __len__(self):
        return len(self.track_ids)

    def __getitem__(self, index):
        track = self.dataset.track(self.track_ids[index])

        # Get duration from last chroma timestamp
        duration = track.chroma[-1, 0]

        chroma = self._quantize_chromagram(track.chroma, duration)
        chord_labels = self._quantize_chords(track.chords_majmin, duration)

        chroma_tensor = torch.tensor(chroma, dtype=torch.float32).unsqueeze(0)
        label_tensor = torch.tensor(chord_labels, dtype=torch.long)

        return chroma_tensor, label_tensor
    
def build_label_to_index(dataset):
    label_set = set()
    # Remove broken track 974
    for tid in dataset.track_ids:
        if tid == "974": 
            continue
        chords = dataset.track(tid).chords_majmin
        label_set.update(chords.labels)
    return {label: index for index, label in enumerate(sorted(label_set))}

