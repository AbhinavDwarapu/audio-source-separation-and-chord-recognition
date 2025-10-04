import matplotlib.pyplot as plt
import torch

def plot_batch(batch_x, batch_y, sample_id=0):
    """
    Plots chromagram and its chord labels.
    
    Args:
        batch_x (Tensor): Input batch
        batch_y (Tensor): Corresponding labels
        sample_id (int): Sample ID
    """
    chroma = batch_x[sample_id, 0].T
    labels = batch_y[sample_id]

    plt.figure(figsize=(12, 5))
    plt.imshow(chroma, aspect='auto', origin='lower', cmap='viridis')
    plt.title(f'Chromagram with Chord Label Changes (Sample {sample_id})')
    plt.xlabel('Frame')
    plt.ylabel('Chroma Bin (0–23)')
    plt.colorbar()

    # Mark chord changes with dashed lines
    changes = (labels[1:] != labels[:-1]).nonzero(as_tuple=True)[0].tolist()
    for x in changes:
        plt.axvline(x, color='white', linestyle='--', linewidth=0.5)

    plt.tight_layout()
    plt.show()