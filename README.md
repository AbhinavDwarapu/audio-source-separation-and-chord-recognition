# Audio Source Separation and Chord Recognition with Deep Learning

This project explores two key tasks in Music Information Retrieval (MIR): source separation and chord recognition. The first component uses Spleeter, a pre-trained UNet model, to separate audio mixes into five stems (vocals, drums, bass, piano, and other) and evaluates performance on the BabySlakh dataset. The second component implements a CNN-BiLSTM model called ChordEstimator for chord recognition from chromagrams, trained on the McGill Billboard dataset. The project also investigates combining these systems by applying chord recognition to separated stems, though results show challenges due to dataset limitations and the nature of percussive vs. harmonic content.

This project requires Python 3.8.10 to ensure all the dependencies work together. The list of dependencies are in `requirements.txt` and can be installed by:

```bash
pip install -r requirements.txt
```

The files in this repo are split into helper files and a main `cwk.ipynb`.

```
├── chord_recognition
│   ├── model.py - contains the model and dataloader functions
│   ├── plot.py - contain plotting functions for matplotlib plots
│   └── train.py - contains the train and evaluation loop for the model
├── source_separation
│   └── eval_spleeter.py contains Spleeter evaluation functions
├── eval_chord.py - contains the combined evaluation functions
└── cwk.ipynb - main file that runs the entire code
```

## Note on python packages

`mirdata` and `spleeter` have bugs that make them fail to install on later versions of Python. TensorFlow is also a required dependency as Spleeter requires it, this repo itself does not use any TensorFlow code and requires PyTorch for deep learning.

## QMUL Coursework

This project was originally submitted as coursework for ECS7013P Deep Learning for Music and Audio, investigating the combination of source separation and chord recognition.