import os
import yaml
import soundfile as sf
import numpy as np
import librosa
from spleeter.separator import Separator
import mir_eval


def load_metadata(metadata_path):
    with open(metadata_path, 'r') as f:
        return yaml.safe_load(f)

def to_mono(audio):
    return audio.mean(axis=1) if audio.ndim > 1 else audio

def normalize(audio):
    return audio / (np.max(np.abs(audio)) + 1e-8)

# Structured from the Slakh dataset metadata.yaml files
def find_stem_mapping(metadata, targets):
    mapping = {}
    for stem_id, info in metadata.get('stems', {}).items():
        inst_class = info.get('inst_class', '').lower()
        instrument = info.get('instrument', '').lower()
        for target in targets:
            if (target in inst_class or target in instrument) and target not in mapping:
                mapping[target] = f"{stem_id}.wav"
                break
    return mapping

def resample_to_target_sr(audio_path, target_sr=44100):
    audio, sr = sf.read(audio_path)
    if sr != target_sr:
        audio = librosa.resample(audio.T, orig_sr=sr, target_sr=target_sr).T
        new_path = audio_path.replace('.wav', '_resampled.wav')
        sf.write(new_path, audio, target_sr)
        return new_path
    return audio_path

def evaluate_track(track_dir):
    mix_path = os.path.join(track_dir, 'mix.wav')
    stems_path = os.path.join(track_dir, 'stems')
    metadata_path = os.path.join(track_dir, 'metadata.yaml')
    sdr_results = []

    if not (os.path.exists(mix_path) and os.path.exists(metadata_path)):
        return

    mix_path = resample_to_target_sr(mix_path)
    metadata = load_metadata(metadata_path)
    spleeter_targets = ['bass', 'drums', 'piano', 'vocals', 'other']
    stem_mapping = find_stem_mapping(metadata, spleeter_targets)

    separator = Separator('spleeter:5stems', multiprocess=False)
    separator.separate_to_file(mix_path, track_dir)
    spleeter_dir = os.path.join(track_dir, 'mix')

    for target in spleeter_targets:
        if target not in stem_mapping:
            continue

        spleeter_file = os.path.join(spleeter_dir, f'{target}.wav')
        generated_file = os.path.join(stems_path, stem_mapping[target])

        if not (os.path.exists(spleeter_file) and os.path.exists(generated_file)):
            continue

        generated_audio, generated_sr = sf.read(generated_file)
        spleeter_audio, spleeter_sr = sf.read(spleeter_file)

        if spleeter_sr != generated_sr:
            spleeter_audio = librosa.resample(spleeter_audio.T, orig_sr=spleeter_sr, target_sr=generated_sr).T

        min_len = min(len(generated_audio), len(spleeter_audio))
        generated_audio = normalize(to_mono(generated_audio[:min_len]))[None, :]
        spleeter_audio = normalize(to_mono(spleeter_audio[:min_len]))[None, :]

        sdr, _, _, _ = mir_eval.separation.bss_eval_sources(generated_audio, spleeter_audio)

        print(f"  {target.capitalize()}: SDR={sdr[0]:.2f} dB")

        sdr_results.append({
            'track': os.path.basename(track_dir),
            'stem': target,
            'sdr': float(sdr[0]),
        })
        return sdr_results
