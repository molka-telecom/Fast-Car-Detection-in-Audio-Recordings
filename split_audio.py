import os
import wave
import struct

INPUT_FILE = "20251224_000002.wav"
OUTPUT_DIR = "segments_6h"
SEGMENT_DURATION = 30

os.makedirs(OUTPUT_DIR, exist_ok=True)

with wave.open(INPUT_FILE, 'r') as wav:
    sr = wav.getframerate()
    n_channels = wav.getnchannels()
    sampwidth = wav.getsampwidth()
    total_frames = wav.getnframes()
    total_seconds = total_frames / sr
    frames_per_segment = sr * SEGMENT_DURATION

    print(f"Fichier: {INPUT_FILE}")
    print(f"Duree totale: {total_seconds/3600:.1f} heures")
    print(f"Sample rate: {sr} Hz")
    print(f"Segments de {SEGMENT_DURATION}s a generer: {int(total_seconds/SEGMENT_DURATION)}")

    segment_idx = 0
    while True:
        frames = wav.readframes(frames_per_segment)
        if not frames:
            break
        from datetime import datetime, timedelta
        base_time = datetime(2025, 12, 24, 0, 0, 2)
        t = base_time + timedelta(seconds=segment_idx * SEGMENT_DURATION)
        filename = t.strftime("%Y%m%d_%H%M%S") + ".wav"
        filepath = os.path.join(OUTPUT_DIR, filename)
        with wave.open(filepath, 'w') as out:
            out.setnchannels(n_channels)
            out.setsampwidth(sampwidth)
            out.setframerate(sr)
            out.writeframes(frames)
        segment_idx += 1
        if segment_idx % 100 == 0:
            print(f"{segment_idx} segments generes...")

print(f"Termine ! {segment_idx} segments dans {OUTPUT_DIR}/")