"""Offline #249 experiment on saved 48 kHz audio. See docs/content_guard.md."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np


def quiet_prefix(audio, rate, text, signal, minimum):
    """Keep the original samples through the middle of a 100 ms quiet stretch."""
    words = re.findall(r"\w+", text.casefold())
    if signal is None or len(words) <= 5 or len(set(words)) != len(words):
        return audio
    start = max(signal + 1, minimum) * round(rate * .08)
    width = round(rate * .01)
    block = audio[start:start + 32 * width]
    if width < 1 or len(block) < 10 * width:
        return audio
    windows = block[:len(block) // width * width].reshape(-1, width)
    rms = np.sqrt(np.mean(windows ** 2, axis=1))
    gaps = np.flatnonzero(np.convolve((rms < .005).astype(int), np.ones(10), "valid") == 10)
    if not len(gaps):
        return audio
    end = start + (int(gaps[0]) + 5) * width
    if not np.any(np.abs(audio[end + 5 * width:]) > .05):
        return audio
    return audio[:end]


def has_extra_words(text, chunks, tokenize):
    expected = tokenize(text)
    observed = [word for chunk in chunks for word in tokenize(chunk["text"])]
    return bool(expected) and len(observed) > len(expected) and observed[:len(expected)] == expected


def replay_guard(audio, rate, text, chunks, signal, minimum):
    from whisper_tail_guard import _tokens, trim_unrequested_tail

    guarded = trim_unrequested_tail(audio, rate, text, chunks)
    if len(guarded) != len(audio) or signal is None:
        return guarded
    if not has_extra_words(text, chunks, _tokens):
        return audio
    return quiet_prefix(audio, rate, text, signal, minimum)


def digest(audio):
    return hashlib.sha256(audio.tobytes()).hexdigest()


def replay(root):
    from whisper_tail_guard import _tokens

    with (root / "triples.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    signals = json.loads((root / "signals.json").read_text())
    indexed = {entry["case"]: entry for entry in signals}
    if not rows or len(rows) != len(signals) or len(indexed) != len(rows):
        raise ValueError("Expected one recorded signal per case")

    direct = whisper = additional = 0
    with np.load(root / "audio.npz") as clips:
        for row in rows:
            key, text = row["case"], row["text"]
            if not re.fullmatch(r"[\w-]+", key) or key not in indexed:
                raise ValueError(f"Invalid or duplicate case: {key}")
            entry = indexed.pop(key)
            score = json.loads((root / "scores" / f"{key}.json").read_text())
            if score["case"] != key:
                raise ValueError(f"Score mismatch: {key}")
            chunks = score["words"]["chunks"]
            changed = score["guard_hash"] != score["base_hash"]
            path = root / "scores" / f"{key}.npy"
            if not path.exists() and key + "_base" not in clips:
                if changed or entry["signal"] is not None or has_extra_words(text, chunks, _tokens):
                    raise ValueError(f"Missing candidate waveform: {key}")
                continue

            audio = np.load(path) if path.exists() else clips[key + "_base"]
            if digest(audio) != score["base_hash"] or len(audio) != entry["base_samples"]:
                raise ValueError(f"Source mismatch: {key}")
            direct += 1
            result = replay_guard(audio, 48000, text, chunks, entry["signal"], entry["minimum"])
            if not changed and len(result) < len(audio):
                if not np.array_equal(audio[:len(result)], result):
                    raise ValueError(f"Changed samples: {key}")
                additional += 1
                print(f"{key}: {len(audio)/48000:.2f} s -> {len(result)/48000:.2f} s")
            elif digest(result) != score["guard_hash"]:
                raise ValueError(f"Guard mismatch: {key}")
            whisper += int(changed)
    print(f"{len(rows)} cases, {direct} waveforms replayed, {len(rows)-direct} checked by metadata")
    print(f"{whisper} Whisper trims, {additional} additional trims, {len(rows)-whisper-additional} unchanged")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    replay(parser.parse_args().evidence)
