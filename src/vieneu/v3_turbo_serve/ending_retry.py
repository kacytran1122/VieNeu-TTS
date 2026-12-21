"""Experimental offline resampling for late Turbo stops."""
import re

import numpy as np
import torch


def retry_start(text, probabilities):
    words = re.findall(r"\w+", text.casefold())
    if not words or len(set(words)) != len(words):
        return None
    # The last frame already won EOS. Allow six frames for a normal finish.
    signal = next((i for i, p in enumerate(probabilities[:-1]) if p >= 0.10), None)
    if signal is None or signal < 4 or len(probabilities) - 1 - signal <= 6:
        return None
    return signal - 4


def quiet_end(audio, sample_rate):
    # Each Turbo frame covers 80 ms. Check both frames independently.
    width = round(sample_rate * 0.08)
    if width < 1 or len(audio) < 2 * width or not np.isfinite(audio).all():
        return False
    tail = audio[-2 * width:].astype(np.float64).reshape(2, width)
    return bool(np.any(audio) and (np.mean(tail ** 2, axis=1) < 1e-4).all())


def qualifying_endings(endings):
    # The signal occurs four frames after the prefix. Include the EOS frame.
    # Generate 12 steps so a capped row cannot count as an 11-frame stop.
    return sorted((len(c), i) for i, c in enumerate(endings) if 3 <= len(c) <= 11)


def select_ending(prefix, endings, minimum, decode, sample_rate):
    votes = qualifying_endings(endings)
    if len(votes) < 9:
        return None
    middle = len(votes) // 2
    for index in sorted(range(len(votes)), key=lambda i: abs(i - middle)):
        length, row = votes[index]
        if len(prefix) + length < minimum:
            continue
        candidate = torch.cat((prefix, endings[row]))
        if quiet_end(decode(candidate), sample_rate):
            return candidate
    return None


def confirm(prefix, first, second, minimum, decode, rate):
    a, b = qualifying_endings(first), qualifying_endings(second)
    if len(first) != 12 or len(second) != 12 or len(a) != 8 or len(b) not in (7, 8):
        return None
    x, y = a[len(a)//2], b[len(b)//2]
    if abs(x[0] - y[0]) > 1 or len(prefix) + min(x[0], y[0]) < minimum:
        return None
    if any(not 3 <= len(item) <= 12 for group in (first, second) for item in group):
        return None
    left = torch.cat((prefix, first[x[1]]))
    right = torch.cat((prefix, second[y[1]]))
    if not quiet_end(decode(left), rate) or not quiet_end(decode(right), rate):
        return None
    # Continuing speech in the longer samples can signal a mid-sentence pause.
    for group in (first, second):
        capped = [c for c in group if len(c) == 12]
        quiet = sum(quiet_end(decode(torch.cat((prefix, c))), rate) for c in capped)
        if 2 * quiet <= len(capped):
            return None
    return left
