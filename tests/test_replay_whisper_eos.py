"""Boundary and transcript checks for the experimental offline replay."""
from pathlib import Path
import runpy

import numpy as np
import pytest

replay = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "replay_whisper_eos.py"))
quiet_prefix = replay["quiet_prefix"]
has_extra_words = replay["has_extra_words"]
TEXT = "Please read all of these words"


def test_quiet_prefix_keeps_original_samples():
    audio = np.r_[np.full(48000, .15), np.zeros(6000), np.full(24000, .3)]
    result = quiet_prefix(audio, 48000, TEXT, 10, 8)
    assert len(result) == 50400
    assert np.array_equal(result, audio[:len(result)])
    assert quiet_prefix(audio, 48000, TEXT, None, 8) is audio
    assert quiet_prefix(audio, 48000, TEXT, 10, 18) is audio
    assert quiet_prefix(audio, 48000, "Wait!", 10, 8) is audio
    assert quiet_prefix(audio, 48000, "Go go with me to the park", 10, 8) is audio


@pytest.mark.parametrize("gap, tail", [(0, .3), (2800, .3), (6000, 0.)])
def test_keep_speech_without_quiet_gap_or_later_sound(gap, tail):
    audio = np.r_[np.full(48000, .15), np.zeros(gap), np.full(24000, tail)]
    assert quiet_prefix(audio, 48000, TEXT, 10, 8) is audio


@pytest.mark.parametrize("transcript, extra", [
    (TEXT, False),
    (TEXT + " um", True),
    ("Please read all of those words um", False),
    ("Please read all of these", False),
])
def test_require_complete_prefix_and_extra_words(transcript, extra):
    chunks = [{"text": word} for word in transcript.split()]
    assert has_extra_words(TEXT, chunks, str.split) is extra
    assert not has_extra_words("", chunks, str.split)
