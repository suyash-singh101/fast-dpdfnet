"""Tests for the clearer error messages _read_wav gives on bad input (issue #6)."""

import pytest

from fast_dpdfnet.cli import _read_wav
from fast_dpdfnet.streamer import FastDPDFNet


def test_read_wav_on_a_non_wav_file_points_at_ffmpeg(tmp_path):
    not_wav = tmp_path / "voice.opus"
    not_wav.write_bytes(b"OggS\x00not a real opus file either, just not RIFF")

    with pytest.raises(ValueError, match="ffmpeg"):
        _read_wav(not_wav)


def test_read_wav_on_8_bit_pcm_reports_the_bit_depth_and_ffmpeg(tmp_path):
    import wave

    bad = tmp_path / "8bit.wav"
    with wave.open(str(bad), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(16000)
        w.writeframes(b"\x80" * 160)

    with pytest.raises(ValueError, match="8-bit"):
        _read_wav(bad)


def test_unsupported_sample_rate_error_points_at_ffmpeg():
    import numpy as np

    class _UninitializedStreamer(FastDPDFNet):
        def __init__(self):
            pass  # the sample_rate check runs before anything needing a real model is touched

    with pytest.raises(ValueError, match="ffmpeg"):
        _UninitializedStreamer().process_batch(np.zeros((1, 160), dtype=np.float32), [None], sample_rate=48000)
