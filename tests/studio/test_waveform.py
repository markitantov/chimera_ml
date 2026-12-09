"""Real media decoding and bounded waveform transport."""

import shutil
import subprocess
from pathlib import Path

import pytest

from chimera_ml.studio.waveform import extract_waveform


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Optional system FFmpeg")
def test_real_audio_envelope_matches_media_duration_and_is_bounded():
    waveform = extract_waveform("examples/oragen/samples/demo/m_21.mp4", max_peaks=128)
    assert 0 < len(waveform["peaks"]) <= 128
    assert any(low != high for _, _, low, high in waveform["peaks"])
    assert all(0 <= start < end <= waveform["duration"] for start, end, _, _ in waveform["peaks"])
    assert waveform["duration"] == pytest.approx(4.12, abs=0.05)
    assert waveform["fps"] == 25


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Optional system FFmpeg")
def test_absent_audio_has_explicit_empty_state(tmp_path: Path):
    video = tmp_path / "silent.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=size=32x32:rate=10:duration=1", "-an", str(video)],
        check=True,
    )
    waveform = extract_waveform(video)
    assert waveform["peaks"] == []
    assert "no audio track" in waveform["status"]
    assert waveform["fps"] == 10


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Optional system FFmpeg")
def test_audio_timestamp_offset_is_preserved(tmp_path: Path):
    video = tmp_path / "offset.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=size=32x32:rate=10:duration=4",
            "-itsoffset",
            "1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2",
            "-c:a",
            "aac",
            str(video),
        ],
        check=True,
    )
    waveform = extract_waveform(video, max_peaks=128)
    assert waveform["peaks"][0][0] == pytest.approx(1, abs=0.05)
    assert waveform["peaks"][-1][1] < waveform["duration"]


def test_missing_decoder_has_honest_empty_state(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    waveform = extract_waveform("anything.mp4")
    assert waveform["peaks"] == []
    assert "requires FFmpeg" in waveform["status"]
    assert "fps" not in waveform


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Optional system FFmpeg")
def test_audio_before_first_video_frame_uses_media_origin(tmp_path: Path):
    video = tmp_path / "video-starts-later.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=duration=3",
            "-itsoffset",
            "1",
            "-f",
            "lavfi",
            "-i",
            "color=size=32x32:rate=10:duration=2",
            "-fps_mode",
            "passthrough",
            "-c:a",
            "aac",
            str(video),
        ],
        check=True,
    )
    waveform = extract_waveform(video, max_peaks=128)
    assert waveform["duration"] == pytest.approx(3)
    assert waveform["peaks"][0][0] == 0
    assert waveform["peaks"][0][0] == 0
    assert waveform["peaks"][-1][1] == pytest.approx(3)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Optional system FFmpeg")
def test_webm_without_duration_builds_waveform_from_packet_timestamps(tmp_path: Path):
    video = tmp_path / "live.webm"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            "examples/oragen/samples/demo/m_21.mp4",
            "-t",
            "1.5",
            "-vf",
            "scale=96:-2",
            "-c:v",
            "libvpx",
            "-c:a",
            "libopus",
            "-live",
            "1",
            str(video),
        ],
        check=True,
    )
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)],
        capture_output=True,
        check=True,
        text=True,
    )
    assert probe.stdout.strip() == "N/A"
    waveform = extract_waveform(video, max_peaks=128)
    assert waveform["duration"] == pytest.approx(1.5, abs=0.1)
    assert 0 < len(waveform["peaks"]) <= 128
    assert any(low != high for _, _, low, high in waveform["peaks"])
    assert waveform["peaks"][-1][1] == pytest.approx(waveform["duration"], abs=0.05)
