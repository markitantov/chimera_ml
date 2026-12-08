"""Bounded min/max envelopes from source media using optional system FFmpeg."""

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any


def extract_waveform(path: str | Path, *, max_peaks: int = 2048) -> dict[str, Any]:
    """Decode the real first audio track, retaining its offset from video time zero.

    No PCM is sent to the browser. Decoder memory is bounded to one envelope bin;
    the optional system binaries are already used by the example media pipelines.
    Missing tools, unreadable media and missing audio produce explicit empty states.
    """
    import numpy as np

    if max_peaks < 1:
        raise ValueError("max_peaks must be positive.")

    empty = {"peaks": [], "duration": 0.0}
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        return {**empty, "status": "Audio preview requires FFmpeg and ffprobe on the server."}

    try:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
            capture_output=True,
            check=True,
            timeout=30,
        )
        metadata = json.loads(probe.stdout)
        streams = metadata.get("streams", [])
        video = next((stream for stream in streams if stream.get("codec_type") == "video"), {})
        audio = next((stream for stream in streams if stream.get("codec_type") == "audio"), None)
        container = metadata.get("format", {})
        raw_duration = container.get("duration", video.get("duration"))
        duration = float(raw_duration) if raw_duration not in (None, "N/A") else 0.0
        if not math.isfinite(duration) or duration <= 0:
            # Browser recordings can omit duration. Read the packet timestamps without decoding video.
            scan = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-nostdin",
                    "-i",
                    str(path),
                    "-map",
                    "0:v:0?",
                    "-map",
                    "0:a:0?",
                    "-c",
                    "copy",
                    "-f",
                    "null",
                    "-",
                    "-progress",
                    "pipe:1",
                    "-nostats",
                ],
                capture_output=True,
                check=True,
                timeout=30,
                text=True,
            )
            duration = max(
                (
                    int(value) / 1_000_000
                    for line in scan.stdout.splitlines()
                    for key, _, value in [line.partition("=")]
                    if key == "out_time_us" and value.isdigit()
                ),
                default=0,
            )
            if duration <= 0:
                return {**empty, "status": "Media duration is unavailable."}

        numerator, _, denominator = video.get("avg_frame_rate", "").partition("/")
        if numerator.isdigit() and denominator.isdigit() and int(numerator) > 0 and int(denominator) > 0:
            empty["fps"] = int(numerator) / int(denominator)

        if audio is None:
            return {**empty, "duration": duration, "status": "This video has no audio track."}

        origin = float(container.get("start_time", video.get("start_time", 0)))
        offset = float(audio.get("start_time", origin)) - origin
        audio_duration = float(audio.get("duration", duration))
        rate = 8000
        # Stream all samples through FFmpeg, then retain at most max_peaks bins.
        bin_size = max(1, math.ceil(max(duration, audio_duration, 1) * rate / max_peaks))
        peaks = []
        position = 0
        with subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(path),
                "-map",
                "0:a:0",
                "-vn",
                "-af",
                "aresample=8000:async=1",
                "-ac",
                "1",
                "-ar",
                str(rate),
                "-f",
                "f32le",
                "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ) as process:
            while chunk := process.stdout.read(bin_size * 4):
                signal = np.frombuffer(chunk, dtype="<f4")
                start = offset + position / rate
                end = offset + (position + len(signal)) / rate
                if end > 0 and start < duration:
                    signal = signal[
                        max(0, math.ceil(-start * rate)) : min(len(signal), math.ceil((duration - start) * rate))
                    ]
                    if signal.size:
                        peaks.append([max(0, start), min(duration, end), float(signal.min()), float(signal.max())])

                position += len(chunk) // 4

            if process.wait(timeout=30) != 0:
                return {**empty, "duration": duration, "status": "The source audio track could not be decoded."}

        return {
            **empty,
            "peaks": peaks,
            "duration": duration,
            "status": "Source audio · mono min/max envelope · amplitude",
        }
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {**empty, "status": f"Audio preview unavailable: {type(exc).__name__}."}
