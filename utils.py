"""Утилиты для работы с WAV: вырезка эталона, загрузка/сохранение байтов."""

from __future__ import annotations

import io
import logging
import os
import tempfile
from typing import BinaryIO, Tuple

import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)


def extract_first_n_seconds(input_wav: str, output_wav: str, n: float) -> None:
    """Сохраняет первые ``n`` секунд входного WAV в ``output_wav``.

    Если файл короче ``n`` секунд, копируется всё содержимое (после приведения к моно float32).

    Args:
        input_wav: Путь к входному WAV.
        output_wav: Путь к выходному WAV.
        n: Длительность эталона в секундах.
    """
    data, sr = sf.read(input_wav, dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    max_samples = int(max(n, 0.0) * sr)
    segment = data[: max_samples if max_samples > 0 else len(data)]
    sf.write(output_wav, segment, sr, subtype="PCM_16")


def load_wav_bytes(file: BinaryIO) -> np.ndarray:
    """Читает WAV из файлового объекта и возвращает моно ``float32`` PCM.

    Sample rate не меняется — используйте ``read_wav_with_sr`` если нужен SR.

    Args:
        file: Открытый бинарный поток (например ``UploadFile.file``).

    Returns:
        Одномерный массив амплитуд в диапазоне примерно [-1, 1].
    """
    data, _sr = read_wav_with_sr(file)
    return data


def read_wav_with_sr(file: BinaryIO) -> Tuple[np.ndarray, int]:
    """Читает WAV из потока; возвращает моно ``float32`` и частоту дискретизации."""
    raw = file.read()
    data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    return data, int(sr)


def save_bytes_to_wav(audio_bytes: bytes, suffix: str = ".wav") -> str:
    """Сохраняет сырые байты WAV во временный файл и возвращает путь."""
    fd, path = tempfile.mkstemp(prefix="upload_", suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as tmp:
            tmp.write(audio_bytes)
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        raise
    return path


def wav_bytes_from_float_mono(samples: np.ndarray, sample_rate: int) -> bytes:
    """Кодирует моно ``float32`` [-1, 1] в WAV PCM 16-bit mono (байты)."""
    clipped = np.clip(samples.astype(np.float32), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    sf.write(buf, pcm16, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def validate_input_wav(path: str, expected_sr: int, expected_ch: int, expected_subtype: str) -> None:
    """Логирует предупреждение, если формат не совпадает с ожидаемым."""
    info = sf.info(path)
    issues: list[str] = []
    if info.samplerate != expected_sr:
        issues.append(f"sample_rate={info.samplerate}, ожидалось {expected_sr}")
    if info.channels != expected_ch:
        issues.append(f"channels={info.channels}, ожидалось {expected_ch}")
    if info.subtype and expected_subtype and expected_subtype.upper() not in info.subtype.upper():
        issues.append(f"subtype={info.subtype}, ожидалось {expected_subtype}")
    if issues:
        logger.warning("Входной WAV может не соответствовать контракту API: %s", "; ".join(issues))
