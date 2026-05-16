"""Транскрипция через faster-whisper (large-v3)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from faster_whisper import WhisperModel

logger = logging.getLogger(__name__)


@dataclass
class ASRConfig:
    """Параметры загрузки Whisper."""

    model_size: str = "large-v3"
    device: str = "cuda"
    compute_type: str = "float16"


class ASREngine:
    """Обёртка над ``WhisperModel`` с ленивой загрузкой на GPU."""

    def __init__(self, cfg: ASRConfig) -> None:
        self._cfg = cfg
        self._model: Optional[WhisperModel] = None

    def load(self) -> None:
        """Загружает модель на устройство (вызывать один раз при старте приложения)."""
        if self._model is not None:
            return
        logger.info(
            "Загрузка Whisper: model_size=%s device=%s compute_type=%s",
            self._cfg.model_size,
            self._cfg.device,
            self._cfg.compute_type,
        )
        self._model = WhisperModel(
            self._cfg.model_size,
            device=self._cfg.device,
            compute_type=self._cfg.compute_type,
        )

    def transcribe(self, audio_path: str, language: str = "en") -> str:
        """Транскрибирует файл ``audio_path`` и возвращает сырую текстовую строку.

        Args:
            audio_path: Путь к WAV (или другому поддерживаемому ffmpeg формату).
            language: Код языка для подсказки модели (по умолчанию английский).

        Returns:
            Распознанный текст без дополнительной пунктуации форматирования.
        """
        if self._model is None:
            raise RuntimeError("ASREngine.load() должен быть вызван до transcribe().")
        segments, _info = self._model.transcribe(
            audio_path,
            language=language,
            beam_size=5,
            vad_filter=True,
        )
        parts = [s.text.strip() for s in segments if s.text]
        text = " ".join(parts).strip()
        logger.info("ASR завершена, длина текста: %s символов.", len(text))
        return text
