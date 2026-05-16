"""CosyVoice3: синтез речи с zero-shot клонированием (официальный ``AutoModel``).

Официальный пример: ``cosyvoice.cli.cosyvoice.AutoModel`` и метод ``inference_zero_shot``.
Класс ``CosyVoice`` из корня пакета может отсутствовать — используется поддерживаемый API репозитория FunAudioLLM.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from dataclasses import dataclass
from typing import List

import numpy as np
import torch

from utils import wav_bytes_from_float_mono

logger = logging.getLogger(__name__)

# Префикс подсказки для CosyVoice3 zero-shot (см. example.py в репозитории CosyVoice).
COSYVOICE3_PROMPT_PREFIX = "You are a helpful assistant.<|endofprompt|>"


@dataclass
class TTSConfig:
    """Параметры сервиса синтеза."""

    model_id: str
    device: str = "cuda"
    output_sample_rate: int = 16000


class TTSEngine:
    """Загружает CosyVoice3 и выполняет синтез с ``prompt_wav``."""

    def __init__(self, cfg: TTSConfig) -> None:
        self._cfg = cfg
        self._model = None

    def load(self) -> None:
        """Скачивает веса при необходимости и инициализирует ``AutoModel``."""
        if self._model is not None:
            return
        self._ensure_optional_paths()
        from huggingface_hub import snapshot_download

        from cosyvoice.cli.cosyvoice import AutoModel

        logger.info("Загрузка CosyVoice3 из Hugging Face Hub: %s", self._cfg.model_id)
        model_dir = snapshot_download(repo_id=self._cfg.model_id)
        logger.info("Каталог модели CosyVoice: %s", model_dir)
        self._model = AutoModel(model_dir=model_dir)

    def synthesize(
        self,
        text_ru: str,
        prompt_wav_path: str,
        reference_prompt_text_en: str,
    ) -> bytes:
        """Синтезирует русский текст голосом из ``prompt_wav_path``.

        CosyVoice3 zero-shot ожидает текст содержимого эталонного аудио (на английском)
        с системным префиксом; см. ``COSYVOICE3_PROMPT_PREFIX``.

        Args:
            text_ru: Текст для озвучки на русском.
            prompt_wav_path: WAV первых N секунд исходной записи (эталон тембра).
            reference_prompt_text_en: Распознанный с Whisper текст эталонного фрагмента.

        Returns:
            Байты WAV PCM mono 16-bit с частотой ``output_sample_rate`` из конфигурации.
        """
        if self._model is None:
            raise RuntimeError("TTSEngine.load() должен быть вызван до synthesize().")
        stripped_ru = text_ru.strip()
        if not stripped_ru:
            raise ValueError("Пустой текст для синтеза.")

        prompt_body = reference_prompt_text_en.strip()
        if not prompt_body:
            prompt_body = "Reference speech."
            logger.warning(
                "Пустой транскрипт эталона — используется заглушка для prompt-текста CosyVoice."
            )

        prompt_full = f"{COSYVOICE3_PROMPT_PREFIX}{prompt_body}"

        logger.info(
            "CosyVoice inference_zero_shot: RU=%s символов, эталон WAV=%s",
            len(stripped_ru),
            prompt_wav_path,
        )
        t0 = time.monotonic()
        chunks: List[torch.Tensor] = []
        for idx, item in enumerate(
            self._model.inference_zero_shot(
                stripped_ru,
                prompt_full,
                prompt_wav_path,
                stream=False,
            )
        ):
            chunks.append(item["tts_speech"])
            if idx == 0:
                logger.info(
                    "CosyVoice: первый аудиочанк за %.1f с (дальше может идти ресемплинг).",
                    time.monotonic() - t0,
                )

        logger.info(
            "CosyVoice: всего чанков=%s, inference за %.1f с.",
            len(chunks),
            time.monotonic() - t0,
        )

        if not chunks:
            raise RuntimeError("CosyVoice не вернул аудиочанков.")

        waveform = torch.cat([_to_mono_1d(t) for t in chunks], dim=-1)
        sr_model = int(getattr(self._model, "sample_rate", 24000))

        waveform_batched = waveform.unsqueeze(0)
        target_sr = int(self._cfg.output_sample_rate)
        if sr_model != target_sr:
            try:
                import torchaudio
            except ImportError as exc:
                raise RuntimeError(
                    "Для ресемплинга нужен torchaudio; установите пакет torchaudio."
                ) from exc
            waveform_batched = torchaudio.transforms.Resample(sr_model, target_sr)(waveform_batched)

        mono = waveform_batched.squeeze(0).detach().cpu().numpy().astype(np.float32)

        return wav_bytes_from_float_mono(mono, target_sr)

    def _ensure_optional_paths(self) -> None:
        """Добавляет в ``sys.path`` корень репозитория CosyVoice и при необходимости Matcha-TTS."""
        root = os.environ.get("COSYVOICE_ROOT")
        if root and root not in sys.path:
            sys.path.insert(0, root)

        matcha = os.environ.get("COSYVOICE_MATCHA_PATH")
        if matcha and matcha not in sys.path:
            sys.path.append(matcha)


def _to_mono_1d(t: torch.Tensor) -> torch.Tensor:
    """Приводит тензор речи к форме ``[samples]``."""
    x = t
    if x.dim() == 2:
        if x.size(0) == 1:
            x = x.squeeze(0)
        else:
            x = x.mean(dim=0)
    elif x.dim() > 2:
        x = x.reshape(-1)
    return x
