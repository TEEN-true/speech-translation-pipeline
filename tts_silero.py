"""Быстрый TTS на русском через Silero (torch.hub), без клонирования голоса."""

from __future__ import annotations

import logging
import xml.sax.saxutils as xml_esc
from dataclasses import dataclass
from typing import Any, FrozenSet

import numpy as np
import torch

from utils import wav_bytes_from_float_mono

logger = logging.getLogger(__name__)

# Значения rate для SSML prosody (Silero v5, см. wiki SSML).
_SSML_PROSODY_RATES: FrozenSet[str] = frozenset(
    {"x-slow", "slow", "medium", "fast", "x-fast"},
)


@dataclass
class SileroTTSConfig:
    """Параметры Silero TTS (torch.hub, репозиторий snakers4/silero-models, см. models.yml)."""

    device: str = "cuda"
    output_sample_rate: int = 16000
    hub_language: str = "ru"
    hub_model_id: str = "v5_1_ru"
    trust_repo: bool = True
    speaker: str = "xenia"
    native_sample_rate: int = 48000
    put_accent: bool = True
    put_yo: bool = True
    put_stress_homo: bool = True
    put_yo_homo: bool = True
    # Скорость речи через SSML prosody (Silero): None / "" — обычный вызов с text= и put_*.
    # Иначе одно из: x-slow, slow, medium, fast, x-fast (обёртка <speak><prosody rate="…">…</prosody></speak>).
    speech_rate: str | None = None


class SileroTTSEngine:
    """Загружает Silero один раз; ``synthesize`` игнорирует эталонное аудио."""

    def __init__(self, cfg: SileroTTSConfig) -> None:
        self._cfg = cfg
        self._model: Any = None
        self._example_text: str = ""

    def load(self) -> None:
        if self._model is not None:
            return
        dev = torch.device("cuda")
        if self._cfg.device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA недоступна для Silero — используется CPU.")
            dev = torch.device("cpu")
        elif not self._cfg.device.startswith("cuda"):
            dev = torch.device("cpu")

        logger.info(
            "Загрузка Silero TTS: hub language=%s bundle=%s",
            self._cfg.hub_language,
            self._cfg.hub_model_id,
        )
        self._model, self._example_text = torch.hub.load(
            repo_or_dir="snakers4/silero-models",
            model="silero_tts",
            language=self._cfg.hub_language,
            speaker=self._cfg.hub_model_id,
            trust_repo=self._cfg.trust_repo,
        )
        self._model.to(dev)
        logger.info("Silero готов (голос в конфиге: %s).", self._cfg.speaker)

    def synthesize(
        self,
        text_ru: str,
        prompt_wav_path: str = "",
        reference_prompt_text_en: str = "",
    ) -> bytes:
        """Синтезирует русский текст фиксированным голосом Silero (эталон не используется)."""
        del prompt_wav_path, reference_prompt_text_en  # API совместим с CosyVoice
        if self._model is None:
            raise RuntimeError("SileroTTSEngine.load() должен быть вызван до synthesize().")
        stripped = text_ru.strip()
        if not stripped:
            raise ValueError("Пустой текст для синтеза.")

        sr_native = int(self._cfg.native_sample_rate)
        rate = (self._cfg.speech_rate or "").strip().lower()
        if rate in {"", "none", "off", "default", "normal"}:
            rate = ""

        with torch.inference_mode():
            if rate:
                if rate not in _SSML_PROSODY_RATES:
                    raise ValueError(
                        f"tts.silero.speech_rate: ожидалось одно из {sorted(_SSML_PROSODY_RATES)}, получено {rate!r}."
                    )
                inner = xml_esc.escape(stripped)
                ssml = f'<speak><prosody rate="{rate}">{inner}</prosody></speak>'
                logger.info("Silero TTS: SSML prosody rate=%s", rate)
                audio = self._model.apply_tts(
                    ssml_text=ssml,
                    speaker=self._cfg.speaker,
                    sample_rate=sr_native,
                )
            else:
                audio = self._model.apply_tts(
                    text=stripped,
                    speaker=self._cfg.speaker,
                    sample_rate=sr_native,
                    put_accent=self._cfg.put_accent,
                    put_yo=self._cfg.put_yo,
                    put_stress_homo=self._cfg.put_stress_homo,
                    put_yo_homo=self._cfg.put_yo_homo,
                )

        if isinstance(audio, torch.Tensor):
            wav = audio.detach().float().cpu().view(-1).numpy().astype(np.float32)
        else:
            wav = np.asarray(audio, dtype=np.float32).reshape(-1)

        target_sr = int(self._cfg.output_sample_rate)
        if sr_native != target_sr:
            try:
                import torchaudio

                t = torch.from_numpy(wav).unsqueeze(0)
                t = torchaudio.transforms.Resample(sr_native, target_sr)(t)
                wav = t.squeeze(0).numpy().astype(np.float32)
            except ImportError as exc:
                raise RuntimeError(
                    "Для ресемплинга Silero нужен torchaudio. Установите torchaudio."
                ) from exc

        out = wav_bytes_from_float_mono(wav, target_sr)
        logger.info("Silero TTS: длина WAV %s байт (sr=%s).", len(out), target_sr)
        return out
