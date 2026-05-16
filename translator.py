"""Перевод EN→RU через MarianMT (OPUS-MT)."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import List, Optional

import torch
from transformers import MarianMTModel, MarianTokenizer

logger = logging.getLogger(__name__)

# Дробление длинной строки на предложения / абзацы (без доп. зависимостей).
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass
class TranslatorConfig:
    """Параметры модели перевода."""

    model_name: str = "Helsinki-NLP/opus-mt-en-ru"
    device: str = "cuda"
    # Marian opus-mt-en-ru: max_position_embeddings = 512; длиннее — только чанками.
    max_input_tokens: int = 508
    max_output_tokens: int = 512


class TranslatorEngine:
    """Загружает Marian один раз и переводит строки."""

    def __init__(self, cfg: TranslatorConfig) -> None:
        self._cfg = cfg
        self._tokenizer: Optional[MarianTokenizer] = None
        self._model: Optional[MarianMTModel] = None

    def load(self) -> None:
        """Загружает токенизатор и модель на указанное устройство."""
        if self._model is not None:
            return
        logger.info("Загрузка переводчика: %s", self._cfg.model_name)
        self._tokenizer = MarianTokenizer.from_pretrained(self._cfg.model_name)
        self._model = MarianMTModel.from_pretrained(self._cfg.model_name)
        self._model.to(self._cfg.device)
        self._model.eval()

    def _effective_input_budget(self) -> int:
        assert self._tokenizer is not None
        cap = int(self._tokenizer.model_max_length)
        return max(32, min(int(self._cfg.max_input_tokens), cap - 4))

    def _encode_len(self, text: str) -> int:
        assert self._tokenizer is not None
        return len(
            self._tokenizer.encode(
                text,
                add_special_tokens=True,
                verbose=False,
            )
        )

    def _split_oversized_by_words(self, text: str, budget: int) -> List[str]:
        """Если одно предложение длиннее ``budget`` токенов — режем по словам."""
        assert self._tokenizer is not None
        words = text.split()
        chunks: List[str] = []
        cur: List[str] = []
        for w in words:
            candidate = " ".join(cur + [w]) if cur else w
            if self._encode_len(candidate) <= budget:
                cur.append(w)
                continue
            if cur:
                chunks.append(" ".join(cur))
                cur = []
            if self._encode_len(w) <= budget:
                cur = [w]
            else:
                chunks.extend(self._split_oversized_by_tokens(w, budget))
        if cur:
            chunks.append(" ".join(cur))
        return chunks

    def _split_oversized_by_tokens(self, text: str, budget: int) -> List[str]:
        """Один «токен» текста длиннее лимита (редко) — режем по id токенизатора."""
        assert self._tokenizer is not None
        ids = self._tokenizer.encode(text, add_special_tokens=False, verbose=False)
        if not ids:
            return [text] if text else []
        step = max(8, budget - 4)
        out: List[str] = []
        for i in range(0, len(ids), step):
            chunk_ids = ids[i : i + step]
            out.append(self._tokenizer.decode(chunk_ids, skip_special_tokens=True))
        return out

    def _split_into_units(self, text: str) -> List[str]:
        """Разбивает текст на части для Marian: сначала по предложениям, длинные — по словам/токенам.

        Один вызов ``generate`` на весь абзац у opus-mt-en-ru часто даёт сильно укороченный перевод;
        покадровый перевод предложений заметно полнее сохраняет смысл (см. обсуждение качества Marian).
        """
        parts = [p.strip() for p in _SENTENCE_SPLIT.split(text) if p and p.strip()]
        if not parts:
            return []
        budget = self._effective_input_budget()
        units: List[str] = []
        for s in parts:
            if self._encode_len(s) <= budget:
                units.append(s)
            else:
                units.extend(self._split_oversized_by_words(s, budget))
        return units

    def _translate_chunk(self, chunk: str) -> str:
        assert self._tokenizer is not None and self._model is not None
        max_in = self._effective_input_budget()
        max_out = min(
            int(self._cfg.max_output_tokens),
            int(self._tokenizer.model_max_length),
        )
        inputs = self._tokenizer(
            chunk,
            return_tensors="pt",
            truncation=True,
            max_length=max_in,
            verbose=False,
        ).to(self._cfg.device)
        with torch.no_grad():
            generated = self._model.generate(
                **inputs,
                max_length=max_out,
                num_beams=4,
            )
        return self._tokenizer.batch_decode(generated, skip_special_tokens=True)[0].strip()

    def translate(self, text: str) -> str:
        """Переводит английский текст на русский.

        Текст режется по предложениям (знаки конца + пробел / перевод строки); очень длинные
        предложения — по словам и при необходимости по субтокенам (лимит 512 токенов у Marian).
        Перевод **по предложениям**, а не целым абзацем в один вызов: у ``opus-mt-en-ru`` один длинный
        вход часто даёт сильно укороченный русский текст; покадровый режим полнее передаёт содержание.

        Args:
            text: Исходная строка на английском.

        Returns:
            Переведённый текст.
        """
        if self._tokenizer is None or self._model is None:
            raise RuntimeError("TranslatorEngine.load() должен быть вызван до translate().")
        stripped = text.strip()
        if not stripped:
            return ""
        units = self._split_into_units(stripped)
        if not units:
            return ""
        if len(units) > 1:
            logger.info("Перевод по частям: %s единиц (предложения / сегменты по лимиту Marian).", len(units))
        parts_ru = [self._translate_chunk(c) for c in units]
        out = " ".join(p for p in parts_ru if p).strip()
        logger.info("Перевод выполнен, длина результата: %s символов.", len(out))
        return out
