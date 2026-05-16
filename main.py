"""FastAPI-сервис: WAV (EN) → расшифровка → перевод → синтез RU (CosyVoice с клонированием или быстрый Silero)."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import torch
import yaml
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response

from asr import ASREngine, ASRConfig
from translator import TranslatorEngine, TranslatorConfig
from tts import TTSEngine, TTSConfig
from tts_silero import SileroTTSEngine, SileroTTSConfig
from utils import extract_first_n_seconds, save_bytes_to_wav, validate_input_wav

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.yaml"
AUDIO_FILES_DIR = BASE_DIR / "audio_files"

_processing_lock = threading.Lock()


def _save_generated_wav_background(audio_bytes: bytes) -> None:
    """Сохранение WAV из фоновой задачи (после попытки отправки ответа клиенту)."""
    try:
        _save_generated_wav(audio_bytes)
    except OSError as exc:
        logger.warning("Не удалось сохранить WAV в audio_files (фон): %s", exc)


def _log_pipeline_timing_background(
    asr_full_s: float,
    asr_ref_s: float,
    translate_s: float,
    tts_s: float,
    wav_bytes: int,
    engine: str,
) -> None:
    """Пишет в лог длительности этапов после отправки HTTP-ответа (не блокирует клиента)."""
    total = asr_full_s + asr_ref_s + translate_s + tts_s
    if asr_ref_s > 0.0:
        logger.info(
            "Статистика /process_audio (после ответа, engine=%s): распознавание полного входа %.2f с; "
            "распознавание эталона (CosyVoice) %.2f с; перевод %.2f с; генерация аудио %.2f с; "
            "сумма этапов %.2f с; размер WAV %s байт.",
            engine,
            asr_full_s,
            asr_ref_s,
            translate_s,
            tts_s,
            total,
            wav_bytes,
        )
    else:
        logger.info(
            "Статистика /process_audio (после ответа, engine=%s): распознавание %.2f с; перевод %.2f с; "
            "генерация аудио %.2f с; сумма этапов %.2f с; размер WAV %s байт.",
            engine,
            asr_full_s,
            translate_s,
            tts_s,
            total,
            wav_bytes,
        )


def _save_generated_wav(audio_bytes: bytes) -> Path:
    """Пишет сгенерированный WAV в ``audio_files`` (независимо от доставки клиенту)."""
    AUDIO_FILES_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    name = f"generated_{stamp}_{uuid.uuid4().hex[:8]}.wav"
    path = AUDIO_FILES_DIR / name
    path.write_bytes(audio_bytes)
    logger.info("Сохранён сгенерированный WAV: %s (%s байт)", path, len(audio_bytes))
    return path


def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _apply_cosyvoice_paths_from_config(tts_cfg: Dict[str, Any]) -> None:
    """Заполняет ``COSYVOICE_ROOT`` / ``COSYVOICE_MATCHA_PATH`` из ``tts.cosyvoice`` (непустые значения перезаписывают env)."""
    cc = tts_cfg.get("cosyvoice") or {}
    root = str(cc.get("root", "")).strip()
    matcha = str(cc.get("matcha_path", "")).strip()
    if root:
        os.environ["COSYVOICE_ROOT"] = root
        logger.info("COSYVOICE_ROOT задан из config.yaml: %s", root)
    if matcha:
        os.environ["COSYVOICE_MATCHA_PATH"] = matcha
        logger.info("COSYVOICE_MATCHA_PATH задан из config.yaml: %s", matcha)


CONFIG = _load_yaml(CONFIG_PATH)

DEVICE = str(CONFIG.get("device", "cuda"))
WHISPER_CFG = CONFIG.get("whisper", {})
TRANS_CFG = CONFIG.get("translator", {})
TTS_CFG_RAW = CONFIG.get("tts", {})
_apply_cosyvoice_paths_from_config(TTS_CFG_RAW)
AUDIO_CFG = CONFIG.get("audio", {})
SERVER_CFG = CONFIG.get("server", {})

LOCK_TIMEOUT = float(SERVER_CFG.get("lock_timeout_seconds", 60))
TEMP_PREFIX = str(SERVER_CFG.get("temp_dir_prefix", "tts_server_"))
REF_SECONDS = float(AUDIO_CFG.get("reference_duration_seconds", 10.0))
OUTPUT_SR = int(AUDIO_CFG.get("output_sample_rate", 16000))
EXPECTED_SR = int(AUDIO_CFG.get("expected_sample_rate", 16000))
EXPECTED_CH = int(AUDIO_CFG.get("expected_channels", 1))
EXPECTED_SUBTYPE = str(AUDIO_CFG.get("expected_subtype", "PCM_16"))

asr_engine = ASREngine(
    ASRConfig(
        model_size=str(WHISPER_CFG.get("model_size", "large-v3")),
        device=DEVICE,
        compute_type=str(WHISPER_CFG.get("compute_type", "float16")),
    )
)
translator_engine = TranslatorEngine(
    TranslatorConfig(
        model_name=str(TRANS_CFG.get("model_name", "Helsinki-NLP/opus-mt-en-ru")),
        device=DEVICE,
        max_input_tokens=int(TRANS_CFG.get("max_input_tokens", 508)),
        max_output_tokens=int(TRANS_CFG.get("max_output_tokens", 512)),
    )
)

TTS_ENGINE_NAME = str(TTS_CFG_RAW.get("engine", "cosyvoice")).lower().strip()
SILERO_CFG = TTS_CFG_RAW.get("silero") or {}


def _silero_speech_rate_from_config(raw: object | None) -> str | None:
    """Нормализует tts.silero.speech_rate: пусто / синонимы → None (обычный text=)."""
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if not s or s in {"none", "off", "default", "normal"}:
        return None
    return s


if TTS_ENGINE_NAME == "silero":
    tts_engine: TTSEngine | SileroTTSEngine = SileroTTSEngine(
        SileroTTSConfig(
            device=DEVICE,
            output_sample_rate=OUTPUT_SR,
            hub_language=str(SILERO_CFG.get("language", "ru")).strip() or "ru",
            hub_model_id=str(SILERO_CFG.get("hub_model_id", "v5_1_ru")),
            trust_repo=bool(SILERO_CFG.get("trust_repo", True)),
            speaker=str(SILERO_CFG.get("speaker", "xenia")),
            native_sample_rate=int(SILERO_CFG.get("native_sample_rate", 48000)),
            put_accent=bool(SILERO_CFG.get("put_accent", True)),
            put_yo=bool(SILERO_CFG.get("put_yo", True)),
            put_stress_homo=bool(SILERO_CFG.get("put_stress_homo", True)),
            put_yo_homo=bool(SILERO_CFG.get("put_yo_homo", True)),
            speech_rate=_silero_speech_rate_from_config(SILERO_CFG.get("speech_rate")),
        )
    )
else:
    tts_engine = TTSEngine(
        TTSConfig(
            model_id=str(TTS_CFG_RAW.get("model_id", "FunAudioLLM/Fun-CosyVoice3-0.5B-2512")),
            device=DEVICE,
            output_sample_rate=OUTPUT_SR,
        )
    )


app = FastAPI(title="EN→RU Voice Clone Pipeline", version="1.0.0")


@app.on_event("startup")
def _startup() -> None:
    """Грузит тяжёлые модели один раз при старте процесса."""
    logger.info(
        "Инициализация моделей ASR / перевод / TTS (%s)...",
        TTS_ENGINE_NAME,
    )
    AUDIO_FILES_DIR.mkdir(parents=True, exist_ok=True)
    asr_engine.load()
    translator_engine.load()
    tts_engine.load()
    logger.info("Готов к приёму запросов (tts.engine=%s).", TTS_ENGINE_NAME)


@app.post("/process_audio")
def process_audio(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., alias="file"),
) -> Response:
    """Принимает WAV (моно 16 kHz 16-bit EN), возвращает синтезированный RU WAV."""
    if file.content_type not in ("audio/wav", "audio/x-wav", "audio/wave", None):
        if file.content_type is not None:
            logger.warning("Неожиданный Content-Type: %s", file.content_type)

    tmp_root = tempfile.mkdtemp(prefix=TEMP_PREFIX)
    uploaded_path = Path(tmp_root) / "input.wav"
    reference_path = Path(tmp_root) / "reference.wav"

    try:
        raw = file.file.read()
        if not raw:
            raise HTTPException(status_code=400, detail={"error": "Пустой файл."})

        path_upload = save_bytes_to_wav(raw)
        try:
            shutil.move(path_upload, uploaded_path)
        except Exception:
            Path(path_upload).unlink(missing_ok=True)
            raise

        validate_input_wav(str(uploaded_path), EXPECTED_SR, EXPECTED_CH, EXPECTED_SUBTYPE)

        if TTS_ENGINE_NAME != "silero":
            extract_first_n_seconds(str(uploaded_path), str(reference_path), REF_SECONDS)
        else:
            logger.info("Режим silero: эталон для клонирования не строится (один проход ASR).")

        acquired = _processing_lock.acquire(timeout=LOCK_TIMEOUT)
        if not acquired:
            raise HTTPException(
                status_code=503,
                detail={
                    "error": "Сервер занят обработкой другого запроса.",
                    "retry_after_seconds": LOCK_TIMEOUT,
                },
            )

        try:
            t_stage = time.monotonic()
            english_full = asr_engine.transcribe(str(uploaded_path), language="en")
            asr_full_s = time.monotonic() - t_stage
            logger.info("Распознано (EN): %s", english_full)
            if TTS_ENGINE_NAME == "silero":
                english_prompt = ""
                asr_ref_s = 0.0
            else:
                t_stage = time.monotonic()
                english_prompt = asr_engine.transcribe(str(reference_path), language="en")
                asr_ref_s = time.monotonic() - t_stage

            t_stage = time.monotonic()
            russian_text = translator_engine.translate(english_full)
            translate_s = time.monotonic() - t_stage
            logger.info("Перевод (RU): %s", russian_text)

            if DEVICE.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()

            t_stage = time.monotonic()
            if TTS_ENGINE_NAME == "silero":
                logger.info("Запуск Silero TTS (быстрый режим без клонирования).")
                audio_bytes = tts_engine.synthesize(russian_text, "", "")
            else:
                logger.info(
                    "Запуск CosyVoice TTS (после этого в логе может быть пауза на минуты — LLM+вокодер)."
                )
                audio_bytes = tts_engine.synthesize(
                    russian_text,
                    str(reference_path),
                    english_prompt,
                )
            tts_s = time.monotonic() - t_stage
            background_tasks.add_task(
                _log_pipeline_timing_background,
                asr_full_s,
                asr_ref_s,
                translate_s,
                tts_s,
                len(audio_bytes),
                TTS_ENGINE_NAME,
            )
            background_tasks.add_task(_save_generated_wav_background, audio_bytes)
        finally:
            _processing_lock.release()

        headers = {"Content-Disposition": 'attachment; filename="output.wav"'}
        return Response(content=audio_bytes, media_type="audio/wav", headers=headers)

    except HTTPException:
        raise
    except ValueError as exc:
        logger.exception("Ошибка валидации или синтеза: %s", exc)
        return JSONResponse(status_code=400, content={"error": str(exc)})
    except Exception as exc:
        logger.exception("Внутренняя ошибка пайплайна: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"error": "Внутренняя ошибка сервера.", "detail": str(exc)},
        )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


@app.get("/health")
def health() -> Dict[str, str]:
    """Лёгкая проверка живости процесса."""
    return {"status": "ok", "tts_engine": TTS_ENGINE_NAME}
