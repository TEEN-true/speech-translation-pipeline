# Сервер EN→RU с клонированием голоса

FastAPI-сервис принимает WAV с английской речью, распознаёт текст (**faster-whisper large-v3**), переводит на русский (**Helsinki-NLP/opus-mt-en-ru**), синтезирует русскую речь.

**Режим TTS** задаётся в `config.yaml` → `tts.engine`:

- **`cosyvoice`** — **CosyVoice3**, zero-shot: голос по первым **10 секундам** входного WAV (тяжёлые веса, долго).
- **`silero`** — **Silero v5** (пакет вроде `v5_1_ru` через `torch.hub`): фиксированный голос из конфига, **без клонирования**, заметно быстрее и проще в эксплуатации (не нужен клон CosyVoice и переменные `COSYVOICE_*`).

Одновременно обрабатывается **один** запрос: доступ к GPU защищён блокировкой с таймаутом (см. `config.yaml`).

## API

| Метод | Путь | Описание |
|--------|------|-----------|
| `POST` | `/process_audio` | `multipart/form-data`, поле **`file`** — WAV (ожидается mono, 16 kHz, 16-bit). Ответ: WAV `audio/wav`. |
| `GET` | `/health` | Проверка, что процесс жив. |

## Требования

- **GPU** с CUDA и достаточным объёмом VRAM (для **CosyVoice** ориентир ~12 GB; для **Silero** хватит меньше; при нехватке VRAM в `config.yaml` можно сменить `whisper.compute_type` на `int8`).
- **Python** **3.10+ обязателен**, если вы ставите зависимости из `CosyVoice/requirements.txt` (например, `gradio==5.4.0` не поддерживает Python 3.9).
- Для режима **`cosyvoice`** может понадобиться клон CosyVoice и системные зависимости из их README.

## Установка зависимостей

1. Перейти в каталог сервера и создать виртуальное окружение:

```bash
cd server
python -m venv .venv
```

2. Активировать окружение:

- **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`
- **Linux/macOS:** `source .venv/bin/activate`

3. Обновить pip и установить зависимости из файла проекта:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

4. **PyTorch с CUDA** лучше ставить отдельно под вашу версию CUDA с официальной страницы: https://pytorch.org/ (затем при необходимости переустановите совместимый `torchaudio`).

5. **Режим `silero`**: достаточно зависимостей из **`server/requirements.txt`** (в т.ч. `torch`, `omegaconf`); при первом запуске `torch.hub` скачает веса Silero.

6. **Режим `cosyvoice` — почему не работает `pip install git+…`**

В корне репозитория [FunAudioLLM/CosyVoice](https://github.com/FunAudioLLM/CosyVoice) **нет** `setup.py` и **нет** `pyproject.toml`, то есть это не оформленный pip-пакет. Команда `pip install git+https://github.com/FunAudioLLM/CosyVoice.git` после клона завершается ошибкой вида: *neither 'setup.py' nor 'pyproject.toml' found*.

Официально предлагается **клонировать репозиторий с субмодулями** и ставить зависимости из **их** `requirements.txt`:

```bash
git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git
cd CosyVoice
# Если субмодули не подтянулись — повторять до успеха:
git submodule update --init --recursive
```

Дальше в **том же venv**, где уже стоят зависимости `server/requirements.txt`, установите зависимости CosyVoice (или используйте отдельное окружение и объедините списки вручную — возможны конфликты версий):

```bash
pip install -r requirements.txt
```

(Файл `requirements.txt` здесь — из каталога **CosyVoice**, не из `server`.)

7. Подключить CosyVoice к серверу — **один из вариантов** (только при `tts.engine: cosyvoice`):

- **Через `config.yaml`**: в блоке **`tts.cosyvoice`** задайте **`root`** (корень клона) и при необходимости **`matcha_path`**. При старте приложения они копируются в переменные окружения `COSYVOICE_ROOT` / `COSYVOICE_MATCHA_PATH` (непустые значения из файла **перезаписывают** уже заданные в среде для этого процесса).
- **Через переменные окружения** в терминале (как раньше), если в YAML пути пустые — см. ниже.

- **`COSYVOICE_ROOT`** — абсолютный путь к **корню** клонированного репозитория (где лежит пакет `cosyvoice`). Сервер добавляет его в `sys.path` при загрузке TTS.
- **`COSYVOICE_MATCHA_PATH`** (при ошибках импорта Matcha) — путь к `third_party/Matcha-TTS` внутри того же клона.

Примеры:

- **Windows (PowerShell):**

```powershell
$env:COSYVOICE_ROOT = "C:\path\to\CosyVoice"
$env:COSYVOICE_MATCHA_PATH = "C:\path\to\CosyVoice\third_party\Matcha-TTS"
```

- **Linux/macOS:**

```bash
export COSYVOICE_ROOT=/path/to/CosyVoice
export COSYVOICE_MATCHA_PATH=/path/to/CosyVoice/third_party/Matcha-TTS
```

Альтернатива: задать **`PYTHONPATH`** на корень репозитория CosyVoice вместо `COSYVOICE_ROOT`.

При первом запуске модели с Hugging Face скачаются в локальный кэш. Для закрытых или ограниченных моделей может понадобиться `HF_TOKEN`.

## Настройка

Файл **`config.yaml`** в этом же каталоге задаёт:

- устройство (`cuda` / при необходимости замените на `cpu` только для отладки);
- **`tts.engine`**: `silero` (быстро, без клонирования) или `cosyvoice` (клонирование голоса);
- для **CosyVoice**: `tts.model_id` на Hugging Face, пути **`tts.cosyvoice.root`** / **`matcha_path`** (или переменные окружения), длительность эталона `audio.reference_duration_seconds`;
- для **Silero**: блок **`tts.silero`** — см. раздел **Silero (`tts.silero`)** ниже;
- частоту дискретизации выходного WAV `audio.output_sample_rate`;
- таймаут ожидания блокировки обработки (секунды).

### Silero (`tts.silero`)

Режим **`tts.engine: silero`** использует [Silero TTS](https://github.com/snakers4/silero-models) через **`torch.hub.load(..., model='silero_tts')`**. Устройство вычислений совпадает с **`device`** в корне `config.yaml` (отдельного GPU только для Silero в конфиге нет).

| Параметр | Тип | По умолчанию | Назначение |
|----------|-----|--------------|------------|
| **`language`** | строка | `ru` | Язык каталога в [`models.yml`](https://github.com/snakers4/silero-models/blob/master/models.yml): с какого раздела брать **`hub_model_id`**. Должен совпадать с языком пакета (для `v5_1_ru` — `ru`). |
| **`hub_model_id`** | строка | `v5_1_ru` | Идентификатор **пакета весов** в Hub (тот же смысл, что аргумент `speaker` у `torch.hub.load` в примерах Silero: `speaker='v5_ru'` и т.п.). |
| **`trust_repo`** | bool | `true` | Параметр **`trust_repo`** у `torch.hub.load`: доверять репозиторию при первой загрузке. Значение `false` часто мешает подтянуть код/веса с GitHub. |
| **`speaker`** | строка | `xenia` | **Голос внутри пакета** — аргумент `apply_tts(..., speaker=...)`. Не путать с `hub_model_id`. Допустимые имена зависят от пакета (см. ниже). |
| **`native_sample_rate`** | int | `48000` | Частота дискретизации **синтеза** в `apply_tts(..., sample_rate=...)`. Должна быть из списка, указанного для пакета в `models.yml` (у русского v5 обычно **`8000`**, **`24000`**, **`48000`**). |
| **`put_accent`** | bool | `true` | Авторасстановка ударений для русского v5; при ручной разметке ударения символом **`+`** после гласной (как в примерах Silero) можно выключить, чтобы не смешивать две схемы. |
| **`put_yo`** | bool | `true` | Включить подстановку **ё** там, где модель считает уместным (не «переписать весь текст на ё»). |
| **`put_stress_homo`** | bool | `true` | Помогать снять **омографию** по контексту через ударение (пары вроде зам+ок / замо+к). |
| **`put_yo_homo`** | bool | `true` | То же для омографии, связанной с **ё** / **е**. |
| **`speech_rate`** | строка или пусто | *(нет)* | Скорость речи: пусто / `null` — вызов с **`text=`** и флагами **`put_*`**. Иначе одно из **`x-slow`**, **`slow`**, **`medium`**, **`fast`**, **`x-fast`** — текст оборачивается в SSML `<prosody rate="…">` и вызывается **`ssml_text=`** (как в [wiki SSML](https://github.com/snakers4/silero-models/wiki/SSML)); автоударения **`put_*`** в этом режиме **не передаются** (как в примерах Silero). Для ускорения обычно **`fast`** или **`x-fast`**. |

**Частота WAV в ответе API** задаётся полем **`audio.output_sample_rate`** (общее для CosyVoice и Silero). Если оно **не совпадает** с `native_sample_rate`, сервер **ресемплирует** аудио через **`torchaudio`** (пакет должен быть установлен).

**SSML** в Silero — полноценная разметка (`apply_tts(ssml_text=...)`): паузы, несколько тегов и т.д. Endpoint сервера по умолчанию передаёт **обычный текст** после перевода. Если в конфиге задан **`speech_rate`**, сервер сам оборачивает весь текст в один тег **`<prosody rate="…">`** для управления скоростью; произвольный SSML извне через API пока не задаётся.

#### Пакет весов и голоса (`hub_model_id`, `speaker`)

В конфиге заданы **два разных поля**:

- **`hub_model_id`** — какой **пакет весов** подгружает `torch.hub` (ключ из [`models.yml`](https://github.com/snakers4/silero-models/blob/master/models.yml) в репозитории Silero).
- **`speaker`** — **какой голос внутри этого пакета** передаётся в `apply_tts` (имя спикера в смысле Silero, не путь к файлу).

Для русских моделей линейки **V5** в [документации Silero](https://github.com/snakers4/silero-models#v5) приведена таблица; ниже — выдержка по идентификаторам **`speaker`** (колонка *Speakers* у них):

| `hub_model_id` (пример) | Допустимые значения `speaker` |
|-------------------------|-------------------------------|
| `v5_ru`, `v5_2_ru`, `v5_3_ru` | `aidar`, `baya`, `kseniya`, `xenia`, `eugene` |
| `v5_4_ru` | `aidar`, `baya`, `kseniya`, `xenia` |
| `v5_5_ru` | `aidar`, `baya`, `kseniya`, `xenia`, `eugene` |

В этом проекте по умолчанию стоит **`v5_1_ru`**: в официальной таблице README Silero строка для `v5_1_ru` может не дублироваться, но пакет тот же семейства **русский v5**; используйте тот же набор, что для **`v5_ru` / `v5_2_ru`**: `aidar`, `baya`, `kseniya`, `xenia`, `eugene`. Если при смене пакета или имени появится ошибка вида *Speaker not in the supported list*, сверьтесь с актуальной таблицей и с [`models.yml`](https://github.com/snakers4/silero-models/blob/master/models.yml).

Кратко по тембру (ориентир, не официальные теги Silero): **`aidar`**, **`eugene`** — мужские; **`baya`**, **`kseniya`**, **`xenia`** — женские.

Полный перечень пакетов и других языков — в [репозитории Silero](https://github.com/snakers4/silero-models) и в ноутбуке [`examples_tts.ipynb`](https://github.com/snakers4/silero-models/blob/master/examples_tts.ipynb).

## Запуск

Для **`tts.engine: cosyvoice`** задайте пути в **`config.yaml` → `tts.cosyvoice`** или переменные **`COSYVOICE_ROOT`** / **`COSYVOICE_MATCHA_PATH`** в терминале. Для **`silero`** это не нужно.

Из каталога **`server`** (чтобы корректно находились `main.py` и `config.yaml`):

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

Пример запроса (`curl`):

```bash
curl -X POST "http://127.0.0.1:8000/process_audio" -F "file=@input.wav" --output output.wav
```

## Устранение неполадок

### Ошибка при `pip install -r requirements.txt` в каталоге CosyVoice (`gradio==5.4.0`)

В CosyVoice зафиксирован **`gradio==5.4.0`**. Для Gradio **версии 5.x** требуется **Python ≥ 3.10**. На **Python 3.9** pip сообщает, что не может найти подходящую сборку *gradio==5.4.0* (в логе также видно, что версии Gradio 5.x *Ignored … Requires-Python >=3.10*).

**Что сделать:** установите **Python 3.10 или 3.11**, пересоздайте виртуальное окружение этой версией и повторите установку зависимостей из `server/requirements.txt`, затем из `CosyVoice/requirements.txt`. Так же советует официальный README CosyVoice (`python=3.10`).

Пример на Windows, если доступен launcher `py`:

```powershell
cd server
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
cd CosyVoice
pip install -r requirements.txt
```

### Ошибка сборки `openai-whisper`: `ModuleNotFoundError: No module named 'pkg_resources'`

CosyVoice тянет **`openai-whisper==20231117`**. Pip собирает его из исходников; в изолированном окружении сборки (PEP 517) иногда не оказывается доступного **`pkg_resources`** (часть экосистемы `setuptools`), из‑за чего падает шаг *Getting requirements to build wheel* и в конце: **`Failed to build 'openai-whisper'`**.

**Что сделать** (в активированном venv, до или вместо повторной попытки целиком):

```powershell
pip install --upgrade pip
pip install "setuptools>=69,<82" wheel
pip install openai-whisper==20231117 --no-build-isolation
pip install -r requirements.txt
```

Флаг **`--no-build-isolation`** для `openai-whisper` заставляет использовать уже установленный в venv `setuptools` с `pkg_resources`. После успешной установки whisper повторный `pip install -r requirements.txt` обычно проходит строку с `openai-whisper` без пересборки.

### Ошибки импорта при `uvicorn`: `av._core`, `ctranslate2.StorageView`, `_sentencepiece`, `_cffi_backend`, `regex._regex`

Если после смешивания зависимостей сервера и CosyVoice пакеты установились **без нативных модулей** (прервался `pip`, антивирус удалил `.pyd`, поверх поставился неполный wheel), при запуске возможны сообщения вроде:

- `ModuleNotFoundError: No module named 'av._core'` (пакет **PyAV**, `import av`);
- `AttributeError: module 'ctranslate2' has no attribute 'StorageView'` (нет собранного расширения **ctranslate2**);
- `cannot import name '_sentencepiece'` / `_regex` — то же для **sentencepiece** и **regex**;
- `No module named '_cffi_backend'` — переустановите **cffi** (нужен пакету **soundfile**).

**Что сделать:** в активированном venv переустановите проблемный пакет с принудительной загрузкой wheel:

```powershell
pip uninstall av ctranslate2 regex sentencepiece cffi soundfile -y
pip install av "ctranslate2>=4.4,<5" regex sentencepiece cffi soundfile --force-reinstall --no-cache-dir
pip install numpy==1.26.4 --force-reinstall
```

Последняя строка возвращает **numpy 1.26.4**, если CosyVoice/matplotlib требуют `numpy<2` (часть команд выше может временно подтянуть numpy 2.x).

Перед запуском задайте **`COSYVOICE_ROOT`** и при необходимости **`COSYVOICE_MATCHA_PATH`** (см. раздел установки).

### После скачивания модели CosyVoice: `No module named 'pkg_resources'` в `lightning`

Если в логе после `Fetching 20 files` появляется цепочка **`lightning` → `__import__("pkg_resources")` → `ModuleNotFoundError: No module named 'pkg_resources'`**, причина не в весах, а в версии **setuptools ≥ 82**: в этих версиях модуль **`pkg_resources` удалён**, а **PyTorch Lightning 2.2.x** (зависимость Matcha-TTS в CosyVoice) всё ещё его вызывает.

Также **setuptools 82** мог подтянуться при `pip install --force-reinstall ctranslate2` (он зависит от setuptools без верхней границы).

**Что сделать:**

```powershell
pip install "setuptools>=69,<82" --force-reinstall
```

В **`server/requirements.txt`** уже закреплено **`setuptools>=69,<82`** — после правки окружения выполните `pip install -r requirements.txt` из каталога `server`, чтобы не откатиться на 82 снова.

### Предупреждения при старте (не фатальные)

- **Marian / sacremoses** — можно установить: `pip install sacremoses`.
- **hf_xet** — опционально для ускорения скачивания с Hub: `pip install hf_xet` или `pip install huggingface_hub[hf_xet]`.
- **Symlinks в кэше Hugging Face на Windows** — предупреждение о режиме разработчика; на работу можно не обращать внимание или включить Developer Mode.

### Русский перевод заметно короче английского (пропадают фразы)

Модель **`Helsinki-NLP/opus-mt-en-ru`** на **одном длинном входе** (несколько предложений подряд) нередко выдаёт **сильно укороченный** текст: это ограничение маленькой seq2seq-модели, а не обрезка по 512 символам. В `translator.py` перевод выполняется **по предложениям** (разбивка по `.` `!` `?` и переводам строк), затем ответы склеиваются — так длинные реплики передаются полнее. Если нужен ещё более связный стиль на очень длинных монологах, рассмотрите смену модели перевода (больший MT или API).

### После перевода «ничего не происходит» / долго висит запрос

CosyVoice3 — тяжёлый пайплайн (LLM + вокодер). После строки **`synthesis text …`** в логе CosyVoice может **не писать минуты** — это нормально: идёт генерация. Сообщение **`Torch was not compiled with flash attention`** — только предупреждение: PyTorch использует обычный `scaled_dot_product_attention`, на корректность не указывает.

Сервер пишет в лог этапы **`Запуск CosyVoice TTS`**, **`первый аудиочанк`** (со стороны CosyVoice) — по ним видно, что процесс жив. После отправки ответа клиенту в лог выводится строка **`Статистика /process_audio (после ответа, …)`** с длительностями **распознавания**, **перевода** и **генерации аудио** (для CosyVoice отдельно время второго ASR по эталону). Если клиент обрывает соединение, увеличьте таймаут HTTP-клиента (curl: `--max-time 600` и т.п.).

## Структура модулей

| Файл | Роль |
|------|------|
| `main.py` | FastAPI, endpoint, блокировка, оркестрация |
| `asr.py` | Распознавание речи |
| `translator.py` | Перевод EN→RU |
| `tts.py` | CosyVoice3 (клонирование) |
| `tts_silero.py` | Silero TTS (быстрый RU без клонирования) |
| `utils.py` | Работа с WAV и временными файлами |
