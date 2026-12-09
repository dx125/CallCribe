#!/usr/bin/env python3
"""Проверка машины и конвейера без реального звонка.

    python selftest.py

Гоняет синтетический звук через ресемплер и VAD, проверяет фильтр
галлюцинаций, показывает найденные устройства и то, куда встанет whisper
(GPU или CPU). Модель не грузит — это быстро.

    python selftest.py --load-model     # ещё и загрузить whisper и
                                        # распознать тестовый сигнал
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import importlib.util
import io
import os
import queue
import sys
import threading
import time
import types
from collections import Counter

import numpy as np

from callcribe import filters
from callcribe.config import Config
from callcribe.models import Utterance
from callcribe.resample import HAVE_SOXR, make_resampler
from callcribe.status import use_utf8_console

PASSED = 0
FAILED = 0
WARNED = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global PASSED, FAILED
    mark = "OK  " if condition else "FAIL"
    if condition:
        PASSED += 1
    else:
        FAILED += 1
    print(f"  [{mark}] {name}" + (f" — {detail}" if detail else ""))


def warn(name: str, detail: str = "") -> None:
    """Не отказ — приложение это переживёт, но пользователю стоит знать."""
    global WARNED
    WARNED += 1
    print(f"  [ВНИМ] {name}" + (f" — {detail}" if detail else ""))


def section(title: str) -> None:
    print(f"\n=== {title} ===")


# ---------------------------------------------------------------------------


def voiced_signal(seconds: float, sr: int, f0: float = 120.0) -> np.ndarray:
    """Гармонический сигнал, похожий на озвонченную речь — webrtcvad
    распознаёт его как речь, в отличие от чистой синусоиды."""
    t = np.arange(int(seconds * sr)) / sr
    signal = np.zeros_like(t)
    for harmonic in range(1, 25):
        signal += np.sin(2 * np.pi * f0 * harmonic * t) / harmonic
    return (0.3 * signal / np.max(np.abs(signal))).astype(np.float32)


def chirp(seconds: float, sr: int, f0: float = 100.0, f1: float = 170.0) -> np.ndarray:
    """Речеподобный сигнал, в котором нет двух одинаковых 30-мс кадров.

    Именно это отличает его от voiced_signal: там сигнал периодический, все
    кадры побитово совпадают, и «сегментатор отдал один и тот же звук
    дважды» в нём принципиально не отличить от «сигнал сам такой». На
    скользящей частоте каждый кадр уникален, и повтор виден точно.
    """
    t = np.arange(int(seconds * sr)) / sr
    instant = f0 + (f1 - f0) * t / max(t[-1], 1e-9)
    phase = 2 * np.pi * np.cumsum(instant) / sr
    signal = np.zeros_like(t)
    for harmonic in range(1, 25):
        signal += np.sin(harmonic * phase) / harmonic
    return (0.3 * signal / np.max(np.abs(signal))).astype(np.float32)


def tone(seconds: float, sr: int, freq: float) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2))) if len(x) else 0.0


def dominant_freq(x: np.ndarray, sr: int) -> float:
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return float(np.fft.rfftfreq(len(x), 1 / sr)[int(np.argmax(spectrum))])


def feed_chunks(resampler, signal: np.ndarray, chunk: int) -> np.ndarray:
    out = [resampler.process(signal[i : i + chunk]) for i in range(0, len(signal), chunk)]
    return np.concatenate(out) if out else np.zeros(0, np.float32)


# ---------------------------------------------------------------------------


def test_resampler() -> None:
    section("Ресемплинг 48000 -> 16000")
    print(f"  движок: {'libsoxr' if HAVE_SOXR else 'numpy-фолбэк'}")
    sr_in, sr_out, chunk = 48_000, 16_000, 4_800

    signal = tone(1.0, sr_in, 1_000.0)
    out = feed_chunks(make_resampler(sr_in, sr_out), signal, chunk)
    # Потоковый ресемплер держит внутри задержку фильтра (у soxr HQ это
    # ~340 сэмплов / 21 мс на 16 кГц) — она выйдет со следующим блоком.
    # Недостача на конец потока ожидаема, лишних сэмплов быть не должно.
    lag = sr_out - len(out)
    check("длина выхода", 0 <= lag < 600, f"{len(out)} сэмплов, задержка фильтра {lag}")
    check(
        "тон 1 кГц сохранён",
        abs(dominant_freq(out, sr_out) - 1_000.0) < 30,
        f"пик на {dominant_freq(out, sr_out):.0f} Гц",
    )
    check("уровень не потерян", 0.5 < rms(out) / rms(signal) < 1.5, f"RMS x{rms(out)/rms(signal):.2f}")

    # 12 кГц выше Найквиста для 16 кГц. Без ФНЧ он завернётся в 4 кГц
    # с полной энергией — именно этого мы и не хотим.
    alias_in = tone(1.0, sr_in, 12_000.0)
    alias_out = feed_chunks(make_resampler(sr_in, sr_out), alias_in, chunk)
    ratio = rms(alias_out) / rms(alias_in)
    check("12 кГц подавлен, а не завёрнут в 4 кГц", ratio < 0.1, f"осталось {ratio*100:.1f}% энергии")

    # Стык чанков не должен давать щелчков: непрерывный тон, поданный
    # блоками, обязан остаться непрерывным.
    smooth = feed_chunks(make_resampler(sr_in, sr_out), tone(1.0, sr_in, 440.0), chunk)
    jumps = np.max(np.abs(np.diff(smooth[100:-100]))) if len(smooth) > 400 else 0
    expected_step = 2 * np.pi * 440 / sr_out * 0.5
    check("нет разрывов на стыках блоков", jumps < expected_step * 3, f"макс. скачок {jumps:.4f}")


def test_filters() -> None:
    section("Фильтр галлюцинаций")
    garbage = [
        "Продолжение следует...",
        "Субтитры сделал DimaTorzok",
        "Спасибо за просмотр!",
        "Подписывайтесь на канал!",
        "Thanks for watching!",
        "Subtitles by the amara.org community",
        "да да да да да да да да",
        "так так так так так так так так так так",
        ".",
        "  ",
        # Испанские штампы того же корпуса субтитров: без них режим
        # "Español" сыпал бы в расшифровку ровно этот мусор.
        "¡Gracias por ver el video!",
        "Suscríbete al canal",
        "Subtítulos realizados por la comunidad de Amara.org",
        "Hasta la próxima",
    ]
    for text in garbage:
        check(f"отсеяно: {text!r}", filters.is_hallucination(text))

    real = [
        "Давай вынесем это в отдельный middleware",
        "У нас там EF Core миграция не накатилась",
        "Ok, let's merge it after the code review",
        "Ага",
        "Нет, refresh token живёт тридцать дней",
        "Vamos a mover la autorización a un middleware aparte",
        "El refresh token dura treinta días",
        # Границы испанских маркеров: они длинные не случайно — разговор
        # про локализацию не должен пропадать целиком.
        "Hay que traducir los subtítulos de la documentación",
    ]
    for text in real:
        check(f"пропущено: {text!r}", not filters.is_hallucination(text))


def test_languages() -> None:
    """Выбор языка: список, промпты и настройка, которую правят на ходу."""
    section("Языки")
    from callcribe.config import (
        AUTO,
        KNOWN_LANGUAGES,
        LANGUAGE_CODES,
        MAX_PROMPT_CHARS,
        LanguageSetting,
        language_code,
        language_name,
        language_names,
    )

    cfg = Config()
    check(
        "в списке четыре языка",
        list(LANGUAGE_CODES) == ["ru", "en", "es", AUTO],
        ", ".join(language_names()),
    )
    check("«Авто» не считается известным языком", AUTO not in KNOWN_LANGUAGES,
          f"известные: {', '.join(sorted(KNOWN_LANGUAGES))}")

    # Подпись <-> код в обе стороны: на этом держится и выпадающий список,
    # и разбор --lang.
    broken = [language_name(code) for code in LANGUAGE_CODES
              if language_code(language_name(code)) != code]
    check("подпись и код переводятся друг в друга", not broken,
          ", ".join(broken) or "все четыре")

    # Названия языков — на них самих, и от языка интерфейса не зависят:
    # человек ищет в списке знакомое начертание. Переводится только «Авто».
    from callcribe import i18n

    was = i18n.get_language()
    try:
        i18n.set_language("en")
        english = language_names()
        i18n.set_language("ru")
        russian = language_names()
    finally:
        i18n.set_language(was)
    check(
        "названия языков не переводятся, кроме «Авто»",
        english[:3] == russian[:3] == ["Русский", "English", "Español"]
        and english[3] != russian[3],
        f"{english[3]!r} / {russian[3]!r}",
    )

    # Промпт нужен каждому языку, включая «Авто», иначе термины перестают
    # подсказываться молча.
    missing = [language_name(code) for code in LANGUAGE_CODES if not cfg.prompt_for(code)]
    check("у каждого языка есть промпт", not missing, ", ".join(missing) or "все четыре")

    too_long = [
        f"{language_name(code)}: {len(cfg.prompt_for(code))}"
        for code in LANGUAGE_CODES
        if len(cfg.prompt_for(code)) > MAX_PROMPT_CHARS
    ]
    check(
        f"промпты укладываются в {MAX_PROMPT_CHARS} символов",
        not too_long,
        ", ".join(too_long)
        or ", ".join(f"{language_name(c)}: {len(cfg.prompt_for(c))}" for c in LANGUAGE_CODES),
    )

    # Промпты обязаны различаться: русский список слов при испанской речи
    # тянет вывод обратно в русский — ради этого всё и разделялось.
    check(
        "промпт у каждого языка свой",
        len({cfg.prompt_for(code) for code in LANGUAGE_CODES}) == len(LANGUAGE_CODES),
        f"различных промптов: {len({cfg.prompt_for(c) for c in LANGUAGE_CODES})}",
    )
    cyrillic = any("а" <= ch.lower() <= "я" for ch in cfg.prompt_for(AUTO))
    check("в промпте «Авто» нет слов конкретного языка", not cyrillic,
          "только имена технологий")
    check("неизвестный код откатывается на промпт «Авто»",
          cfg.prompt_for("de") == cfg.prompt_for(AUTO))

    # Настройка, которую окно правит во время звонка.
    setting = LanguageSetting("ru")
    setting.set(AUTO)
    check("язык переключается на ходу", setting.get() is AUTO, "ru -> Авто")

    # validate() должен ловить язык, которого нет в окне: выбрать его
    # обратно после переключения будет уже нельзя.
    complaints = [w for w in Config(language="de").validate() if "language" in w]
    check("validate() ругается на язык вне списка", bool(complaints),
          complaints[0][:60] if complaints else "промолчал")
    check("на каждый язык из списка validate() молчит",
          not any(Config(language=code).validate() for code in LANGUAGE_CODES),
          "ru, en, es, Авто")


class _FakeSegments:
    """Пустой результат распознавания, умеющий сказать, закрыли ли его."""

    def __init__(self) -> None:
        self.closed = False

    def __iter__(self):
        return iter(())

    def close(self) -> None:
        self.closed = True


class _FakeInfo:
    def __init__(self, language: str | None, all_probs) -> None:
        self.language = language
        self.language_probability = 0.87
        self.all_language_probs = list(all_probs)


class _FakeModel:
    """Заглушка whisper: запоминает, с чем её позвали, и ничего не считает.

    Нужна, чтобы проверить маршрутизацию языка без загрузки модели. Трогать
    её из главного потока безопасно ровно потому, что настоящей модели
    CTranslate2 здесь нет: у той обращение извне её потока роняет процесс.
    """

    def __init__(self, detected: str = "ru", all_probs=()) -> None:
        self.calls: list[dict] = []
        self.segments: list[_FakeSegments] = []
        self._detected = detected
        self._all_probs = all_probs

    def transcribe(self, audio, **kwargs):
        self.calls.append(kwargs)
        language = kwargs["language"]
        segments = _FakeSegments()
        self.segments.append(segments)
        # Язык, заданный явно, faster-whisper и возвращает как есть;
        # определяет он его только при language=None.
        detected = self._detected if language is None else language
        return segments, _FakeInfo(detected, self._all_probs)


def _route(language_setting, detected="ru", all_probs=(), **cfg_kw):
    """Прогнать одну фразу через worker с заглушкой вместо модели."""
    from callcribe.asr import TranscriberWorker
    from callcribe.status import Notifier
    from callcribe.transcript import TranscriptWriter

    cfg = Config(**cfg_kw)
    notifier = Notifier()
    worker = TranscriberWorker(
        cfg, queue.Queue(), queue.Queue(), threading.Event(), notifier,
        TranscriptWriter(cfg), language_setting,
    )
    worker.model = _FakeModel(detected, all_probs)
    # Жалобы заглушки печатать некуда: в selftest это выглядело бы отказом,
    # хотя проверяется как раз штатная правка промаха детектора.
    with contextlib.redirect_stderr(io.StringIO()):
        worker._transcribe(Utterance("Тест", time.time(), np.zeros(8_000, np.float32)))
    return worker.model, notifier


def test_language_routing() -> None:
    """Доходит ли выбранный язык до модели — и с каким промптом.

    Проверяется без whisper: важна не точность распознавания, а то, что
    выбор из окна превращается в правильные аргументы вызова.
    """
    section("Язык доходит до модели")
    from callcribe.config import AUTO, LanguageSetting
    from callcribe.status import INFO

    cfg = Config()

    # Явный язык — ровно один вызов, промпт этого языка.
    for code in ("ru", "en", "es"):
        model, _ = _route(LanguageSetting(code))
        ok = (
            len(model.calls) == 1
            and model.calls[0]["language"] == code
            and model.calls[0]["initial_prompt"] == cfg.prompt_for(code)
        )
        check(f"язык {code!r} уходит в модель со своим промптом", ok,
              f"вызовов: {len(model.calls)}, язык: {model.calls[0]['language']!r}")

    # «Авто»: сначала определение (language=None), потом расшифровка уже
    # с конкретным языком — ради промпта этого языка.
    model, _ = _route(LanguageSetting(AUTO), detected="en")
    check(
        "«Авто» определяет язык, а расшифровывает уже явным",
        [call["language"] for call in model.calls] == [None, "en"],
        " -> ".join(repr(call["language"]) for call in model.calls),
    )
    check(
        "после определения берётся промпт найденного языка",
        model.calls[-1]["initial_prompt"] == cfg.prompt_for("en"),
    )
    check(
        "пробный проход закрыт, декодирования на нём не было",
        model.segments[0].closed and not model.segments[1].closed,
        "первый генератор закрыт, второй прочитан",
    )

    # Промах детектора: валлийский на секундной русской реплике — ровно то,
    # что whisper делает регулярно. Должны подставить ближайший из списка.
    probs = [("cy", 0.41), ("ru", 0.29), ("en", 0.11), ("es", 0.04)]
    model, notifier = _route(LanguageSetting(AUTO), detected="cy", all_probs=probs)
    check(
        "язык вне списка заменён ближайшим из списка",
        [call["language"] for call in model.calls] == [None, "ru"],
        " -> ".join(repr(call["language"]) for call in model.calls),
    )
    complaints = []
    while True:
        try:
            notice = notifier.queue.get_nowait()
        except queue.Empty:
            break
        if notice.level != INFO:
            complaints.append(notice.text)
    check("о подмене языка пользователю сказано", bool(complaints),
          complaints[0][:70] if complaints else "промолчали")

    # Тот же промах при выключенной правке — доверяем детектору как есть.
    model, _ = _route(
        LanguageSetting(AUTO), detected="cy", all_probs=probs, restrict_auto_language=False
    )
    check(
        "с restrict_auto_language=False детектор не правится",
        [call["language"] for call in model.calls] == [None, "cy"],
        " -> ".join(repr(call["language"]) for call in model.calls),
    )

    # Переключение во время звонка: worker читает настройку на каждой фразе.
    setting = LanguageSetting("ru")
    model, _ = _route(setting)
    setting.set("es")
    model2, _ = _route(setting)
    check(
        "переключение в окне подхватывается следующей фразой",
        model.calls[0]["language"] == "ru" and model2.calls[0]["language"] == "es",
        f"{model.calls[0]['language']!r} -> {model2.calls[0]['language']!r}",
    )


class _BuildLog:
    """Заглушка загрузки модели: помнит, в каком состоянии её позвали."""

    def __init__(self, worker, failing=()):
        self.worker = worker
        self.failing = set(failing)
        self.calls: list[tuple[str, str | None]] = []
        self.phases: list[str] = []
        self.model_seen: list[object] = []
        self.loading_seen: list[bool] = []

    def __call__(self, name: str, cpu_fallback: str | None, phase: str = "model_load"):
        self.calls.append((name, cpu_fallback))
        self.phases.append(phase)
        self.model_seen.append(self.worker.model)
        self.loading_seen.append(self.worker.loading.is_set())
        if name in self.failing:
            raise RuntimeError(f"папки нет: {name}")
        return _FakeModel(), name, f"{name} · cpu/int8"


def _switch_worker(model_name: str, failing=()):
    """Поток распознавания с заглушкой вместо настоящей загрузки модели."""
    from callcribe.asr import TranscriberWorker
    from callcribe.config import ModelSetting
    from callcribe.status import Notifier
    from callcribe.transcript import TranscriptWriter

    cfg = Config(whisper_model=model_name)
    setting = ModelSetting(model_name)
    notifier = Notifier()
    worker = TranscriberWorker(
        cfg, queue.Queue(), queue.Queue(), threading.Event(), notifier,
        TranscriptWriter(cfg), None, setting,
    )
    worker.model = _FakeModel()
    worker.device_label = f"{model_name} · cpu/int8"
    worker._build_model = _BuildLog(worker, failing)
    return worker, setting, notifier


def _drain(notifier) -> list[tuple[str, str]]:
    from callcribe.status import INFO

    out = []
    while True:
        try:
            notice = notifier.queue.get_nowait()
        except queue.Empty:
            return out
        if notice.level != INFO:
            out.append((notice.level, notice.text))


def _drain_all(notifier) -> list[str]:
    """Всё, что сказал notifier, включая info: _drain() их отбрасывает, а
    выбор формата вычислений объявляется именно info."""
    out = []
    while True:
        try:
            out.append(notifier.queue.get_nowait().text)
        except queue.Empty:
            return out


def test_compute() -> None:
    """Формат вычислений: берём поддержанный, а не желаемый.

    Ровно здесь приложение и исчезало без следа на GTX 1050 Ti. float16
    требует вычислительной способности 7.0, у Pascal её нет, а запрос
    отсутствующего формата — не отказ загрузки, а access violation внутри
    конструктора модели: ни исключения, ни строки в логе, просто нет окна.
    """
    section("Формат вычислений")
    import dataclasses

    import callcribe.asr as asr_module

    worker, _setting, notifier = _switch_worker("large-v3")
    saved = asr_module.supported_compute_types
    pascal = frozenset({"int8", "int8_float32", "float32"})
    modern = frozenset({"float16", "int8_float16", "int8", "int8_float32", "float32"})

    def resolve(device: str, wanted: str = "") -> str:
        worker.cfg = dataclasses.replace(worker.cfg, whisper_compute=wanted)
        _drain_all(notifier)
        quiet = contextlib.redirect_stderr(io.StringIO())
        with quiet, contextlib.redirect_stdout(io.StringIO()):
            return worker._resolve_compute(device)

    try:
        # --- старая карта: float16 нет ---------------------------------
        asr_module.supported_compute_types = lambda device: pascal
        chosen = resolve("cuda")
        said = _drain_all(notifier)
        check("без float16 берём int8-формат, а не падаем",
              chosen == "int8_float32", chosen)
        check("и объясняем, почему не float16",
              any("float16" in m and "7.0" in m for m in said),
              said[-1] if said else "ни слова")

        # Явный float16 на такой карте — тот самый роковой запрос.
        chosen = resolve("cuda", "float16")
        said = _drain_all(notifier)
        check("явный float16 на Pascal подменяется, а не исполняется",
              chosen == "int8_float32", chosen)
        check("о подмене предупреждают",
              any("float16" in m and "int8_float32" in m for m in said),
              said[-1] if said else "ни слова")

        # --- карта посвежее --------------------------------------------
        asr_module.supported_compute_types = lambda device: modern
        chosen = resolve("cuda")
        said = _drain_all(notifier)
        check("где float16 есть, его и берём", chosen == "float16", chosen)
        check("и молчат — подменять нечего", not said, "; ".join(said))
        check("поддержанный выбор руками уважают",
              resolve("cuda", "int8_float32") == "int8_float32")

        # --- CPU --------------------------------------------------------
        asr_module.supported_compute_types = lambda device: frozenset(
            {"int8", "int8_float32", "float32", "int16"})
        check("на CPU по-прежнему int8", resolve("cpu") == "int8")

        # --- спросить не у кого ------------------------------------------
        # Прежнее поведение: гадать вслепую хуже, чем не менять ничего.
        asr_module.supported_compute_types = lambda device: frozenset()
        check("без ответа от CTranslate2 остаёмся на прежнем — cuda",
              resolve("cuda") == "float16")
        check("без ответа от CTranslate2 остаёмся на прежнем — cpu",
              resolve("cpu") == "int8")
        check("и явный выбор в этом случае проходит как есть",
              resolve("cuda", "bfloat16") == "bfloat16")
    finally:
        asr_module.supported_compute_types = saved


def test_model_switch() -> None:
    """Смена модели на ходу: заявка из окна, работа — в потоке модели."""
    section("Смена модели")
    from callcribe.config import ModelSetting

    setting = ModelSetting("large-v3")
    setting.request("large-v3")
    check("выбор уже выбранного не заводит заявку", setting.pending() is None)
    setting.request("small")
    check("заявка видна до того, как её забрали", setting.pending() == "small")
    check("забрать заявку можно один раз",
          (setting.take(), setting.take()) == ("small", None))
    check("до подтверждения стоит прежняя модель", setting.get() == "large-v3",
          "загрузка ещё идёт")
    setting.confirm("small")
    check("после подтверждения — новая", setting.get() == "small")

    # --- удачное переключение ------------------------------------------
    worker, setting, notifier = _switch_worker("large-v3")
    worker._apply_pending_model()
    check("без заявки поток модель не трогает", not worker._build_model.calls,
          f"вызовов загрузки: {len(worker._build_model.calls)}")

    setting.request("small")
    with contextlib.redirect_stderr(io.StringIO()):
        worker._apply_pending_model()
    log = worker._build_model
    check("заявка исполнена", setting.get() == "small" and log.calls[0][0] == "small",
          f"стоит {setting.get()}")
    check("подпись устройства обновлена", "small" in worker.device_label,
          worker.device_label)
    check("«гружусь» снято по завершении", not worker.loading.is_set())
    check("модель на месте", worker.model is not None)

    # Две large-v3 разом — это лишние 3 ГБ, и на видеокарте средних
    # размеров переключение просто не влезет. Старую отпускаем ДО загрузки.
    check("прежняя модель отпущена до загрузки новой", log.model_seen[0] is None,
          "в момент загрузки модели в работе нет")
    # Окно опрашивает состояние каждые 100 мс: если между «заявка забрана»
    # и «пошла загрузка» есть щель, оно успевает решить, что всё провалилось.
    check("«гружусь» взведено на всё время загрузки", log.loading_seen[0] is True)
    # Явный выбор пользователя подменять нельзя: откат на turbo при старте
    # спасает от неподъёмной модели, а здесь он был бы враньём в подписи.
    check("явный выбор не подменяется откатом на CPU", log.calls[0][1] is None,
          f"cpu_fallback={log.calls[0][1]!r}")

    # --- подпись и откат на CPU: настоящий _build_model ------------------
    # Здесь заглушкой подменяется не метод, а сама faster_whisper: только
    # так проверяется то, что метод действительно делает, а не то, что
    # заглушка вернула.
    import dataclasses
    import types

    fake = types.ModuleType("faster_whisper")
    saved = sys.modules.get("faster_whisper")
    sys.modules["faster_whisper"] = fake
    try:
        fake.WhisperModel = lambda name, device=None, compute_type=None: object()
        worker, _setting, _notifier = _switch_worker("large-v3")
        del worker._build_model          # вернуть настоящий метод класса
        worker.cfg = dataclasses.replace(worker.cfg, whisper_device="cpu")

        path = r"D:\models\faster-whisper-large-v3"
        with contextlib.redirect_stderr(io.StringIO()):
            _model, loaded, label = worker._build_model(path, None)
        # Путь целиком в подпись не влезает: в окне она стоит в одной
        # строке со статусом и вытеснила бы всё остальное.
        check("в подписи устройства от пути остаётся имя папки",
              label == "faster-whisper-large-v3 · cpu/int8", label)
        check("грузится при этом полный путь, а не подпись", loaded == path, loaded)

        def only_cpu(name, device=None, compute_type=None):
            if device == "cuda":
                raise RuntimeError("cuDNN не найден")
            return object()

        fake.WhisperModel = only_cpu
        worker.cfg = dataclasses.replace(worker.cfg, whisper_device="cuda")
        with contextlib.redirect_stderr(io.StringIO()):
            _model, loaded, _label = worker._build_model("large-v3", "large-v3-turbo")
        # При старте откат осмыслен: на CPU large-v3 не успевает за речью.
        check("откат на CPU при старте берёт cpu_fallback_model",
              loaded == "large-v3-turbo", loaded)
        with contextlib.redirect_stderr(io.StringIO()):
            _model, loaded, _label = worker._build_model("large-v3", None)
        # А при смене из окна подменять выбор нельзя: человек выбрал явно.
        check("откат при смене модели оставляет выбранную",
              loaded == "large-v3", loaded)

        # Машина без видеокарты. Ошибки загрузки тут нет вовсе — large-v3
        # на CPU поднимется и будет молча отставать, поэтому подмена
        # должна случиться заранее, а не по исключению.
        fake.WhisperModel = lambda name, device=None, compute_type=None: object()
        worker.cfg = dataclasses.replace(worker.cfg, whisper_device="cpu")
        with contextlib.redirect_stderr(io.StringIO()):
            _model, loaded, _label = worker._build_model("large-v3", "large-v3-turbo")
        check("старт без видеокарты берёт cpu_fallback_model сразу",
              loaded == "large-v3-turbo", loaded)

        # ...но выбранную вручную папку подменять нечем: имени размера у
        # неё нет, а cpu_fallback_model полез бы качать другую модель.
        with contextlib.redirect_stderr(io.StringIO()):
            _model, loaded, _label = worker._build_model(path, "large-v3-turbo")
        check("свою папку на CPU не подменяет", loaded == path, loaded)
    finally:
        if saved is not None:
            sys.modules["faster_whisper"] = saved
        else:
            sys.modules.pop("faster_whisper", None)

    # --- видеокарта видна, а считать нечем -------------------------------
    # Драйвер ставится отдельно от cuBLAS/cuDNN, поэтому «устройство есть»
    # и «на нём можно считать» — разные факты. Раньше приложение верило
    # первому и роняло каждую фразу.
    import callcribe.asr as asr_module

    worker, _setting, notifier = _switch_worker("large-v3")
    saved_count = asr_module.cuda_device_count
    saved_missing = asr_module.missing_cuda_libraries
    try:
        asr_module.cuda_device_count = lambda: 1

        asr_module.missing_cuda_libraries = lambda: ["cublas64_12.dll"]
        worker.cfg = dataclasses.replace(worker.cfg, whisper_device="auto")
        with contextlib.redirect_stderr(io.StringIO()):
            device, _compute = worker._resolve_device()
        check("без библиотек счёта «auto» уходит на CPU", device == "cpu", device)
        said = [text for _level, text in _drain(notifier)]
        check("и говорит, чего не хватает и как починить",
              any("cublas64_12.dll" in m and "requirements-gpu" in m for m in said),
              said[-1] if said else "ни слова")

        # Явный выбор не подменяем — но предупреждение уже прозвучало.
        worker.cfg = dataclasses.replace(worker.cfg, whisper_device="cuda")
        with contextlib.redirect_stderr(io.StringIO()):
            device, _compute = worker._resolve_device()
        check("выбранное руками cuda остаётся cuda", device == "cuda", device)

        asr_module.missing_cuda_libraries = lambda: []
        worker.cfg = dataclasses.replace(worker.cfg, whisper_device="auto")
        with contextlib.redirect_stderr(io.StringIO()):
            device, compute = worker._resolve_device()
        check("с библиотеками на месте «auto» берёт видеокарту",
              (device, compute) == ("cuda", "float16"), f"{device}/{compute}")
    finally:
        asr_module.cuda_device_count = saved_count
        asr_module.missing_cuda_libraries = saved_missing

    # --- модель не поднялась -------------------------------------------
    worker, setting, notifier = _switch_worker("large-v3", failing={"мусор"})
    setting.request("мусор")
    with contextlib.redirect_stderr(io.StringIO()):
        worker._apply_pending_model()
    problems = _drain(notifier)
    check("на неудачной модели остаёмся на прежней", setting.get() == "large-v3",
          f"стоит {setting.get()}")
    check("прежняя модель поднята обратно",
          worker.model is not None and "large-v3" in worker.device_label,
          worker.device_label)
    check("распознавание при этом не остановлено", not worker.failed.is_set())
    check("о неудаче сказано предупреждением",
          any(level == "warn" for level, _ in problems),
          problems[0][1][:60] if problems else "промолчали")
    check("«гружусь» снято и после неудачи", not worker.loading.is_set())

    # --- не поднялась и прежняя ------------------------------------------
    worker, setting, notifier = _switch_worker("large-v3", failing={"мусор", "large-v3"})
    setting.request("мусор")
    with contextlib.redirect_stderr(io.StringIO()):
        worker._apply_pending_model()
    problems = _drain(notifier)
    check("потеря обеих моделей — это fatal, а не тишина",
          any(level == "fatal" for level, _ in problems),
          problems[-1][1][:70] if problems else "промолчали")
    check("поток помечен отказавшим", worker.failed.is_set(),
          "фразы дальше не берутся")
    check("«гружусь» снято и в этом случае", not worker.loading.is_set())


def _string_constants(path) -> set[str]:
    """Все строковые литералы модуля — чтобы найти ключи каталога в коде."""
    import ast

    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            found.add(node.value)
    return found


def _translated_keys(path) -> set[str]:
    """Ключи, с которыми в модуле реально зовут t(...)."""
    import ast

    keys: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        name = node.func.id if isinstance(node.func, ast.Name) else getattr(
            node.func, "attr", ""
        )
        if name != "t":
            continue
        first = node.args[0]
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            keys.add(first.value)
    return keys


def test_i18n() -> None:
    """Каталог надписей: полон, согласован и сходится с кодом."""
    section("Язык интерфейса")
    import pathlib

    from callcribe import i18n
    from callcribe.i18n import (
        MESSAGES,
        UI_LANGUAGE_CODES,
        Translator,
        placeholders,
        speaker,
        ui_language_code,
        ui_language_name,
    )

    check("язык интерфейса по умолчанию — английский",
          i18n.DEFAULT_UI_LANGUAGE == "en", f"всего языков: {len(UI_LANGUAGE_CODES)}")

    # Ключ без одного из языков — это надпись, которая молча выйдет
    # по-английски посреди русского окна.
    incomplete = [
        key for key, entry in MESSAGES.items()
        if any(not entry.get(code) for code in UI_LANGUAGE_CODES)
    ]
    check(f"у всех {len(MESSAGES)} ключей есть оба языка", not incomplete,
          ", ".join(incomplete[:3]) or "ru и en везде")

    # Разные подстановки в переводах одного ключа — это отсутствующее
    # значение в сообщении: где-то {error} есть, а где-то потерялся.
    mismatched = [
        key for key, entry in MESSAGES.items()
        if len({placeholders(entry[code]) for code in UI_LANGUAGE_CODES if entry.get(code)}) > 1
    ]
    check("подстановки в переводах совпадают", not mismatched,
          ", ".join(mismatched[:3]) or f"сверено ключей: {len(MESSAGES)}")

    # Код и каталог должны сходиться в обе стороны. Опечатка в ключе
    # иначе видна только тому, кто наткнётся на это сообщение вживую.
    package = sorted(pathlib.Path("callcribe").glob("*.py"))
    used: set[str] = set()
    literals: set[str] = set()
    for module in package:
        used |= _translated_keys(module)
        literals |= _string_constants(module)

    unknown = sorted(used - set(MESSAGES))
    check("все ключи из кода есть в каталоге", not unknown,
          ", ".join(unknown[:3]) or f"вызовов t(): {len(used)}")

    dead = sorted(set(MESSAGES) - literals)
    check("в каталоге нет забытых ключей", not dead,
          ", ".join(dead[:3]) or "все используются")

    # Переводчик обязан пережить и опечатку в ключе, и нехватку значения:
    # он составляет в том числе сообщения об ошибках, и падать в этот
    # момент — худшее, что он может сделать.
    # Сверяемся с ожидаемым текстом, а не с самим каталогом: сравнение
    # каталога с собой прошло бы и на пустом каталоге.
    tr = Translator("en")
    check("неизвестный ключ возвращается как есть", tr("нет.такого") == "нет.такого")
    check("нехватка подстановки не роняет перевод",
          "{device}" in tr("asr.loading", model="x"), "вернулся шаблон целиком")
    tr.set("de")
    check("неизвестный язык откатывается на английский", tr.get() == "en")

    tr = Translator("ru")
    check("перевод берётся по выбранному языку", tr("ui.pause") == "Пауза", tr("ui.pause"))
    tr.set("en")
    check("язык переключается на ходу", tr("ui.pause") == "Pause", tr("ui.pause"))

    # Подпись <-> код языка интерфейса — на этом держится выпадающий список.
    broken = [code for code in UI_LANGUAGE_CODES
              if ui_language_code(ui_language_name(code)) != code]
    check("подпись и код языка интерфейса сходятся", not broken,
          ", ".join(ui_language_name(c) for c in UI_LANGUAGE_CODES))

    # Метки каналов переводятся, а чужие метки проходят насквозь — на этом
    # держатся и selftest, и любая своя метка в Config.
    was = i18n.get_language()
    try:
        i18n.set_language("en")
        english = (speaker("me"), speaker("them"))
        i18n.set_language("ru")
        russian = (speaker("me"), speaker("them"))
    finally:
        i18n.set_language(was)
    check("метки говорящих переводятся",
          english == ("Me", "Them") and russian == ("Я", "Собеседник"),
          f"{english} / {russian}")
    check("незнакомая метка возвращается как есть", speaker("Тест") == "Тест")


def test_settings() -> None:
    """Сохранённый выбор: переживает перезапуск и не мешает старту."""
    section("Сохранение настроек")
    import json
    import tempfile
    from pathlib import Path

    from callcribe.config import CFG
    from callcribe.settings import (
        MAX_CUSTOM_MODELS,
        Settings,
        SettingsStore,
        is_repo_id,
        model_display,
        model_labels,
        model_problem,
    )

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        # Первый запуск: файла нет — это не проблема, а обычное дело.
        store = SettingsStore(root / "settings.json")
        problems = store.load()
        check("без файла настроек — ни одной жалобы", not problems,
              f"жалоб: {len(problems)}")
        check("значения по умолчанию берутся из Config",
              store.data.whisper_model == CFG.whisper_model
              and store.data.language == CFG.language,
              f"{store.data.whisper_model}, язык {store.data.language!r}")

        # Круг: записали -> прочитали другим объектом.
        store.data.ui_language = "ru"
        store.data.language = None          # «Авто»
        store.data.whisper_model = "large-v3-turbo"
        store.data.custom_models = [str(root / "my-model")]
        check("сохранение проходит без ошибок", store.save() is None)
        check("временный файл за собой не оставлен",
              not list(root.glob("*.tmp")), [p.name for p in root.glob("*")])

        again = SettingsStore(root / "settings.json")
        problems = again.load()
        check("выбор пережил перезапуск",
              (again.data.ui_language, again.data.whisper_model) == ("ru", "large-v3-turbo"),
              f"{again.data.ui_language}, {again.data.whisper_model}")
        # None здесь — полноправное значение «Авто», а не «не задано».
        # Спутать их значит терять выбор «Авто» при каждом запуске.
        check("«Авто» сохраняется как выбор, а не как пустота",
              again.data.language is None and not problems,
              f"язык {again.data.language!r}, жалоб {len(problems)}")

        # Испорченный файл не должен мешать запуску.
        broken = root / "broken.json"
        broken.write_text("{это не json", encoding="utf-8")
        store = SettingsStore(broken)
        problems = store.load()
        check("испорченный файл — предупреждение, а не отказ",
              len(problems) == 1 and problems[0][0] == "settings.unreadable",
              problems[0][0] if problems else "промолчали")
        check("после испорченного файла берутся умолчания",
              store.data.whisper_model == CFG.whisper_model)

        # Файл правильный, но не тот: чужой JSON вместо словаря настроек.
        alien = root / "alien.json"
        alien.write_text("[1, 2, 3]", encoding="utf-8")
        store = SettingsStore(alien)
        check("чужой JSON тоже не роняет старт",
              [key for key, _ in store.load()] == ["settings.unreadable"])

        # Недопустимые значения полей — жалоба на каждое, а не отказ.
        odd = root / "odd.json"
        odd.write_text(json.dumps({
            "ui_language": "fr", "language": "de",
            "whisper_model": "", "custom_models": "не список",
        }), encoding="utf-8")
        store = SettingsStore(odd)
        keys = [key for key, _ in store.load()]
        check("на каждое негодное поле — своя жалоба",
              keys == ["settings.bad_value"] * 4, f"жалоб: {len(keys)}")
        check("негодные поля заменены умолчаниями",
              (store.data.ui_language, store.data.language, store.data.whisper_model)
              == (CFG.ui_language, CFG.language, CFG.whisper_model),
              f"{store.data.ui_language}, {store.data.language!r}")

        # Папку с моделью могли удалить или отключить диск — выбор нужно
        # снять сразу, а не ловить отказ загрузки через полминуты.
        gone = root / "gone.json"
        gone.write_text(json.dumps({"whisper_model": str(root / "нет-такой-папки")}),
                        encoding="utf-8")
        store = SettingsStore(gone)
        keys = [key for key, _ in store.load()]
        check("исчезнувшая папка модели замечена при старте",
              keys == ["settings.model_gone"], f"жалобы: {keys}")
        check("вместо неё встаёт модель по умолчанию",
              store.data.whisper_model == CFG.whisper_model, store.data.whisper_model)

        # Сохранить не удалось — это сообщение, а не исключение: уронить
        # окно из-за настройки нельзя.
        blocker = root / "blocker"
        blocker.write_text("я файл, а не папка", encoding="utf-8")
        store = SettingsStore(blocker / "settings.json")
        problem = store.save()
        check("несохранимый путь — сообщение, а не исключение",
              problem is not None and problem[0] == "settings.save_failed",
              problem[0] if problem else "сохранилось?!")

        # --- проверка папки с моделью -----------------------------------
        good = root / "faster-whisper-large-v3"
        good.mkdir()
        for name in ("model.bin", "config.json", "tokenizer.json"):
            (good / name).write_text("x", encoding="utf-8")
        check("годная папка модели принимается", model_problem(str(good)) is None)
        check("имя размера не проверяется как папка",
              model_problem("large-v3") is None)

        no_bin = root / "no-bin"
        no_bin.mkdir()
        (no_bin / "config.json").write_text("x", encoding="utf-8")
        (no_bin / "tokenizer.json").write_text("x", encoding="utf-8")
        problem = model_problem(str(no_bin))
        check("папка без model.bin отвергнута",
              problem is not None and problem[0] == "model.missing_files",
              problem[0] if problem else "принята")

        # Без токенизатора faster-whisper молча полезет за ним на
        # Hugging Face — в офлайн-приложении это зависание, а не отказ.
        no_tok = root / "no-tokenizer"
        no_tok.mkdir()
        for name in ("model.bin", "config.json"):
            (no_tok / name).write_text("x", encoding="utf-8")
        problem = model_problem(str(no_tok))
        check("папка без токенизатора отвергнута",
              problem is not None and problem[0] == "model.no_tokenizer",
              problem[0] if problem else "принята")

        problem = model_problem(str(root / "и-вовсе-нет"))
        check("несуществующий путь отвергнут",
              problem is not None and problem[0] == "model.not_a_dir",
              problem[0] if problem else "принят")

        # --- имена репозиториев Hugging Face -----------------------------
        # Третий вид имени: faster-whisper скачивает такие сам, и проверять
        # их как папку нельзя — именно это и отвергало ровно те сборки,
        # которые названы в README как офлайн-вариант.
        repo = "Systran/faster-whisper-large-v3"
        check("имя репозитория опознано", is_repo_id(repo))
        check("имя репозитория не проверяется как папка",
              model_problem(repo) is None,
              str(model_problem(repo)))
        check("от репозитория в списке остаётся его имя",
              model_display(repo) == "faster-whisper-large-v3",
              model_display(repo))

        # Путь остаётся путём, даже когда на репозиторий он похож:
        # проверка существования на диске идёт последней именно за этим.
        # Без неё относительная папка "org/model" уехала бы на Hugging Face.
        (root / "org" / "model").mkdir(parents=True)
        for name in ("model.bin", "config.json", "tokenizer.json"):
            (root / "org" / "model" / name).write_text("x", encoding="utf-8")
        here = os.getcwd()
        os.chdir(root)
        try:
            check("существующая папка со слэшем — не репозиторий",
                  not is_repo_id("org/model"))
            check("и принимается как папка модели",
                  model_problem("org/model") is None,
                  str(model_problem("org/model")))
        finally:
            os.chdir(here)

        for path_like in (r"D:\models\faster-whisper-large-v3",
                          "C:/models/faster-whisper-large-v3",
                          str(good)):
            check(f"путь не принят за репозиторий: {path_like}",
                  not is_repo_id(path_like))

        # Две сборки одной модели у разных организаций — различать их
        # должна как раз организация, она же и единственное отличие.
        rivals = [repo, "deepdml/faster-whisper-large-v3"]
        labels = model_labels(rivals)
        check("одноимённые репозитории различимы по организации",
              len(labels) == 2 and set(labels.values()) == set(rivals),
              " | ".join(labels))

        data = Settings()
        data.remember_model(repo)
        check("репозиторий попадает в историю выбора",
              data.custom_models == [repo],
              str(data.custom_models))

        # --- подписи для выпадающего списка ------------------------------
        check("имя размера остаётся именем размера",
              model_display("large-v3") == "large-v3")
        check("от папки в списке остаётся её имя",
              model_display(str(good)) == "faster-whisper-large-v3",
              model_display(str(good)))

        # Две сборки с одинаковым именем папки в разных каталогах — и обе
        # должны быть выбираемы, иначе список вернёт первую вместо второй.
        twins = [str(root / "a" / "large-v3"), str(root / "b" / "large-v3")]
        labels = model_labels(["large-v3", *twins])
        check("совпавшие имена папок различимы в списке",
              len(labels) == 3 and set(labels.values()) == {"large-v3", *twins},
              " | ".join(labels))

        # Родителя у имени размера нет, и если оно столкнётся вторым, в
        # подписи не должно появиться пустых скобок. В самом приложении
        # размеры идут первыми и до этого не доходит — проверка на то,
        # чтобы подписи не зависели от порядка списка.
        shuffled = model_labels([*twins, "large-v3"])
        check("подпись не зависит от порядка и не пустеет в скобках",
              len(shuffled) == 3 and not any("()" in name for name in shuffled),
              " | ".join(shuffled))

        # --- история выбранных папок --------------------------------------
        data = Settings()
        for index in range(MAX_CUSTOM_MODELS + 3):
            data.remember_model(str(root / f"model-{index}"))
        check("история папок не растёт без предела",
              len(data.custom_models) == MAX_CUSTOM_MODELS,
              f"запомнено {len(data.custom_models)} из {MAX_CUSTOM_MODELS + 3}")
        check("последняя выбранная папка — первая в списке",
              data.custom_models[0] == str(root / f"model-{MAX_CUSTOM_MODELS + 2}"))

        data.remember_model(data.custom_models[-1])
        check("повторный выбор не заводит второй записи",
              len(set(data.custom_models)) == len(data.custom_models),
              f"записей {len(data.custom_models)}")
        data.remember_model("large-v3")
        check("имя размера в историю папок не попадает",
              "large-v3" not in data.custom_models)


class _FakeCapture:
    """Заглушка AudioCapture: VadSegmenter'у нужны только label и out_queue."""

    def __init__(self, label: str):
        self.label = label
        self.out_queue: "queue.Queue[tuple[float, np.ndarray]]" = queue.Queue()


def _run_segmenter(
    cfg: Config, stream: np.ndarray, t0: float, settle: float = 1.5
) -> list[Utterance]:
    """Прогоняет сигнал через сегментатор блоками по read_ms.

    Блоки скармливаются мгновенно, но метки времени проставляются так,
    будто звук шёл в реальном времени начиная с t0 — ровно то, что делает
    поток захвата.
    """
    from callcribe.vad import VadSegmenter

    sr = cfg.sample_rate_target
    size = int(sr * cfg.read_ms / 1000)

    capture = _FakeCapture("Тест")
    out_q: "queue.Queue[Utterance]" = queue.Queue()
    stop = threading.Event()
    pause = threading.Event()

    segmenter = VadSegmenter(capture, cfg, out_q, stop, pause)
    segmenter.start()
    for offset in range(0, len(stream), size):
        block = stream[offset : offset + size]
        capture.out_queue.put((t0 + (offset + len(block)) / sr, block))
    time.sleep(settle)
    stop.set()
    segmenter.join(timeout=5)

    results = []
    while True:
        try:
            results.append(out_q.get_nowait())
        except queue.Empty:
            break
    return results


def test_vad() -> None:
    section("VAD-сегментация")
    cfg = Config(vad_aggressiveness=0)
    sr = cfg.sample_rate_target
    t0 = time.time()

    # 0.5 с тишины, 1.5 с речи, 1.2 с тишины, 1.0 с речи -> две фразы.
    silence = np.zeros(int(1.2 * sr), dtype=np.float32)
    stream = np.concatenate(
        [np.zeros(int(0.5 * sr), np.float32), voiced_signal(1.5, sr), silence,
         voiced_signal(1.0, sr), silence]
    )
    utterances = _run_segmenter(cfg, stream, t0)

    check("две фразы разделены паузой", len(utterances) == 2, f"получено {len(utterances)}")
    if len(utterances) == 2:
        first, second = utterances
        check(
            "длительность первой фразы ~1.5-2.2 с",
            1.4 <= first.duration <= 2.3,
            f"{first.duration:.2f} с",
        )
        # Речь начинается на 0.5 с, преролл 0.3 с -> ждём ~0.2 с от t0.
        check(
            "метка времени — начало фразы, а не конец",
            abs((first.ts - t0) - 0.2) < 0.35,
            f"начало на {first.ts - t0:.2f} с (ожидалось ~0.20)",
        )
        # Вторая фраза стартует на 0.5+1.5+1.2 = 3.2 с, минус преролл -> ~2.9.
        check(
            "промежуток между фразами сохранён",
            2.3 < (second.ts - first.ts) < 3.3,
            f"дельта {second.ts - first.ts:.2f} с (ожидалось ~2.70)",
        )

    # Обрезка хвостовой тишины: сравниваем с конфигом, где не обрезаем.
    untrimmed_cfg = Config(vad_aggressiveness=0, trailing_silence_keep_ms=cfg.end_silence_ms)
    untrimmed = _run_segmenter(untrimmed_cfg, stream, t0)
    if utterances and untrimmed:
        saved = untrimmed[0].duration - utterances[0].duration
        check(
            "хвостовая тишина обрезается",
            saved > 0.3,
            f"короче на {saved:.2f} с ({untrimmed[0].duration:.2f} -> {utterances[0].duration:.2f})",
        )

    # Длинная речь должна резаться по естественным паузам, а не по таймеру.
    # Три "предложения" по 4 с, разделённые паузами в 400 мс: пауза короче
    # end_silence (600 мс), поэтому фраза не считается законченной, но
    # достаточна как место разреза. Именно 400 мс, а не меньше: webrtcvad
    # сглаживает короткие провалы, и на синтетике 250 мс тишины он
    # отмечает лишь 2 кадрами — ниже порога разреза.
    gap = np.zeros(int(0.40 * sr), dtype=np.float32)
    monologue = np.concatenate(
        [voiced_signal(4.0, sr), gap, voiced_signal(4.0, sr), gap,
         voiced_signal(4.0, sr), np.zeros(int(1.5 * sr), np.float32)]
    )
    smart = _run_segmenter(Config(vad_aggressiveness=0, soft_utterance_ms=8_000), monologue, t0)
    blunt = _run_segmenter(Config(vad_aggressiveness=0, soft_utterance_ms=10**9), monologue, t0)

    check(
        "без нарезки по паузам это одна длинная фраза",
        len(blunt) == 1,
        f"фраз: {len(blunt)}, длина {blunt[0].duration:.1f} с" if blunt else "пусто",
    )
    check(
        "нарезка по паузам делит длинную речь",
        len(smart) > len(blunt),
        f"{len(blunt)} -> {len(smart)} фраз ({', '.join(f'{u.duration:.1f}с' for u in smart)})",
    )
    if smart and blunt:
        # Резать по паузам можно только не теряя речь.
        lost = sum(u.duration for u in blunt) - sum(u.duration for u in smart)
        check("речь при этом не теряется", abs(lost) < 1.0, f"расхождение {lost:+.2f} с")
        check(
            "куски укладываются в мягкий предел",
            max(u.duration for u in smart) < 11.0,
            f"самый длинный {max(u.duration for u in smart):.1f} с",
        )

    # Монолог без единой паузы должен нарезаться принудительно.
    long_cfg = Config(vad_aggressiveness=0, max_utterance_ms=2_000, split_overlap_ms=200,
                      soft_utterance_ms=10**9)
    long_stream = np.concatenate([voiced_signal(5.0, sr), np.zeros(int(1.0 * sr), np.float32)])
    pieces = _run_segmenter(long_cfg, long_stream, t0)
    check("длинный монолог нарезан на куски", len(pieces) >= 2, f"кусков: {len(pieces)}")
    if len(pieces) >= 2:
        ordered = all(pieces[i].ts < pieces[i + 1].ts for i in range(len(pieces) - 1))
        check("время кусков строго возрастает", ordered,
              " -> ".join(f"{p.ts - t0:.2f}" for p in pieces))


def _voiced_frame_counts(utterances, frame_len: int) -> Counter:
    """Сколько раз каждый звучащий кадр попал в отданные фразы.

    Кадры тишины не считаем: они побитово одинаковы (нули), и одинаковость
    в них ничего не означает. Интересен только звук.
    """
    counts: Counter = Counter()
    for utt in utterances:
        for offset in range(0, len(utt.audio) - frame_len + 1, frame_len):
            frame = utt.audio[offset : offset + frame_len]
            if float(np.max(np.abs(frame))) > 1e-4:
                counts[frame.tobytes()] += 1
    return counts


def _duplicated_frames(utterances, frame_len: int) -> int:
    return sum(n - 1 for n in _voiced_frame_counts(utterances, frame_len).values() if n > 1)


def _worst_time_overlap(utterances) -> float:
    """Насколько соседние фразы одного канала налезают друг на друга, в мс.

    Отрицательное значение — между ними промежуток, это норма.
    """
    worst = -1e9
    ordered = sorted(utterances, key=lambda u: u.ts)
    for prev, nxt in zip(ordered, ordered[1:]):
        worst = max(worst, (prev.ts + prev.duration - nxt.ts) * 1000)
    return worst


def test_duplicates() -> None:
    """Повторы в расшифровке — то, что видно глазом как «текст задвоился».

    Механизма три, и путать их нельзя:
      1. сегментатор отдал один и тот же звук дважды — это был бы наш баг;
      2. перехлёст при жёсткой нарезке — наш умысел, но он обязан быть
         ровно тем, который заказан в split_overlap_ms;
      3. эхо колонок в микрофон — фраза приходит по обоим каналам сразу;
         это не сбой конвейера, а работа без наушников.
    """
    section("Повторы в расшифровке")
    from callcribe.vad import VadSegmenter

    sr = Config().sample_rate_target
    t0 = time.time()

    # --- 1. Обычная речь: ни один кадр не уходит дважды ------------------
    cfg = Config(vad_aggressiveness=0)
    two_phrases = np.concatenate([
        np.zeros(int(0.5 * sr), np.float32),
        chirp(1.5, sr, 100.0, 170.0),
        np.zeros(int(1.2 * sr), np.float32),
        chirp(1.0, sr, 200.0, 260.0),
        np.zeros(int(1.2 * sr), np.float32),
    ])
    utterances = _run_segmenter(cfg, two_phrases, t0)
    check("две фразы через паузу — звук не задвоился",
          _duplicated_frames(utterances, cfg.frame_len) == 0,
          f"фраз: {len(utterances)}, повторных кадров: "
          f"{_duplicated_frames(utterances, cfg.frame_len)}")

    # --- 2. Нарезка длинной речи по паузам -------------------------------
    gap = np.zeros(int(0.40 * sr), dtype=np.float32)
    monologue = np.concatenate([
        chirp(4.0, sr, 100.0, 150.0), gap,
        chirp(4.0, sr, 160.0, 210.0), gap,
        chirp(4.0, sr, 220.0, 270.0), np.zeros(int(1.5 * sr), np.float32),
    ])
    soft = _run_segmenter(Config(vad_aggressiveness=0, soft_utterance_ms=8_000), monologue, t0)
    dups = _duplicated_frames(soft, cfg.frame_len)
    check("нарезка по паузам не дублирует звук", dups == 0,
          f"кусков: {len(soft)}, повторных кадров: {dups}")
    check("куски по времени не налезают друг на друга",
          _worst_time_overlap(soft) <= 1.0,
          f"худший перехлёст {_worst_time_overlap(soft):+.0f} мс")

    # --- 3. Жёсткая нарезка: перехлёст ровно заказанный ------------------
    # Речь без единой паузы (сплошной чирп) — режется по таймеру, и вот
    # ЗДЕСЬ повтор запланирован: иначе слово на стыке пропадёт целиком.
    seamless = np.concatenate([chirp(5.0, sr, 100.0, 260.0),
                               np.zeros(int(1.0 * sr), np.float32)])
    hard_cfg = Config(vad_aggressiveness=0, max_utterance_ms=2_000,
                      split_overlap_ms=200, soft_utterance_ms=10**9)
    hard = _run_segmenter(hard_cfg, seamless, t0)
    dups = _duplicated_frames(hard, hard_cfg.frame_len)
    budget = max(0, len(hard) - 1) * hard_cfg.overlap_frames
    check("перехлёст при жёсткой нарезке не больше заказанного",
          len(hard) >= 2 and 0 < dups <= budget,
          f"кусков: {len(hard)}, повторных кадров: {dups}, предел {budget}")
    check("перехлёст виден и по времени",
          0 < _worst_time_overlap(hard) <= hard_cfg.split_overlap_ms + 1,
          f"{_worst_time_overlap(hard):+.0f} мс при заказанных "
          f"{hard_cfg.split_overlap_ms}")

    # Тот же поток без перехлёста — повторов не должно остаться совсем.
    no_overlap_cfg = Config(vad_aggressiveness=0, max_utterance_ms=2_000,
                            split_overlap_ms=0, soft_utterance_ms=10**9)
    plain = _run_segmenter(no_overlap_cfg, seamless, t0)
    dups = _duplicated_frames(plain, no_overlap_cfg.frame_len)
    check("при split_overlap_ms=0 повторов нет вовсе", dups == 0,
          f"кусков: {len(plain)}, повторных кадров: {dups}")

    # --- 4. Зацикливание декодера ----------------------------------------
    # Whisper повторяет фразу по кругу; на двух-трёх повторах сжатие до
    # порога не дотягивает, ловить обязан детектор оборотов.
    looped = [
        "Надо править контекст Entity Framework. Надо править контекст Entity Framework.",
        "Миграция базы данных не накатилась. Миграция базы данных не накатилась.",
        "Давай вынесем это в middleware. Давай вынесем это в middleware. "
        "Давай вынесем это в middleware.",
        "Продолжение следует. Продолжение следует. Продолжение следует. Продолжение следует.",
    ]
    for text in looped:
        check(f"отсеян повтор фразы: {text[:38]!r}...", filters.is_hallucination(text))

    # Настоящая речь, которая ЛЕГАЛЬНО повторяется. Первая строка — из
    # реальной расшифровки: человек считал вслух.
    genuine = [
        "Раз, два, три. Раз, два, три.",
        "Да, конечно, конечно.",
        "Нет, нет, я про другое",
        "It's burning, it's burning",
    ]
    for text in genuine:
        check(f"живой повтор сохранён: {text!r}", not filters.is_hallucination(text))

    # --- 5. Эхо между каналами -------------------------------------------
    # Работа без наушников: голос из колонок уходит в loopback И попадает
    # в микрофон. Сегментатор обязан отдать ДВЕ фразы — на уровне звука
    # склеить их он не может и не должен. Эхо убирается позже, по тексту
    # и времени уже распознанных строк: см. echo.py и test_echo().
    from callcribe.models import Line
    from callcribe.transcript import TranscriptWriter

    phrase = np.concatenate([np.zeros(int(0.3 * sr), np.float32),
                             chirp(1.5, sr, 120.0, 180.0),
                             np.zeros(int(1.2 * sr), np.float32)])
    echo_q: "queue.Queue[Utterance]" = queue.Queue()
    for label, delay in (("them", 0.0), ("me", 0.12)):
        capture = _FakeCapture(label)
        stop, pause = threading.Event(), threading.Event()
        segmenter = VadSegmenter(capture, cfg, echo_q, stop, pause)
        segmenter.start()
        size = int(sr * cfg.read_ms / 1000)
        for offset in range(0, len(phrase), size):
            block = phrase[offset : offset + size]
            capture.out_queue.put((t0 + delay + (offset + len(block)) / sr, block))
        time.sleep(1.5)
        stop.set()
        segmenter.join(timeout=5)

    echoed = []
    while True:
        try:
            echoed.append(echo_q.get_nowait())
        except queue.Empty:
            break
    labels = sorted(utt.label for utt in echoed)
    check("эхо даёт по фразе на каждый канал, а не одну",
          labels == ["me", "them"], f"метки: {labels}")

    # И вот почему это выглядит как баг: при show_speaker_labels=False
    # обе строки в файле неразличимы.
    same = [Line(t0, "them", "Одно и то же"), Line(t0 + 0.12, "me", "Одно и то же")]
    hidden = TranscriptWriter(Config(show_speaker_labels=False))
    shown = TranscriptWriter(Config(show_speaker_labels=True))
    check(
        "без меток говорящих эхо неотличимо от сбоя",
        len({hidden._format(line)[10:] for line in same}) == 1
        and len({shown._format(line)[10:] for line in same}) == 2,
        "с метками — две разные строки, без меток — две одинаковых",
    )


def _echo_line(label: str, start: float, end: float, text: str, t0: float = 1_000.0):
    from callcribe.models import Line

    return Line(t0 + start, label, text, t0 + end)


def _echo_verdict(me, them, cfg: Config | None = None):
    """Решение по одной строке «Я»: (итог, строка-результат)."""
    from callcribe.echo import strip_echo

    result = strip_echo(me, them, cfg or Config())
    if result is None:
        return "выброшена", None
    if result is me:
        return "не тронута", result
    return "обрезана", result


def _segment_intervals(cfg: Config, signal: np.ndarray, t0: float):
    return [(u.ts, u.ts + u.duration) for u in _run_segmenter(cfg, signal, t0, settle=0.8)]


def test_echo() -> None:
    """Эхо колонок в микрофоне: строки «Я», повторяющие собеседника.

    Проверяется чистая логика (echo.py) на тексте и времени — без модели и
    без звука. Тексты подобраны под то, как whisper пишет один и тот же
    звук дважды: регистр, пунктуация, окончания, «3» вместо «three».
    Половина проверок — обратная сторона: собственная речь, похожая на
    эхо, обязана остаться нетронутой.
    """
    section("Эхо колонок в микрофоне")
    from callcribe.echo import EchoFilter, strip_echo
    from callcribe.models import Line

    me, them = "me", "them"
    L = _echo_line

    # --- 1. Строка «Я» — эхо целиком -------------------------------------
    question = L(them, 0.21, 2.76, "Did you push the fix to staging?")
    verdict, _ = _echo_verdict(L(me, 0.00, 2.85, "Did you push the fix to staging?"), [question])
    check("чистое эхо выброшено", verdict == "выброшена", verdict)

    cases = [
        ("регистр, пунктуация, окончание",
         L(me, 0.1, 3.0, "миграция базы данных не накатилось надо смотреть логи"),
         [L(them, 0.2, 2.9, "Миграция базы данных не накатилась, надо смотреть логи.")]),
        ("«we will … 3» против «we'll … three»",
         L(me, 0.1, 2.9, "We will deploy it on Thursday at 3."),
         [L(them, 0.2, 2.8, "We'll deploy it on Thursday at three.")]),
        ("эхо поймало только часть фразы",
         L(me, 0.6, 2.0, "look at the logs first"),
         [L(them, 0.2, 2.0, "Let's look at the logs first.")]),
        ("одна строка «Я» на две строки собеседника",
         L(me, 0.1, 4.6, "Let's look at the logs first, then we decide about the rollback."),
         [L(them, 0.2, 2.0, "Let's look at the logs first."),
          L(them, 2.6, 4.5, "Then we decide about the rollback.")]),
        ("короткое эхо в два слова",
         L(me, 0.25, 0.95, "Okay, thanks."),
         [L(them, 0.2, 0.9, "Okay, thanks.")]),
    ]
    for name, line, history in cases:
        verdict, _ = _echo_verdict(line, history)
        check(f"эхо выброшено: {name}", verdict == "выброшена", verdict)

    # --- 2. Эхо и своя речь в одной строке --------------------------------
    # Ответил сразу, как собеседник договорил: сегментатор микрофона не
    # дождался паузы, и эхо с ответом ушли одной фразой.
    verdict, result = _echo_verdict(
        L(me, 0.00, 4.32, "Did you push the fix to staging? Yes, pushed it an hour ago."),
        [question],
    )
    text = result.text if result else None
    check("эхо + быстрый ответ — остался только ответ",
          text == "Yes, pushed it an hour ago.", repr(text))
    check("начало ответа сдвинуто за эхо — в файле он встанет после вопроса",
          result is not None and result.ts > question.ts and result.end == 1_000.0 + 4.32,
          f"начало +{result.ts - 1_000.0:.2f} с, вопрос с +0.21 с" if result else "")

    verdict, result = _echo_verdict(
        L(me, 0.0, 4.0, "Yes. Did you push the fix to staging?"),
        [L(them, 1.0, 4.0, "Did you push the fix to staging?")],
    )
    check("ответ на прошлую реплику + эхо новой — ответ остался",
          result is not None and result.text == "Yes.",
          repr(result.text if result else None))

    # Одновременная речь: реплика посреди фразы собеседника. Её слов в
    # его строке нет — остаются только они.
    talk = [
        ("en", L(me, 0.1, 4.1,
                 "So the migration failed, wait, really? Because the connection string was wrong."),
         L(them, 0.2, 4.0, "So the migration failed because the connection string was wrong."),
         "Wait, really?"),
        ("ru", L(me, 0.1, 4.2,
                 "Короче, миграция упала, подожди, а почему? Потому что строка подключения была кривая."),
         L(them, 0.2, 4.0, "Короче, миграция упала, потому что строка подключения была кривая."),
         "Подожди, а почему?"),
    ]
    for lang, line, original, expected in talk:
        verdict, result = _echo_verdict(line, [original])
        got = result.text if result else None
        check(f"одновременная речь ({lang}) — своя вставка сохранена, эхо вокруг вырезано",
              got == expected, repr(got))

    # Одновременная речь, где whisper записал своё слово НА МЕСТЕ чужого:
    # выравнивание видит подмену, а не вставку. Решение в пользу своей речи.
    verdict, result = _echo_verdict(
        L(me, 0.1, 3.0, "Did you push the wait fix to staging?"),
        [L(them, 0.2, 3.0, "Did you push the code fix to staging?")],
    )
    check("своё слово на месте чужого внутри эха — сохранено",
          result is not None and result.text == "Wait",
          repr(result.text if result else None))

    # Искажённый край эха: «3» против «three» сразу перед ответом. Без
    # чистки краёв в строке осталось бы «3. Sounds good.»
    verdict, result = _echo_verdict(
        L(me, 0.1, 3.6, "We deploy on Thursday at 3. Sounds good."),
        [L(them, 0.2, 2.8, "We deploy on Thursday at three.")],
    )
    check("искажённый край эха («3» / «three») вырезан вместе с эхом",
          result is not None and result.text == "Sounds good.",
          repr(result.text if result else None))

    verdict, result = _echo_verdict(
        L(me, 0.0, 5.0, "Thursday at three? Thursday at three."),
        [L(them, 0.2, 2.8, "Thursday at three?")],
    )
    check("эхо + дословный переспрос в одной строке — переспрос остался",
          result is not None and result.text == "Thursday at three.",
          repr(result.text if result else None))

    verdict, result = _echo_verdict(
        L(me, 0.0, 3.6, "Did you push the fix? Fixed, yes."),
        [L(them, 0.2, 3.5, "Did you push the fix to staging?")],
    )
    check("ответ, похожий на недосказанный хвост эха, не съеден",
          result is not None and result.text == "Fixed, yes.",
          repr(result.text if result else None))

    # --- 2б. Короткий ответ после эха -----------------------------------
    # Остаток после эха — это своя речь, как бы коротка она ни была.
    # Фильтр галлюцинаций (он выбросил бы «No.», «Да.», «Ok.», «Thank
    # you.») к остатку не применяется.
    q_en = [L(them, 0.2, 2.0, "Did you push the fix?")]
    q_ru = [L(them, 0.2, 2.0, "Ты выкатил фикс на стенд?")]
    answers = [(q_en, "Did you push the fix? ", a) for a in
               ("Yes.", "No.", "Ok.", "Sure.", "Bye.", "Thank you.")]
    answers += [(q_ru, "Ты выкатил фикс на стенд? ", a) for a in ("Да.", "Нет.", "Ага.", "Угу.")]
    for history, asked, answer in answers:
        verdict, result = _echo_verdict(L(me, 0.0, 3.0, asked + answer), history)
        check(f"короткий ответ после эха сохранён: {answer!r}",
              result is not None and result.text == answer,
              repr(result.text if result else None))

    tricky = [
        ("эхо потеряло «yet» — «Yes» не принят за его искажение",
         L(me, 0.0, 3.0, "Did you push the fix? Yes."),
         [L(them, 0.2, 2.2, "Did you push the fix yet?")], "Yes."),
        ("вопрос с хвостиком «, да?», эхо хвостик потеряло",
         L(me, 0.0, 2.2, "Ты посмотрел логи? Да."),
         [L(them, 0.1, 1.5, "Ты посмотрел логи, да?")], "Да."),
        ("вопрос с хвостиком «, да?», эхо его сохранило",
         L(me, 0.0, 2.4, "Ты посмотрел логи, да? Да."),
         [L(them, 0.1, 1.5, "Ты посмотрел логи, да?")], "Да."),
        ("«right?» в конце вопроса и «Right.» в ответ",
         L(me, 0.0, 2.6, "It works on staging, right? Right."),
         [L(them, 0.1, 1.9, "It works on staging, right?")], "Right."),
        ("вопрос в одно слово — эхо целым предложением",
         L(me, 0.0, 1.6, "Готово? Да."), [L(them, 0.1, 0.8, "Готово?")], "Да."),
        ("вопрос в два слова — эхо целым предложением",
         L(me, 0.0, 2.0, "All good? Yes, all good."),
         [L(them, 0.1, 1.2, "All good?")], "Yes, all good."),
    ]
    for name, line, history, expected in tricky:
        verdict, result = _echo_verdict(line, history)
        check(f"своё после эха сохранено: {name}",
              result is not None and result.text == expected,
              repr(result.text if result else None))

    verdict, _ = _echo_verdict(L(me, 0.0, 1.6, "Готово? Да."),
                               [L(them, 0.1, 1.2, "Готово к релизу?")])
    check("своё предложение против НАЧАЛА чужого — не эхо целым предложением",
          verdict == "не тронута", verdict)

    # --- 3. Своя речь, которую трогать нельзя ----------------------------
    own = [
        ("собеседник молчит",
         L(me, 0.2, 2.0, "I will check the pipeline logs."), []),
        ("собеседник говорит о другом одновременно",
         L(me, 0.2, 4.0, "I will check the pipeline logs after lunch today."),
         [L(them, 0.1, 4.2, "We also need to update the documentation for the release.")]),
        ("переспросил дословно после паузы",
         L(me, 3.2, 4.6, "Thursday at three."), [L(them, 0.2, 2.8, "Thursday at three?")]),
        ("переспросил дословно почти без паузы",
         L(me, 3.0, 4.0, "Thursday at three."), [L(them, 0.2, 2.8, "Thursday at three?")]),
        ("«да» в ответ на «да» — после, а не одновременно",
         L(me, 1.0, 1.4, "Yes."), [L(them, 0.2, 0.6, "Yes.")]),
        ("«да» поддакнул посреди его фразы",
         L(me, 1.4, 1.8, "Yes."), [L(them, 0.2, 2.8, "Yes, exactly, that is the plan.")]),
        ("два общих слова — не эхо",
         L(me, 0.3, 2.3, "I think the fix is risky."), [L(them, 0.2, 2.5, "Did you push the fix?")]),
        ("та же фраза, но через полминуты",
         L(me, 40.0, 42.5, "Did you push the fix to staging?"), [question]),
        ("строка без времени конца",
         Line(1_000.0, me, "Did you push the fix to staging?"), [Line(1_060.0, them, "Hi")]),
    ]
    for name, line, history in own:
        verdict, _ = _echo_verdict(line, history)
        check(f"своя речь не тронута: {name}", verdict == "не тронута", verdict)

    # Порог по числу слов решает только для куска, который не целое
    # предложение: эхо целой строкой или целым предложением идёт другим
    # путём. Поэтому — одновременная речь, где эхо рвётся посреди фразы.
    verdict, _ = _echo_verdict(
        L(me, 0.1, 4.1,
          "So the migration failed, wait, really? Because the connection string was wrong."),
        [L(them, 0.2, 4.0, "So the migration failed because the connection string was wrong.")],
        Config(echo_min_run=99),
    )
    check("пороги берутся из Config", verdict == "не тронута",
          "echo_min_run=99 — эхо вокруг вставки остаётся")
    verdict, _ = _echo_verdict(L(me, 0.25, 0.95, "Okay, thanks."),
                               [L(them, 0.2, 0.9, "Okay, thanks.")],
                               Config(echo_short_overlap=1.01))
    check("порог наложения для эха во всю строку — тоже из Config", verdict == "не тронута",
          "echo_short_overlap=1.01 — короткое эхо остаётся")

    # --- 4. Поток строк: порядок, ожидание, остановка --------------------
    echo = L(me, 0.00, 2.85, "Did you push the fix to staging?")
    flt = EchoFilter(Config())
    first = flt.push(question, now=0.0)
    check("строка собеседника проходит сразу и без изменений",
          first == [question] and first[0] is question)
    check("эхо, пришедшее после оригинала, выброшено сразу",
          flt.push(echo, now=0.1) == [] and flt.held == 0 and flt.dropped == 1,
          f"держится {flt.held}, выброшено {flt.dropped}")

    flt = EchoFilter(Config())
    early = flt.push(echo, now=0.0)
    check("эхо, пришедшее РАНЬШЕ оригинала, придержано", early == [] and flt.held == 1)
    later = flt.push(question, now=0.8)
    check("а с приходом оригинала выброшено", later == [question] and flt.held == 0,
          f"вышло {[line.label for line in later]}")

    flt = EchoFilter(Config(echo_hold_s=2.0))
    mine = L(me, 0.2, 2.0, "I will check the pipeline logs.")
    check("своя строка при молчащем собеседнике ждёт не дольше echo_hold_s",
          flt.push(mine, now=0.0) == [] and flt.poll(now=1.9) == []
          and flt.poll(now=2.0) == [mine])

    flt = EchoFilter(Config())
    flt.push(mine, now=0.0)
    released = flt.advance(1_000.0 + 2.0, now=0.1)
    check("advance(): собеседник распознан дальше строки — отпущена без ожидания",
          released == [mine], f"вышло {len(released)}")

    flt = EchoFilter(Config())
    reply = L(me, 0.00, 4.32, "Did you push the fix to staging? Yes, pushed it an hour ago.")
    flt.push(reply, now=0.0)
    out = flt.push(question, now=0.5)
    # Строка «Я» тянется на 1.5 с дальше строки собеседника: там он мог
    # сказать ещё что-то, и его строка, возможно, ещё распознаётся.
    check("строка «Я», которая длиннее оригинала, ждёт дальше",
          out == [question] and flt.held == 1, f"держится {flt.held}")
    out = flt.poll(now=2.0)
    check("по сроку ожидания выходит уже обрезанной",
          [line.text for line in out] == ["Yes, pushed it an hour ago."] and flt.trimmed == 1,
          repr([line.text for line in out]))

    # Остановка: придержано и эхо, и эхо с ответом, и своя речь. Все три
    # строки тянутся дальше конца строки собеседника (+ допуск) — поэтому
    # и придержаны, — и решить их может только flush().
    flt = EchoFilter(Config())
    flt.push(L(them, 0.2, 2.8, "Did you push the fix to staging?"), now=0.0)
    held_lines = [
        L(me, 0.0, 3.4, "Did you push the fix to staging?"),            # эхо с хвостом VAD
        L(me, 0.0, 4.4, "Did you push the fix to staging? Yes, an hour ago."),
        L(me, 10.0, 12.0, "Let me check the dashboard."),
    ]
    pushed = [flt.push(line, now=0.1) for line in held_lines]
    check("перед остановкой придержаны все три строки «Я»",
          pushed == [[], [], []] and flt.held == 3, f"держится {flt.held}")
    rest = flt.flush()
    check("flush(): эхо среди придержанного выброшено, эхо с ответом обрезано",
          [line.text for line in rest] == ["Yes, an hour ago.", "Let me check the dashboard."]
          and flt.dropped == 1 and flt.trimmed == 1,
          repr([line.text for line in rest]))
    check("flush(): своя строка вышла как есть, ничего не осталось",
          rest[-1:] == [held_lines[2]] and rest[-1] is held_lines[2] and flt.held == 0)
    check("flush() без придержанного — пусто", EchoFilter(Config()).flush() == [])

    flt = EchoFilter(Config(echo_history_s=30.0))
    flt.push(question, now=0.0)
    flt.push(L(them, 60.0, 61.0, "Okay."), now=1.0)
    late = L(me, 0.1, 2.8, "Did you push the fix to staging?")
    check("старые строки собеседника забываются (echo_history_s)",
          flt.push(late, now=1.0) == [late], "через минуту совпадать не с чем")

    off = EchoFilter(Config(echo_filter=False))
    check("echo_filter=False — всё проходит как есть",
          off.push(echo, now=0.0) == [echo] and off.held == 0)

    other = L("кто-то", 0.0, 2.85, "Did you push the fix to staging?")
    check("строки с чужой меткой фильтр не трогает",
          EchoFilter(Config()).push(other, now=0.0) == [other])

    # --- 5. Время — от настоящего сегментатора ---------------------------
    # Интервалы строк не выдуманы, а получены тем же VadSegmenter, что
    # работает в приложении: эхо тише, VAD режет его не там же, где
    # оригинал, а быстрый ответ склеивается с эхом в одну фразу.
    cfg = Config()
    sr = cfg.sample_rate_target
    rng = np.random.default_rng(0)

    def echo_of(x: np.ndarray) -> np.ndarray:
        room = np.zeros(int(0.05 * sr), np.float32)
        room[0] = 1.0
        room[1:] = rng.normal(0, 0.02, len(room) - 1) * np.exp(-np.arange(1, len(room)) / 200)
        y = np.convolve(x, room)[: len(x)] * 0.25
        y = np.concatenate([np.zeros(int(0.08 * sr), np.float32), y])[: len(x)]
        return (y + rng.normal(0, 0.002, len(x))).astype(np.float32)

    t0 = 1_000.0
    speech = chirp(2.0, sr, 110.0, 170.0)
    answer = chirp(1.2, sr, 200.0, 260.0)
    loop = np.concatenate([np.zeros(int(0.5 * sr), np.float32), speech,
                           np.zeros(int(3.0 * sr), np.float32)])
    mic_echo = echo_of(loop)
    mic_reply = mic_echo.copy()
    mic_reply[int(2.85 * sr): int(2.85 * sr) + len(answer)] += answer

    loop_spans = _segment_intervals(cfg, loop, t0)
    echo_spans = _segment_intervals(cfg, mic_echo, t0)
    reply_spans = _segment_intervals(cfg, mic_reply, t0)
    shape_ok = len(loop_spans) == len(echo_spans) == len(reply_spans) == 1
    check("сегментатор: эхо — одна фраза, эхо с ответом — тоже одна",
          shape_ok,
          f"собеседник {len(loop_spans)}, эхо {len(echo_spans)}, эхо+ответ {len(reply_spans)}")
    if shape_ok:
        (l0, l1), (e0, e1), (r0, r1) = loop_spans[0], echo_spans[0], reply_spans[0]
        original = Line(l0, them, "Did you push the fix to staging?", l1)
        verdict, _ = _echo_verdict(Line(e0, me, "Did you push the fix to staging?", e1), [original])
        check("на интервалах сегментатора чистое эхо выброшено", verdict == "выброшена",
              f"собеседник {l0 - t0:.2f}..{l1 - t0:.2f} с, эхо {e0 - t0:.2f}..{e1 - t0:.2f} с")
        verdict, result = _echo_verdict(
            Line(r0, me, "Did you push the fix to staging? Yes, pushed it an hour ago.", r1),
            [original],
        )
        check("на интервалах сегментатора от эха с ответом остался ответ",
              result is not None and result.text == "Yes, pushed it an hour ago."
              and result.ts > original.ts,
              f"{result.text!r} с +{result.ts - t0:.2f} с, фраза «Я» {r0 - t0:.2f}..{r1 - t0:.2f} с"
              if result else repr(None))

    # --- 6. Строка из распознавания несёт время конца --------------------
    check("Line без end — строка-точка, как раньше", Line(1.0, me, "x").end is None)
    _check_worker_line_end()


class _SpeakingModel:
    """Заглушка whisper, которая «распознаёт» одну и ту же фразу."""

    class _Segment:
        text = "Надо проверить логи деплоя"
        no_speech_prob = 0.0
        avg_logprob = -0.1

    def transcribe(self, audio, **kwargs):
        return iter([self._Segment()]), _FakeInfo(kwargs.get("language"), ())


def _check_worker_line_end() -> None:
    """Поток распознавания ставит строке время конца = начало + длина звука."""
    import tempfile

    from callcribe.asr import TranscriberWorker
    from callcribe.status import Notifier
    from callcribe.transcript import TranscriptWriter

    with tempfile.TemporaryDirectory() as folder:
        cfg = Config(output_dir=__import__("pathlib").Path(folder), language="ru")
        source: "queue.Queue[Utterance]" = queue.Queue()
        shown: queue.Queue = queue.Queue()
        stop = threading.Event()
        writer = TranscriptWriter(cfg)
        worker = TranscriberWorker(cfg, source, shown, stop, Notifier(), writer)
        worker._load_model = lambda: _SpeakingModel()
        worker.device_label = "fake · cpu/int8"

        start = 1_700_000_000.0
        source.put(Utterance("me", start, np.zeros(int(2.5 * 16_000), np.float32)))
        stop.set()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            worker.run()
        writer.finalize()

        lines = []
        while not shown.empty():
            lines.append(shown.get_nowait())
        ok = len(lines) == 1 and lines[0].end is not None and abs(lines[0].end - (start + 2.5)) < 1e-6
        check("распознанная строка несёт время конца — начало + длина звука", ok,
              f"длина {lines[0].end - lines[0].ts:.2f} с" if ok else f"строк: {len(lines)}")


class _ScriptedSegment:
    no_speech_prob = 0.0
    avg_logprob = -0.1

    def __init__(self, text: str) -> None:
        self.text = text


class _ScriptedModel:
    """Заглушка whisper: текст фразы выбирается по метке в первом сэмпле."""

    def __init__(self, texts: dict[int, str], delay: float = 0.0) -> None:
        self.texts = texts
        self.delay = delay

    def transcribe(self, audio, **kwargs):
        if self.delay:
            time.sleep(self.delay)
        key = int(round(float(audio[0]) * 1000))
        return iter([_ScriptedSegment(self.texts[key])]), _FakeInfo(kwargs.get("language"), ())


class _FakeProducer:
    """Вместо наблюдателя захвата: жив ли и докуда «рассчитался» собеседник."""

    def __init__(self, settled: float | None, alive: bool = False) -> None:
        self.settled = settled
        self.alive = alive
        self.asked: list[str] = []

    def is_alive(self) -> bool:
        return self.alive

    def settled_until(self, label: str) -> float | None:
        self.asked.append(label)
        return self.settled


def _scripted_utt(label: str, key: int, start: float, seconds: float) -> Utterance:
    audio = np.zeros(int(seconds * 16_000), np.float32)
    audio[0] = key / 1000
    return Utterance(label, start, audio)


def _echo_worker(folder: str, texts: dict[int, str], producer, delay: float = 0.0, **cfg_kw):
    from pathlib import Path

    from callcribe.asr import TranscriberWorker
    from callcribe.status import Notifier
    from callcribe.transcript import TranscriptWriter

    cfg = Config(output_dir=Path(folder), language="en", show_speaker_labels=True, **cfg_kw)
    writer = TranscriptWriter(cfg)
    worker = TranscriberWorker(cfg, queue.Queue(), queue.Queue(), threading.Event(),
                               Notifier(), writer)
    model = _ScriptedModel(texts, delay)
    worker._load_model = lambda: model
    worker.model = model
    worker.device_label = "fake · cpu/int8"
    worker.producer = producer
    return worker, writer


def _shown(worker) -> list[tuple[str, str]]:
    out = []
    while not worker.gui_queue.empty():
        line = worker.gui_queue.get_nowait()
        out.append((line.label, line.text))
    return out


def _saved(path) -> list[str]:
    """Строки реплик из сохранённого файла — без заголовка и времени."""
    if path is None:
        return []
    body = [row for row in path.read_text(encoding="utf-8").splitlines() if row.startswith("`")]
    return [row.split(" ", 1)[1] for row in body]


def _quiet(call):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return call()


def test_echo_worker() -> None:
    """Фильтр эха в потоке распознавания: окно, файл и остановка."""
    section("Эхо в потоке распознавания")
    import tempfile

    from callcribe.i18n import speaker
    from callcribe.models import Line

    me, them = "me", "them"
    base = time.time() - 120          # звонок шёл две минуты назад
    texts = {
        1: "Did you push the fix to staging?",
        2: "Did you push the fix to staging?",
        3: "Did you push the fix to staging? Yes, an hour ago.",
        4: "Let me check the dashboard.",
        5: "Did you push the fix to staging? No.",
    }
    Me, Them = speaker(me), speaker(them)

    # --- 1. Порядок в очереди: оригинал, потом эхо ----------------------
    with tempfile.TemporaryDirectory() as folder:
        worker, writer = _echo_worker(folder, texts, _FakeProducer(settled=time.time()))
        worker.q.put(_scripted_utt(them, 1, base + 0.21, 2.55))
        worker.q.put(_scripted_utt(me, 2, base + 0.00, 2.85))
        worker.stop_event.set()
        _quiet(worker.run)
        shown = _shown(worker)
        saved = _saved(writer.finalize())
        check("эхо после оригинала — ни в окне, ни в файле",
              shown == [(them, texts[1])] and saved == [f"**{Them}** {texts[1]}"],
              f"окно {shown}, файл {saved}")

    # --- 2. Эхо распознано раньше оригинала -----------------------------
    # Микрофон закрыл фразу первым: в очереди эхо стоит ПЕРЕД оригиналом.
    # Строка «Я» ждёт, потому что фраза собеседника ещё в очереди.
    with tempfile.TemporaryDirectory() as folder:
        worker, writer = _echo_worker(folder, texts, _FakeProducer(settled=time.time()))
        worker.q.put(_scripted_utt(me, 2, base + 0.00, 2.85))
        worker.q.put(_scripted_utt(them, 1, base + 0.21, 2.55))
        worker.stop_event.set()
        _quiet(worker.run)
        shown = _shown(worker)
        saved = _saved(writer.finalize())
        check("эхо раньше оригинала (он ещё в очереди) — тоже убрано",
              shown == [(them, texts[1])] and saved == [f"**{Them}** {texts[1]}"],
              f"окно {shown}, файл {saved}")

    # --- 3. Когда строка «Я» выходит сразу, а когда ждёт -----------------
    # Каждый случай — на своём потоке: «докуда рассчитался собеседник»
    # только растёт, и назад его двигать было бы неправдой.
    mine = Line(base + 10.0, me, texts[4], base + 12.0)
    with tempfile.TemporaryDirectory() as folder:
        producer = _FakeProducer(settled=time.time())
        worker, writer = _echo_worker(folder, texts, producer)
        worker._publish(mine)
        check("собеседник молчит — своя строка выходит сразу, без ожидания",
              _shown(worker) == [(me, texts[4])] and worker.echo.held == 0
              and producer.asked == [them],
              f"спрошен канал {producer.asked}")
        writer.finalize()

    with tempfile.TemporaryDirectory() as folder:
        producer = _FakeProducer(settled=base + 9.0)      # он говорит с 9-й секунды
        worker, writer = _echo_worker(folder, texts, producer)
        worker._publish(mine)
        check("собеседник говорит одновременно — своя строка ждёт его фразу",
              _shown(worker) == [] and worker.echo.held == 1
              and worker.echo.hold_s == worker.cfg.echo_max_hold_s,
              f"держится {worker.echo.held}, предел {worker.echo.hold_s} с")
        worker._release_held()
        check("пока его фраза не распознана — ждёт дальше", worker.echo.held == 1)
        producer.settled = time.time()                   # договорил, распознано
        worker._release_held()
        check("договорил — строка вышла", _shown(worker) == [(me, texts[4])])
        writer.finalize()

    with tempfile.TemporaryDirectory() as folder:
        producer = _FakeProducer(settled=time.time())     # сегментатор свободен
        worker, writer = _echo_worker(folder, texts, producer)
        worker.q.put(_scripted_utt(them, 1, base + 9.0, 2.0))
        worker._publish(mine)
        check("фраза собеседника ещё в очереди — ждёт, хоть сегментатор и свободен",
              worker.echo.held == 1, "очередь распознавания тоже в счёт")
        worker.q.get_nowait()
        worker._release_held()
        check("фразу забрали из очереди — строка вышла", _shown(worker) == [(me, texts[4])])
        writer.finalize()

    with tempfile.TemporaryDirectory() as folder:
        worker, writer = _echo_worker(folder, texts, _FakeProducer(settled=None))
        worker._publish(mine)
        check("узнать не у кого — короткий предел echo_hold_s, а не страховочный",
              worker.echo.hold_s == worker.cfg.echo_hold_s and worker.echo.held == 1)
        worker.flush_held()
        writer.finalize()

    with tempfile.TemporaryDirectory() as folder:
        worker, writer = _echo_worker(folder, texts, None)
        worker._publish(mine)
        check("без наблюдателя захвата — тоже короткий предел",
              worker.echo.hold_s == worker.cfg.echo_hold_s and worker.echo.held == 1)
        worker.flush_held()
        check("flush_held() отдаёт её в окно", _shown(worker) == [(me, texts[4])])
        writer.finalize()

    # --- 4. Остановка: придержанное — до finalize() -----------------------
    # Собеседник «всё ещё говорит» (его сегментатор застрял на начале
    # звонка), поэтому ни одна строка «Я» не выходит до самой остановки.
    with tempfile.TemporaryDirectory() as folder:
        worker, writer = _echo_worker(folder, texts, _FakeProducer(settled=base - 1.0))
        worker.q.put(_scripted_utt(them, 1, base + 0.2, 2.6))
        worker.q.put(_scripted_utt(me, 2, base + 0.0, 3.4))      # эхо
        worker.q.put(_scripted_utt(me, 3, base + 0.0, 4.4))      # эхо + ответ
        worker.q.put(_scripted_utt(me, 4, base + 10.0, 2.0))     # своя речь
        worker.stop_event.set()
        _quiet(worker.run)
        shown = _shown(worker)
        saved = _saved(writer.finalize())
        check("остановка: придержанное решено и записано до finalize()",
              saved == [f"**{Them}** {texts[1]}", f"**{Me}** Yes, an hour ago.",
                        f"**{Me}** {texts[4]}"],
              f"файл {saved}")
        check("остановка: в окно ушло то же самое",
              shown == [(them, texts[1]), (me, "Yes, an hour ago."), (me, texts[4])],
              f"окно {shown}")
        check("после остановки ничего не придержано", worker.echo.held == 0)

    # --- 5. Поток не уложился в таймаут остановки ------------------------
    # Распознавание медленное, захват «ещё жив» — поток не закончит сам.
    # finish() обязан отпустить придержанное из главного потока.
    with tempfile.TemporaryDirectory() as folder:
        producer = _FakeProducer(settled=base - 1.0, alive=True)
        worker, writer = _echo_worker(folder, texts, producer, delay=0.05)
        worker.q.put(_scripted_utt(them, 1, base + 0.2, 2.6))
        worker.q.put(_scripted_utt(me, 5, base + 0.0, 3.4))
        worker.q.put(_scripted_utt(me, 4, base + 10.0, 2.0))
        worker.stop_event.set()
        _quiet(worker.start)
        _wait_until(lambda: worker.echo.held == 2 and worker.q.empty())
        held_before = worker.echo.held
        worker.finish(timeout=0.2)
        still_running = worker.is_alive()
        saved = _saved(writer.finalize())
        check("finish(): поток ещё работает, а придержанное уже в файле",
              held_before == 2 and still_running
              and saved == [f"**{Them}** {texts[1]}", f"**{Me}** No.", f"**{Me}** {texts[4]}"],
              f"держалось {held_before}, поток жив: {still_running}, файл {saved}")

        late = Line(base + 50.0, me, texts[4], base + 51.0)
        worker._publish(late)
        check("после finish() новая строка идёт мимо фильтра, а не застревает",
              worker.echo.held == 0)
        producer.alive = False
        worker.join(timeout=5)
        check("поток после этого закончился штатно", not worker.is_alive())

    # --- 6. Собеседника оборвало посреди фразы ---------------------------
    # Настоящий сегментатор канала «Собеседник» за наблюдателя захвата.
    # Звонилка зависла: пакетов больше нет. Своя строка («Алло, не слышу»)
    # не должна ждать страховочные 30 секунд, а оборванная фраза
    # собеседника — возвращения звука.
    from callcribe.vad import VadSegmenter

    class _LiveProducer:
        def __init__(self, segmenter) -> None:
            self.segmenter = segmenter

        def is_alive(self) -> bool:
            return self.segmenter.is_alive()

        def settled_until(self, label: str) -> float:
            return self.segmenter.settled_until() if label == them else time.time()

    # Текст один на любую фразу: у настоящего сегментатора в звуке нет
    # метки, по которой _ScriptedModel выбирает строку.
    cut_text = collections.defaultdict(lambda: "So the deploy is blocked because the")
    with tempfile.TemporaryDirectory() as folder:
        cfg = Config()
        sr = cfg.sample_rate_target
        size = int(sr * cfg.read_ms / 1000)
        worker, writer = _echo_worker(folder, cut_text, None)
        capture = _FakeCapture(them)
        seg_stop = threading.Event()
        segmenter = VadSegmenter(capture, cfg, worker.q, seg_stop, threading.Event())
        worker.producer = _LiveProducer(segmenter)
        segmenter.start()
        _quiet(worker.start)
        worker.ready.wait(timeout=3)

        cut_at = time.time()
        speech = chirp(1.5, sr)
        for offset in range(0, len(speech), size):
            block = speech[offset: offset + size]
            capture.out_queue.put((cut_at - 1.5 + (offset + len(block)) / sr, block))
        time.sleep(0.3)
        hello = Line(cut_at + 0.3, me, "Hello? I can't hear you.", cut_at + 1.2)
        worker._publish(hello)
        held_at_first = worker.echo.held
        seen: list[tuple[str, str]] = []

        def mine_shown() -> bool:
            seen.extend(_shown(worker))
            return (me, hello.text) in seen

        shown = _wait_until(mine_shown, timeout=6.0)
        waited = time.time() - cut_at
        check("звонилка зависла посреди фразы — своя строка не ждёт 30 секунд",
              held_at_first == 1 and shown,
              f"вышла через {waited:.1f} с после обрыва" if shown
              else f"не вышла за {waited:.1f} с — ждёт страховочного предела")
        check("оборванная фраза собеседника распознана, не дожидаясь звука",
              (them, cut_text[0]) in seen, f"окно {seen}")

        seg_stop.set()
        segmenter.join(timeout=3)
        worker.stop_event.set()
        worker.join(timeout=5)
        writer.finalize()

    # --- 7. Без фильтра — как раньше --------------------------------------
    with tempfile.TemporaryDirectory() as folder:
        worker, writer = _echo_worker(folder, texts, _FakeProducer(settled=time.time()),
                                      echo_filter=False)
        worker.q.put(_scripted_utt(them, 1, base + 0.21, 2.55))
        worker.q.put(_scripted_utt(me, 2, base + 0.00, 2.85))
        worker.stop_event.set()
        _quiet(worker.run)
        saved = _saved(writer.finalize())
        check("echo_filter=False — обе строки, как до фильтра", len(saved) == 2, f"файл {saved}")


def _feed_live(capture, signal: np.ndarray, cfg: Config, pause_at: float | None = None,
               pause_s: float = 0.0) -> float:
    """Скармливать звук в реальном времени, как поток захвата: блок раз в
    read_ms, метка — момент отдачи. Возвращает время начала звука."""
    sr = cfg.sample_rate_target
    size = int(sr * cfg.read_ms / 1000)
    started = time.time()
    for offset in range(0, len(signal), size):
        block = signal[offset: offset + size]
        if pause_at is not None and offset / sr >= pause_at:
            time.sleep(pause_s)
            pause_at = None
        time.sleep(len(block) / sr)
        capture.out_queue.put((time.time(), block))
    return started


def _check_packet_gap(cfg: Config) -> None:
    """Собеседника оборвало посреди фразы: звонилка зависла, и loopback
    молчащего вывода не отдаёт больше НИ ОДНОГО пакета.

    Тишины, по которой фраза заканчивается, сегментатор в этом случае не
    увидит никогда: фраза осталась бы открытой до возвращения звука — не
    распознана, а «докуда рассчитался собеседник» застрял бы на её начале,
    и фильтр эха держал бы строки «Я» до страховочного предела.
    """
    from callcribe.vad import VadSegmenter

    sr = cfg.sample_rate_target
    size = int(sr * cfg.read_ms / 1000)
    margin = (cfg.preroll_ms + cfg.read_ms + cfg.frame_ms) / 1000 + 0.1
    gap = cfg.packet_gap_end_ms / 1000

    capture = _FakeCapture("them")
    out_q: "queue.Queue[Utterance]" = queue.Queue()
    stop, pause = threading.Event(), threading.Event()
    segmenter = VadSegmenter(capture, cfg, out_q, stop, pause)
    segmenter.start()

    cut_at = time.time()
    speech = chirp(1.5, sr)
    for offset in range(0, len(speech), size):           # речь — и обрыв
        block = speech[offset: offset + size]
        capture.out_queue.put((cut_at - 1.5 + (offset + len(block)) / sr, block))
    closed = _wait_until(lambda: out_q.qsize() == 1, timeout=gap + 2.0)
    waited = time.time() - cut_at
    check("собеседника оборвало, пакетов больше нет — фраза закрыта сама",
          closed and not segmenter.triggered and waited < gap + 1.0,
          f"через {waited:.1f} с после последнего пакета (предел packet_gap_end_ms "
          f"{cfg.packet_gap_end_ms} мс)" if closed else "фраза так и висит открытой")
    cut = out_q.get_nowait() if closed else None
    check("оборванная фраза ушла целиком, с верным началом",
          cut is not None and abs(cut.duration - 1.5) < 0.35 and abs(cut.ts - (cut_at - 1.5)) < 0.35,
          f"{cut.duration:.2f} с с {cut.ts - cut_at:+.2f} с" if cut else "")
    _wait_until(lambda: segmenter._waiting)
    lag = time.time() - segmenter.settled_until()
    check("после обрыва канал снова «сейчас» — строки «Я» не ждут",
          abs(lag - margin) < 0.1, f"минус {lag:.2f} с")

    # Звук вернулся: новая фраза — со своим временем, без хвоста старой.
    resumed = time.time()
    _feed_live(capture, np.concatenate([chirp(1.0, sr, 200.0, 260.0),
                                        np.zeros(int(1.0 * sr), np.float32)]), cfg)
    _wait_until(lambda: out_q.qsize() == 1)
    after = out_q.get_nowait() if not out_q.empty() else None
    check("звук вернулся — новая фраза со своим временем",
          after is not None and abs(after.ts - resumed) < 0.4,
          f"начало {after.ts - resumed:+.2f} с от возврата звука" if after else "фразы нет")

    # Обратная сторона: пакеты идут вживую, с заминкой доставки в 400 мс, —
    # фраза не рвётся. Порог — про пропавший звук, а не про дрожание.
    jitter = chirp(2.5, sr, 110.0, 170.0)
    _feed_live(capture, jitter, cfg, pause_at=1.0, pause_s=0.4)
    time.sleep(0.2)
    check("живой поток с заминкой в 400 мс — фраза не разорвана",
          out_q.empty() and segmenter.triggered,
          f"фраз в очереди: {out_q.qsize()}, фраза идёт: {segmenter.triggered}")
    stop.set()
    segmenter.join(timeout=3)


def test_settled() -> None:
    """Докуда канал «рассчитался»: то, на чём фильтр эха решает, ждать ли."""
    section("Докуда распознан собеседник")
    from callcribe.capture import CaptureSupervisor
    from callcribe.status import Notifier
    from callcribe.vad import VadSegmenter

    cfg = Config(vad_aggressiveness=0)
    sr = cfg.sample_rate_target
    margin = (cfg.preroll_ms + cfg.read_ms + cfg.frame_ms) / 1000 + 0.1

    capture = _FakeCapture("them")
    out_q: "queue.Queue[Utterance]" = queue.Queue()
    stop, pause = threading.Event(), threading.Event()
    segmenter = VadSegmenter(capture, cfg, out_q, stop, pause)
    lag = time.time() - segmenter.settled_until()
    check("сегментатор не запущен — ждать от него нечего",
          abs(lag - margin) < 0.05, f"«сейчас» минус {lag:.2f} с")

    segmenter.start()
    time.sleep(0.1)
    lag = time.time() - segmenter.settled_until()
    check("ждёт звука и ничего не копит — «сейчас» минус запас",
          abs(lag - margin) < 0.05,
          f"минус {lag:.2f} с — так молчащий loopback, не отдающий пакетов, не держит строки")

    t0 = time.time() - 10.0
    speech = np.concatenate([np.zeros(int(0.5 * sr), np.float32), chirp(1.5, sr)])
    size = int(sr * cfg.read_ms / 1000)
    for offset in range(0, len(speech), size):
        block = speech[offset: offset + size]
        capture.out_queue.put((t0 + (offset + len(block)) / sr, block))
    _wait_until(lambda: capture.out_queue.empty() and segmenter._waiting)
    mark = segmenter.settled_until()
    check("фраза идёт — её начало, сколько бы времени ни прошло",
          segmenter.triggered and abs(mark - (t0 + 0.5)) < 0.35 and out_q.empty(),
          f"начало фразы +{mark - t0:.2f} с (речь с +0.50 с), в очереди пусто")

    silence = np.zeros(int(1.0 * sr), np.float32)
    t1 = t0 + len(speech) / sr
    for offset in range(0, len(silence), size):
        block = silence[offset: offset + size]
        capture.out_queue.put((t1 + (offset + len(block)) / sr, block))
    _wait_until(lambda: not out_q.empty() and capture.out_queue.empty() and segmenter._waiting)
    lag = time.time() - segmenter.settled_until()
    check("фраза ушла в очередь — канал снова «сейчас»",
          out_q.qsize() == 1 and abs(lag - margin) < 0.05, f"в очереди {out_q.qsize()}")
    stop.set()
    segmenter.join(timeout=3)
    _check_packet_gap(cfg)
    warned = [w for w in Config(packet_gap_end_ms=150).validate() if "packet_gap_end_ms" in w]
    check("validate() предупреждает о слишком малом packet_gap_end_ms",
          len(warned) == 1 and not [w for w in Config().validate() if "packet_gap" in w],
          warned[0] if warned else "молчит")

    # Наблюдатель захвата: самое раннее по всем устройствам канала.
    class _Marked(_StubSegmenter):
        def settled_until(self) -> float:
            return self.capture.device["mark"]

    def supervisor(make_segmenter):
        return CaptureSupervisor(
            cfg, queue.Queue(), threading.Event(), threading.Event(), Notifier(),
            make_capture=_StubCapture, make_segmenter=make_segmenter,
            enumerate_devices=lambda: (None, []), signature=lambda: None,
        )

    sup = supervisor(_Marked)
    check("нет захвата — ждать от собеседника нечего",
          abs(sup.settled_until("them") - time.time()) < 0.05)
    sup._set_generation(sup._open(
        {"name": "Mic", "index": 1, "mark": 5.0},
        [{"name": "Speakers", "index": 2, "mark": 100.0},
         {"name": "HDMI", "index": 3, "mark": 40.0}],
    ))
    check("несколько выводов — берётся самый отставший", sup.settled_until("them") == 40.0,
          f"{sup.settled_until('them')}")
    check("микрофон в счёт собеседника не идёт", sup.settled_until("me") == 5.0)
    sup._generation.stop.set()
    sup_none = supervisor(_StubSegmenter)
    sup_none._set_generation(sup_none._open(None, [{"name": "Speakers", "index": 2}]))
    check("сегментатор не умеет сказать — None, фильтр обходится пределом",
          sup_none.settled_until("them") is None)
    check("канала нет вовсе (нет микрофона) — ждать нечего",
          abs(sup_none.settled_until("me") - time.time()) < 0.05)
    sup_none._generation.stop.set()


class _FakeOutputs:
    """PyAudio ровно настолько, насколько нужен get_loopback_devices()."""

    def __init__(self, devices: dict, default_index: int, loopbacks: list):
        self._devices = devices
        self._default = default_index
        self._loopbacks = loopbacks

    def get_host_api_info_by_type(self, _type):
        return {"defaultOutputDevice": self._default}

    def get_device_info_by_index(self, index):
        return self._devices[index]

    def get_loopback_device_info_generator(self):
        return iter(self._loopbacks)


def _dev(index: int, name: str, loopback: bool = False) -> dict:
    return {"index": index, "name": name, "isLoopbackDevice": loopback,
            "defaultSampleRate": 48_000.0, "maxInputChannels": 2}


def test_outputs() -> None:
    """Перечисление выводов: все, какие есть, и ни один дважды.

    Проверяется на заглушке, а не на живой машине: набор устройств у
    каждого свой, а отбрасывание дублей — чистая арифметика, и падать она
    не должна нигде. Заглушка стоит и вместо pyaudiowpatch, если колеса
    нет: без неё этот модуль вообще не импортировать, а проверять его
    только на Windows незачем.
    """
    section("Выводы звука")

    installed = False
    # find_spec, а не import в try: спрашиваем «есть ли колесо», а не
    # «дай его сюда», и ни одного неиспользуемого имени не заводим.
    if importlib.util.find_spec("pyaudiowpatch") is None:
        stub = types.ModuleType("pyaudiowpatch")
        stub.paWASAPI = 13
        stub.paInt16, stub.paComplete, stub.paContinue = 8, 1, 0
        stub.PyAudio = object
        sys.modules["pyaudiowpatch"] = stub
        installed = True

    try:
        audio = importlib.import_module("callcribe.audio")

        # Вывод по умолчанию — обычное устройство, его loopback лежит в
        # перечислении рядом с остальными. Самый частый расклад.
        speakers = _dev(0, "Speakers")
        listing = [_dev(10, "Speakers [Loopback]"), _dev(11, "Headset [Loopback]"),
                   _dev(12, "HDMI [Loopback]")]
        found = audio.get_loopback_devices(
            _FakeOutputs({0: speakers}, 0, listing))
        check("слушаются все выводы, а не один",
              [d["index"] for d in found] == [10, 11, 12],
              str([d["index"] for d in found]))
        check("вывод по умолчанию идёт первым — он обязательный",
              found[0]["index"] == 10, str(found[0]["index"]))
        check("дубль вывода по умолчанию отброшен",
              len({d["index"] for d in found}) == len(found),
              f"устройств {len(found)}, уникальных {len({d['index'] for d in found})}")

        # Устройство по умолчанию само себе loopback — приходит и напрямую,
        # и из перечисления. Захватить его дважды значит задвоить каждую
        # строку расшифровки.
        direct = _dev(5, "Speakers [Loopback]", loopback=True)
        found = audio.get_loopback_devices(
            _FakeOutputs({5: direct}, 5, [direct, _dev(6, "Headset [Loopback]")]))
        check("loopback по умолчанию не захвачен дважды",
              [d["index"] for d in found] == [5, 6],
              str([d["index"] for d in found]))

        # Вывода по умолчанию нет вовсе — это больше не отказ старта:
        # слушать то, что нашлось, полезнее, чем не запуститься.
        found = audio.get_loopback_devices(
            _FakeOutputs({}, -1, [_dev(10, "HDMI [Loopback]")]))
        check("без вывода по умолчанию берём то, что нашлось",
              [d["index"] for d in found] == [10],
              str([d["index"] for d in found]))

        # А вот когда нет ничего — слушать действительно нечего.
        try:
            audio.get_loopback_devices(_FakeOutputs({}, -1, []))
            check("пустая система — отказ", False, "исключения не было")
        except RuntimeError as exc:
            check("пустая система — отказ", True, str(exc).splitlines()[0])
    finally:
        if installed:
            sys.modules.pop("pyaudiowpatch", None)
            sys.modules.pop("callcribe.audio", None)


def test_devices() -> None:
    section("Аудиоустройства")
    try:
        import pyaudiowpatch as pyaudio

        from callcribe.audio import describe, get_loopback_device, get_mic_device
    except ImportError as exc:
        # Колеса нет и быть не может нигде, кроме Windows: это не отказ
        # кода, а площадка, на которой эту часть не проверить. А вот на
        # Windows его отсутствие — настоящая недостача, там приложение без
        # него попросту не запустится, и молчать об этом нельзя.
        if sys.platform == "win32":
            check("pyaudiowpatch установлен", False, str(exc))
        else:
            warn("захват звука не проверить — нужна Windows", str(exc))
        return

    pa = pyaudio.PyAudio()
    try:
        # Loopback обязателен, микрофон — нет: без него приложение
        # запустится и запишет только собеседника.
        try:
            loop = get_loopback_device(pa)
            check("loopback найден", True, describe(loop))
        except Exception as exc:
            check("loopback найден", False, str(exc))

        try:
            mic = get_mic_device(pa)
            check("микрофон найден", True, describe(mic))
        except Exception as exc:
            warn("микрофона нет", str(exc).splitlines()[0])
            print("     -> ваша реплика в расшифровку не попадёт, звонок пишется в одну сторону")
    finally:
        pa.terminate()


def test_dual_capture() -> None:
    """Оба источника одновременно — путь, который дольше всего был не проверен.

    Ровно здесь приложение и падало, когда к машине появился микрофон:
    два потока входили в Pa_Initialize() разом (access violation), а после
    замка второй оставался без COM-апартамента и получал -9999. С одним
    источником оба отказа невидимы, так что тест обязан быть именно на двух.
    """
    section("Два источника одновременно")
    # Импорт под защитой, ровно как в test_devices: без колеса (или не на
    # Windows) проверка обязана дать честный FAIL и отдать управление
    # дальше. Незащищённый импорт здесь уносил с собой и проверку CUDA, и
    # итоговый счёт — то есть ломал отчёт целиком там, где не хватало
    # одной зависимости.
    try:
        import pyaudiowpatch as pyaudio

        from callcribe.audio import AudioCapture, get_loopback_device, get_mic_device
        from callcribe.status import INFO, Notifier
    except ImportError as exc:
        # Колеса нет и быть не может нигде, кроме Windows: это не отказ
        # кода, а площадка, на которой эту часть не проверить. А вот на
        # Windows его отсутствие — настоящая недостача, там приложение без
        # него попросту не запустится, и молчать об этом нельзя.
        if sys.platform == "win32":
            check("pyaudiowpatch установлен", False, str(exc))
        else:
            warn("захват звука не проверить — нужна Windows", str(exc))
        return

    cfg = Config()
    pa = pyaudio.PyAudio()
    try:
        try:
            devices = [(get_mic_device(pa), "Я"), (get_loopback_device(pa), "Собеседник")]
        except Exception as exc:
            warn("нужны оба устройства", str(exc).splitlines()[0])
            return
    finally:
        pa.terminate()

    notifier = Notifier()
    stop, pause = threading.Event(), threading.Event()
    captures = [AudioCapture(dev, label, cfg, stop, pause, notifier) for dev, label in devices]

    try:
        for capture in captures:
            capture.start()
        for capture in captures:
            capture.started.wait(timeout=15)

        problems = []
        while True:
            try:
                notice = notifier.queue.get_nowait()
            except queue.Empty:
                break
            if notice.level != INFO:
                problems.append(notice.text)
        check("оба потока захвата открылись", not problems, "; ".join(problems) or "без жалоб")

        # Идут ли блоки — проверка не строгая, а справочная. На loopback
        # молчащей системы их не будет вовсе, а Bluetooth-микрофон поднимает
        # линию не мгновенно: те же наушники за 1.5 с то отдают 14 блоков,
        # то ни одного. Отказ здесь означал бы «тест мигает», а не «сломано»;
        # регрессию ловит проверка выше, на открытие потоков.
        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline:
            if all(c.out_queue.qsize() for c in captures):
                break
            time.sleep(0.2)
        for capture in captures:
            got = capture.out_queue.qsize()
            if got:
                print(f"  [ИНФО] [{capture.label}] звук идёт — блоков: {got}")
            elif capture.label == "Я":
                warn(f"[{capture.label}] блоков нет за 6 с",
                     "микрофон спит или занят — ваша реплика может не попасть в расшифровку")
            else:
                print(f"  [ИНФО] [{capture.label}] блоков нет — в системе тишина, это нормально")
    finally:
        stop.set()
        for capture in captures:
            capture.join(timeout=10)
        alive = [c.name for c in captures if c.is_alive()]
        check("потоки захвата завершились", not alive, ", ".join(alive) or "оба остановлены")


def test_cuda() -> None:
    section("CUDA")
    from callcribe.cuda import (
        cuda_device_count,
        missing_cuda_libraries,
        prepare_cuda_dll_path,
    )

    dirs = prepare_cuda_dll_path()
    print(f"  каталогов с CUDA-DLL в пути: {len(dirs)}")
    for directory in dirs:
        print(f"    {directory}")

    count = cuda_device_count()
    if count == 0:
        # Не провал: CPU — поддерживаемая конфигурация, приложение само
        # возьмёт модель полегче. Провалом это было бы только для того,
        # кто GPU ожидал, а таким и адресовано напоминание про колёса.
        warn("CUDA-устройства нет — whisper пойдёт на CPU",
             "рабочая конфигурация; для GPU: pip install -r requirements-gpu.txt")
        return

    check("CUDA-устройство доступно для CTranslate2", True, f"устройств: {count}")

    # Самая коварная поломка из всех: nvcuda.dll идёт с драйвером, поэтому
    # устройство видно всегда, а cuBLAS и cuDNN приезжают отдельными
    # колёсами. Без них модель загружается на cuda молча и падает КАЖДАЯ
    # фраза. Приложение это переживёт (уйдёт на CPU), но видеокарта будет
    # простаивать зря, и человек об этом знать не будет.
    missing = missing_cuda_libraries()
    if missing:
        warn("библиотек счёта CUDA нет — видеокарта простаивает",
             "не хватает: " + ", ".join(missing))
        print("     -> pip install -r requirements-gpu.txt")
        print("     -> без них распознавание уйдёт на CPU, хотя карта видна")
    else:
        check("библиотеки счёта CUDA загружаются", True, "cuBLAS и cuDNN на месте")


def test_model_load() -> None:
    section("Загрузка whisper и распознавание")
    from callcribe.asr import TranscriberWorker
    from callcribe.models import Line
    from callcribe.status import INFO, Notifier
    from callcribe.transcript import TranscriptWriter

    cfg = Config()
    sr = cfg.sample_rate_target
    in_q: "queue.Queue[Utterance]" = queue.Queue()
    out_q: "queue.Queue[Line]" = queue.Queue()
    stop = threading.Event()
    notifier = Notifier()
    writer = TranscriptWriter(cfg)

    worker = TranscriberWorker(cfg, in_q, out_q, stop, notifier, writer)
    worker.start()
    started = time.monotonic()
    worker.ready.wait(timeout=900)
    loaded = worker.ready.is_set() and not worker.failed.is_set()
    check(
        "модель загрузилась",
        loaded,
        f"{worker.device_label} за {time.monotonic() - started:.1f} с",
    )

    def drain_problems() -> list[str]:
        problems = []
        while True:
            try:
                notice = notifier.queue.get_nowait()
            except queue.Empty:
                return problems
            if notice.level != INFO:
                problems.append(notice.text)

    if loaded:
        # Модель трогаем ТОЛЬКО через очередь. Обратиться к worker.model из
        # главного потока нельзя: модель CTranslate2 привязана к потоку,
        # который её создал, и параллельное обращение роняет процесс на
        # выходе (0xC0000409) уже после того, как всё отработало.
        drain_problems()
        began = time.monotonic()
        in_q.put(Utterance("Тест", time.time(), voiced_signal(5.0, sr)))
        deadline = time.monotonic() + 180
        while not in_q.empty() and time.monotonic() < deadline:
            time.sleep(0.2)
        time.sleep(1.5)
        elapsed = time.monotonic() - began

        # Главная проверка: загрузка на cuda проходит и без cuBLAS — он
        # подтягивается лениво, и падает только первое реальное
        # распознавание. Отсутствие жалоб = вычисление реально прошло.
        problems = drain_problems()
        check(
            "вычисление прошло без ошибок (CUDA-ядра доступны)",
            not problems,
            "; ".join(problems) or f"5 с звука за {elapsed:.2f} с",
        )
        # Гармонический сигнал — не речь; правильный результат ПУСТО,
        # а не выдуманная фраза.
        check("на не-речи ничего не выдумано", out_q.empty(), f"строк: {out_q.qsize()}")

        # «Авто» — отдельный путь до модели: язык определяется по фразе,
        # и промах детектора правится подстановкой ближайшего из списка.
        # Гоняем тоже через очередь: модель принадлежит своему потоку.
        worker.language.set(None)
        in_q.put(Utterance("Тест", time.time(), voiced_signal(5.0, sr)))
        deadline = time.monotonic() + 180
        while not in_q.empty() and time.monotonic() < deadline:
            time.sleep(0.2)
        time.sleep(1.5)
        # Жалоба про «Авто» — это и есть штатная правка промаха, а не отказ.
        # Язык интерфейса тут любой, поэтому смотрим оба написания.
        auto_problems = [
            p for p in drain_problems() if "Авто" not in p and "Auto" not in p
        ]
        check(
            "режим «Авто» проходит фразу целиком",
            not auto_problems,
            "; ".join(auto_problems) or "определение языка отработало",
        )

    stop.set()
    worker.join(timeout=30)


def test_device_setting() -> None:
    """Устройство — выбор из окна: переживает перезапуск и меняется на ходу."""
    section("Выбор устройства")
    import tempfile
    from pathlib import Path

    from callcribe.config import DeviceSetting, ModelSetting
    from callcribe.settings import SettingsStore

    device = DeviceSetting("cuda")
    check("выбранное устройство хранится", device.get() == "cuda")
    device.set("tpu")
    check("неизвестное устройство — это «авто», а не сбой", device.get() == "auto")

    model = ModelSetting("large-v3")
    model.request_reload()
    check("перезагрузка той же модели — это заявка", model.pending() == "large-v3",
          "request() на то же имя заявки не заводит — нужен отдельный вызов")
    model.take()
    model.request("small")
    model.request_reload()
    check("перезагрузка не отменяет заявку на другую модель", model.pending() == "small")

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "settings.json"
        store = SettingsStore(path)
        store.load()
        store.update(whisper_device="cpu")
        again = SettingsStore(path)
        problems = again.load()
        check("устройство переживает перезапуск",
              again.data.whisper_device == "cpu" and not problems,
              f"{again.data.whisper_device} {problems}")
        path.write_text('{"whisper_device": "tpu"}', encoding="utf-8")
        bad = SettingsStore(path)
        problems = bad.load()
        check("чужое значение устройства — предупреждение и умолчание",
              bad.data.whisper_device == Config().whisper_device and bool(problems),
              str(problems))

    # --- смена устройства на ходу -----------------------------------------
    worker, model, _notifier = _switch_worker("large-v3")
    device = DeviceSetting("cuda")
    worker.device_setting = device
    worker._loaded_device = "cuda"
    seen: list[str] = []

    def build(name, fallback, phase="model_load"):
        seen.append(f"{device.get()}:{phase}")
        return _FakeModel(), name, f"{name} · {device.get()}/int8"

    worker._build_model = build
    device.set("cpu")
    model.request_reload()
    with contextlib.redirect_stderr(io.StringIO()):
        worker._apply_pending_model()
    check("смена устройства перезагружает модель уже на новом",
          seen == ["cpu:model_switch"], str(seen))
    check("модель при этом та же", model.get() == "large-v3", model.get())
    check("новое устройство запомнено как рабочее", worker._loaded_device == "cpu")
    check("и видно в подписи", "cpu" in worker.device_label, worker.device_label)

    # Смена на видеокарту, где модель не поднялась. Возвращаться надо и к
    # модели, и к устройству: прежняя модель на той же видеокарте тоже бы
    # не поднялась, и звонок остался бы без расшифровки вовсе.
    worker, model, notifier = _switch_worker("large-v3")
    device = DeviceSetting("cpu")
    worker.device_setting = device
    worker._loaded_device = "cpu"
    attempts: list[str] = []

    def flaky(name, fallback, phase="model_load"):
        attempts.append(device.get())
        if device.get() == "cuda":
            raise RuntimeError("CUDA failed with error out of memory")
        return _FakeModel(), name, f"{name} · cpu/int8"

    worker._build_model = flaky
    device.set("cuda")
    model.request_reload()
    with contextlib.redirect_stderr(io.StringIO()):
        worker._apply_pending_model()
    check("не поднялось на видеокарте — назад на прежнее устройство",
          attempts == ["cuda", "cpu"] and device.get() == "cpu",
          f"попытки {attempts}, стоит {device.get()}")
    check("и распознавание продолжается", worker.model is not None and not worker.failed.is_set())
    check("о неудаче сказано", any(level == "warn" for level, _ in _drain(notifier)))

    # _resolve_device слушает выбор из окна, а не конфигурацию.
    worker, _model, _notifier = _switch_worker("large-v3")
    worker.device_setting = DeviceSetting("cpu")
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        resolved, _compute = worker._resolve_device()
    check("устройство берётся из выбора в окне", resolved == "cpu", resolved)


def test_copy_message() -> None:
    """Кнопка «копировать» у фразы под курсором.

    Настоящее окно Tk, только за краем экрана: подсветка и место кнопки
    считаются по геометрии строк, а у неотрисованного окна её нет.
    """
    section("Копирование одной фразы")
    try:
        import tkinter as tk
    except ImportError:
        warn("проверка окна пропущена", "нет tkinter")
        return

    from callcribe.config import DeviceSetting, LanguageSetting, ModelSetting
    from callcribe.i18n import get_language, set_language
    from callcribe.models import Line
    from callcribe.status import Notifier
    from callcribe.ui import _HOVER_TAG, _SELECTED_TAG, TranscriptWindow

    class _Worker:
        ready, failed, loading = threading.Event(), threading.Event(), threading.Event()
        loading_name, device_label = "", "large-v3 · cpu/int8"
        device_setting = None

    saved_language = get_language()
    set_language("en")
    try:
        cfg = Config(window_geometry="760x520+-3000+0")
        gui_q: queue.Queue = queue.Queue()
        window = TranscriptWindow(
            cfg=cfg, gui_queue=gui_q, transcribe_queue=queue.Queue(),
            notifier=Notifier(), stop_event=threading.Event(),
            pause_event=threading.Event(), worker=_Worker(), sources=[],
            language=LanguageSetting("ru"), model=ModelSetting("large-v3"),
            device=DeviceSetting("cpu"),
        )
    except tk.TclError as exc:
        set_language(saved_language)
        warn("проверка окна пропущена", f"нет дисплея: {exc}")
        return

    root = window.root
    # Настоящий буфер обмена не трогаем: selftest запускают на рабочей
    # машине, и затёртая им картинка из буфера — не та цена за проверку.
    clipboard: list[str] = []
    root.clipboard_clear = clipboard.clear
    root.clipboard_append = clipboard.append
    root.clipboard_get = lambda: "".join(clipboard)

    try:
        spoken = [
            "Первая фраза.",
            # Нарочно длинная: переносится, и первая строка упирается в
            # правый край — туда, где встаёт кнопка.
            "Вторая фраза, её и копируем, и она нарочно длинная, чтобы перенестись "
            "на следующую строку и упереться в правый край окна.",
            "Третья.",
        ]
        for offset, text in enumerate(spoken):
            gui_q.put(Line(1_700_000_000.0 + offset, "them", text))
        root.update()
        window._drain_lines()
        root.update()
        check("у каждой фразы свой тег", len(window._messages) == 3, str(len(window._messages)))

        second = f"msg-{window._message_seq - 1}"
        x, y, _w, h = window.text.bbox(f"{second}.first")
        window._hover(window._message_at(f"@{x + 2},{y + h // 2}"))
        root.update()
        check("курсор над фразой — она и выбрана", window._hovered == second, str(window._hovered))
        highlighted = window.text.tag_ranges(_HOVER_TAG)
        own = window.text.tag_ranges(second)
        check("подсвечена ровно эта фраза",
              [str(i) for i in highlighted] == [str(i) for i in own], str(highlighted))
        button = window.copy_message_button
        check("кнопка появилась", bool(button.winfo_ismapped()))
        line_x, _ly, line_width, _lh, _base = window.text.dlineinfo(f"{second}.first")
        check("текст переносится до кнопки, а не уходит под неё",
              line_x + line_width <= button.winfo_x(),
              f"строка до x={line_x + line_width}, кнопка с x={button.winfo_x()}")
        check("на уровне этой фразы, у правого края",
              abs(button.winfo_y() + button.winfo_height() / 2 - (y + h / 2)) <= h
              and button.winfo_x() + button.winfo_width() >= window.text.winfo_width() - 10,
              f"кнопка y={button.winfo_y()}, строка y={y}")

        # Промежуток между фразами — ни одной. Пустая строка — сразу за
        # последним символом фразы и её переводом строки.
        gap = window.text.bbox(f"{second}.last +1c")
        check("пустая строка между фразами — не фраза",
              gap is not None
              and window._message_at(f"@{gap[0] + 2},{gap[1] + gap[3] // 2}") is None,
              str(gap))

        button.invoke()
        root.update()
        check("копируется сказанное, без метки времени",
              root.clipboard_get() == spoken[1], repr(root.clipboard_get()))
        check("кнопка подтверждает", button.cget("text") == "✓ Copied", button.cget("text"))

        window._hover(None)
        root.update()
        check("курсор ушёл — кнопки и подсветки нет",
              not button.winfo_ismapped() and not window.text.tag_ranges(_HOVER_TAG))

        # Короткая фраза кончается далеко от кнопки: путь к ней идёт по пустому
        # месту той же строки, и фраза не должна при этом теряться.
        first = f"msg-{window._message_seq - 2}"
        _fx, fy, _fw, fh = window.text.bbox(f"{first}.first")
        far_right = window.text.winfo_width() - 20
        found = window._message_at(f"@{far_right},{fy + fh // 2}")
        check("правее короткой фразы — всё ещё она", found == first, str(found))

        third = f"msg-{window._message_seq}"
        key = types.SimpleNamespace(widget=window.text, keysym="c", keycode=67)
        clipboard.clear()
        check("Ctrl+C без выбранной фразы остаётся за Tk",
              window._on_ctrl_key(key) is None and not clipboard)
        window._select_previous()
        check("стрелка без выбора берёт последнюю фразу", window._selected == third,
              str(window._selected))
        window._select_previous()
        marked = [str(i) for i in window.text.tag_ranges(_SELECTED_TAG)]
        check("стрелка вверх — на фразу раньше, и подсвечена она",
              window._selected == second
              and marked == [str(i) for i in window.text.tag_ranges(second)], str(marked))
        window._on_ctrl_key(key)
        check("Ctrl+C копирует выбранную без метки времени",
              root.clipboard_get() == spoken[1], repr(root.clipboard_get()))
        window._select_previous()
        window._select_previous()
        check("выше первой выбор не уходит", window._selected == first, str(window._selected))
        window._select_next()
        check("стрелка вниз — на фразу позже", window._selected == second, str(window._selected))
        if window._windows:
            clipboard.clear()
            window._on_ctrl_key(types.SimpleNamespace(
                widget=window.text, keysym="Cyrillic_es", keycode=67))
            check("Ctrl+C работает и в русской раскладке",
                  root.clipboard_get() == spoken[1], repr(root.clipboard_get()))

            window._drop_selected()
            asked: list[str] = []
            window._on_ctrl_key(types.SimpleNamespace(
                widget=types.SimpleNamespace(event_generate=asked.append),
                keysym="Cyrillic_es", keycode=67))
            check("в русской раскладке выделенное мышью тоже копируется",
                  asked == ["<<Copy>>"], str(asked))
            window._on_ctrl_key(types.SimpleNamespace(
                widget=window.text, keysym="Cyrillic_ef", keycode=65))
            check("Ctrl+A работает и в русской раскладке",
                  bool(window.text.tag_ranges("sel")))
            window.text.tag_remove("sel", "1.0", "end")
        window._drop_selected()
        check("Esc или щелчок снимают выбор",
              window._selected is None and not window.text.tag_ranges(_SELECTED_TAG))
        window._select_previous()

        set_language("ru")
        window._apply_texts()
        window._hover(second)
        check("подпись кнопки следует за языком интерфейса",
              button.cget("text") == "Копировать", button.cget("text"))

        window.clear_text()
        root.update()
        check("«Очистить» забывает фразы и прячет кнопку",
              not window._messages and window._selected is None
              and not button.winfo_ismapped())
    finally:
        window._closing = True
        root.destroy()
        set_language(saved_language)


class _StubCapture(threading.Thread):
    """Захват без звуковой карты: открывается (или нет) и живёт, пока не
    остановят — или пока тест не «выдернет устройство»."""

    def __init__(self, device, label, cfg, stop, pause, notifier, required):
        super().__init__(daemon=True, name=f"fake-capture-{device['name']}")
        self.device, self.label, self.required = device, label, required
        self.stop_event = stop
        self.started = threading.Event()
        self.opened = False
        self.pulled = threading.Event()
        self.out_queue: queue.Queue = queue.Queue()

    def run(self) -> None:
        if self.device.get("fail_open"):
            self.started.set()
            return
        self.opened = True
        self.started.set()
        if self.device.get("dies"):
            return
        while not self.stop_event.wait(0.02):
            if self.pulled.is_set():
                return


class _StubSegmenter(threading.Thread):
    """На остановке дописывает «недосказанное» — как настоящий."""

    def __init__(self, capture, cfg, transcribe_queue, stop, pause, notifier):
        super().__init__(daemon=True, name=f"fake-vad-{capture.device['name']}")
        self.capture, self.stop_event, self.transcribe_queue = capture, stop, transcribe_queue

    def run(self) -> None:
        self.stop_event.wait()
        self.transcribe_queue.put(("flushed", self.capture.device["name"]))


def _wait_until(condition, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return condition()


def test_capture_supervisor() -> None:
    """Захват переживает смену устройств посреди звонка.

    Раньше устройства открывались один раз. Переподключилась гарнитура,
    звонилка перевела звук на другой выход — и один из собеседников
    исчезал из расшифровки до перезапуска. Перезапуск «чинил», потому что
    заново открывал звук; теперь это делает наблюдатель.
    """
    section("Смена аудиоустройств на ходу")
    import callcribe.capture as capture_module
    from callcribe.capture import CaptureSupervisor
    from callcribe.status import Notifier

    saved = (capture_module.POLL_SECONDS, capture_module.SETTLE_SECONDS,
             capture_module.RETRY_SECONDS, capture_module.JOIN_SECONDS)
    capture_module.POLL_SECONDS = 0.03
    capture_module.SETTLE_SECONDS = 0.2
    capture_module.RETRY_SECONDS = (0.4, 0.4, 0.4, 0.4)
    capture_module.JOIN_SECONDS = 1.0

    mic = {"name": "Headset mic", "index": 1}
    speakers = {"name": "Speakers", "index": 2}
    headset = {"name": "Headset", "index": 3}
    state = {"mic": mic, "loops": [speakers], "fail": False, "sig": "A"}

    def enumerate_devices():
        if state["fail"]:
            raise RuntimeError("no WASAPI loopback device found")
        return state["mic"], list(state["loops"])

    def build(stop):
        notifier = Notifier()
        tq: queue.Queue = queue.Queue()
        supervisor = CaptureSupervisor(
            Config(), tq, stop, threading.Event(), notifier,
            enumerate_devices=enumerate_devices,
            make_capture=_StubCapture, make_segmenter=_StubSegmenter,
            signature=lambda: state["sig"], apartment=contextlib.nullcontext,
        )
        return supervisor, notifier, tq

    def captures(supervisor):
        generation = supervisor._generation
        return [] if generation is None else [c for c, _s, _r in generation.channels]

    stop = threading.Event()
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            supervisor, notifier, tq = build(stop)
            supervisor.begin(mic, [speakers])
            check("первое поколение открыто",
                  supervisor.sources() == [("me", "Headset mic"), ("them", "Speakers")],
                  str(supervisor.sources()))

            # --- поток устройства остановился (гарнитуру выдернули) ------
            version = supervisor.version
            captures(supervisor)[1].pulled.set()
            rebuilt = _wait_until(lambda: supervisor.rebuilds == 1)
            check("остановившийся поток — повод переподключиться", rebuilt,
                  f"пересозданий: {supervisor.rebuilds}")
            check("новые потоки живы",
                  _wait_until(lambda: all(c.is_alive() for c in captures(supervisor))))
            check("окно узнает об этом по версии", supervisor.version > version)
            flushed = []
            while not tq.empty():
                flushed.append(tq.get())
            check("старый сегментатор дописал недосказанное",
                  ("flushed", "Speakers") in flushed, str(flushed))

            # --- список устройств поменялся ------------------------------
            state["loops"] = [headset]
            state["sig"] = "B"
            time.sleep(0.08)
            check("на первом же изменении не дёргаемся — ждём, пока устоится",
                  supervisor.rebuilds == 1, f"пересозданий: {supervisor.rebuilds}")
            check("устоялось — слушаем новые устройства",
                  _wait_until(lambda: ("them", "Headset") in supervisor.sources()),
                  str(supervisor.sources()))
            said = [text for _level, text in _drain(notifier)]
            check("человеку сказано, что слушается теперь",
                  any("Headset" in text for text in said), said[-1] if said else "ни слова")

            # Bluetooth при смене профиля роняет и поднимает устройства
            # несколькими шагами. Пересоздавать захват на каждом — открыть
            # то, что через полсекунды снова исчезнет.
            before = supervisor.rebuilds
            for step in range(8):
                state["sig"] = "C" if step % 2 else "D"
                time.sleep(0.06)
            check("пока список мигает, захват не трогаем",
                  supervisor.rebuilds == before, f"+{supervisor.rebuilds - before}")
            check("устоялся — ровно одно пересоздание",
                  _wait_until(lambda: supervisor.rebuilds == before + 1)
                  and (time.sleep(0.4) or supervisor.rebuilds == before + 1),
                  f"+{supervisor.rebuilds - before}")

            # --- открыть не удалось ничего ------------------------------
            _drain(notifier)
            state["fail"] = True
            state["sig"] = "E"
            check("отказ — поколения нет, а не старое мёртвое",
                  _wait_until(lambda: supervisor._generation is None),
                  str(supervisor.sources()))
            time.sleep(1.0)                 # несколько повторов по расписанию
            failures = [t for _l, t in _drain(notifier) if "Retrying" in t or "Повторяю" in t]
            check("об отказе сказано один раз на серию, а не каждый повтор",
                  len(failures) == 1, f"сообщений: {len(failures)}")
            state["fail"] = False
            check("устройство вернулось — захват сам поднимается",
                  _wait_until(lambda: ("them", "Headset") in supervisor.sources()),
                  str(supervisor.sources()))

            # --- необязательный вывод не открылся — это не поломка -------
            state["loops"] = [headset, {"name": "HDMI", "index": 9, "fail_open": True}]
            state["sig"] = "F"
            _wait_until(lambda: len(supervisor.sources()) == 3)
            settled = supervisor.rebuilds
            time.sleep(0.5)
            check("мёртвый HDMI-выход не вызывает пересоздания по кругу",
                  supervisor.rebuilds == settled, f"+{supervisor.rebuilds - settled}")

            # --- канал умирает сразу после каждого пересоздания ----------
            state["loops"] = [{"name": "Broken", "index": 7, "dies": True}]
            state["sig"] = "G"
            _wait_until(lambda: ("them", "Broken") in supervisor.sources())
            started = supervisor.rebuilds
            time.sleep(1.5)
            storm = supervisor.rebuilds - started
            check("воспроизводимый сбой не превращается в пересоздание раз в тик",
                  storm <= 8, f"пересозданий за 1.5 с: {storm} (без паузы было бы ~50)")

            # --- остановка -------------------------------------------------
            state["loops"] = [headset]
            state["sig"] = "H"
            _wait_until(lambda: ("them", "Headset") in supervisor.sources())
            last = captures(supervisor)
            stop.set()
            supervisor.join(timeout=5)
            check("наблюдатель остановился вместе с приложением", not supervisor.is_alive())
            check("и закрыл все потоки захвата", not any(c.is_alive() for c in last))
    finally:
        stop.set()
        (capture_module.POLL_SECONDS, capture_module.SETTLE_SECONDS,
         capture_module.RETRY_SECONDS, capture_module.JOIN_SECONDS) = saved

    if sys.platform == "win32":
        from callcribe.endpoints import endpoint_signature

        # Настоящий список устройств Windows — из потока с COM, как в деле.
        result: dict = {}

        def probe() -> None:
            import ctypes

            ctypes.windll.ole32.CoInitializeEx(None, 0x2)
            try:
                result["first"] = endpoint_signature()
                result["second"] = endpoint_signature()
            finally:
                ctypes.windll.ole32.CoUninitialize()

        thread = threading.Thread(target=probe)
        thread.start()
        thread.join(10)
        first = result.get("first")
        check("Windows отвечает списком устройств", first is not None,
              f"{len(first)} записей" if first else "MMDevice API недоступен")
        check("и без изменений отвечает одинаково", first == result.get("second"))


_CRASH_CHILD = r"""
import sys
from callcribe import diagnostics
diagnostics.install(console=False)
mode = sys.argv[1]
print("printed under pythonw")
if mode == "native":
    diagnostics.set_phase("model_load", model="large-v3", device="cuda", compute="float16")
    import ctypes
    ctypes.c_int.from_address(0).value = 1   # настоящий access violation
elif mode == "python":
    raise ValueError("boom at startup")
elif mode == "thread":
    import threading
    worker = threading.Thread(target=lambda: 1 / 0, name="worker-x")
    worker.start()
    worker.join()
    diagnostics.shutdown_clean()
elif mode == "exited":
    diagnostics.shutdown_clean()
    import ctypes
    ctypes.c_int.from_address(0).value = 1   # настоящий access violation
elif mode == "twice":
    from pathlib import Path
    import json, os
    marker = Path(os.environ["LOCALAPPDATA"]) / "runs.txt"
    runs = int(marker.read_text()) + 1 if marker.exists() else 1
    marker.write_text(str(runs))
    if runs == 1:
        diagnostics.set_phase("model_load", model="large-v3", device="cuda", compute="float16")
        import ctypes
        ctypes.c_int.from_address(0).value = 1
    settings = json.loads((Path(os.environ["APPDATA"]) / "CallCribe" / "settings.json").read_text())
    (Path(os.environ["LOCALAPPDATA"]) / "second.txt").write_text(settings["whisper_device"])
    diagnostics.shutdown_clean()
"""


def test_crash_handling() -> None:
    """Падение не бывает молчаливым.

    Приложение запускают ярлыком через pythonw — без консоли и без stderr.
    Сбой внутри CTranslate2 (как float16 на GTX 1050 Ti) проходит мимо
    любого except, и раньше от него не оставалось ничего: окно просто
    закрывалось. Здесь процессы роняются по-настоящему — access violation,
    а не заглушка, — и проверяется то, что останется после.
    """
    section("Падения: журнал, отчёт, окно")
    import json
    import subprocess
    import tempfile
    from pathlib import Path

    from callcribe import diagnostics, supervisor
    from callcribe.i18n import get_language, set_language

    # --- что показать человеку ---------------------------------------------
    check("штатный выход — не падение", not supervisor.is_crash(0))
    check("уже показанная ошибка — не падение",
          not supervisor.is_crash(diagnostics.EXIT_HANDLED))
    check("Ctrl+C — не падение", not supervisor.is_crash(0xC000013A))
    check("access violation — падение", supervisor.is_crash(0xC0000005))
    check("отрицательный код Windows читается так же",
          supervisor.is_crash(-1073741819) and "access violation" in
          diagnostics.describe_exit(-1073741819), diagnostics.describe_exit(-1073741819))

    gpu = {"phase": "model_load", "details": {"device": "cuda"}}
    key, offer = supervisor.crash_kind(gpu)
    check("упал на видеокарте при загрузке — предлагаем процессор",
          key == "crash.gpu_load" and offer, f"{key} {offer}")
    key, offer = supervisor.crash_kind({"phase": "model_load", "details": {"device": "cpu"}})
    check("упал на процессоре — процессор не предлагаем", key == "crash.cpu_load" and not offer)
    key, offer = supervisor.crash_kind({"phase": "listening", "details": {"device": "cuda"}})
    check("упал посреди звонка на видеокарте — тоже процессор", offer, key)
    check("нет записи о фазе — это старт", supervisor.crash_kind(None)[0] == "crash.startup")

    saved_language = get_language()
    set_language("en")
    text, _offer = supervisor.crash_message(
        0xC0000005, {**gpu, "transcript": r"C:\calls\call_1.md"}, Path(r"C:\logs\crash-1.txt"),
    )
    set_language(saved_language)
    check("в окне — где расшифровка", r"C:\calls\call_1.md" in text)
    check("в окне — где отчёт", r"C:\logs\crash-1.txt" in text)
    check("код выхода — последним, а не первым",
          text.rstrip().endswith("access violation)"), text.splitlines()[-1])

    if sys.platform != "win32":
        warn("настоящие падения процессов не проверены", "только на Windows")
        return

    root = str(Path(__file__).resolve().parent)

    def run_child(mode: str, env: dict) -> int:
        return subprocess.run(
            [sys.executable, "-c", _CRASH_CHILD, mode], env=env, timeout=60,
            capture_output=True,
        ).returncode

    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, LOCALAPPDATA=tmp, APPDATA=tmp, PYTHONPATH=root)
        env.pop(diagnostics.NO_SUPERVISOR_ENV, None)
        logs = Path(tmp) / "CallCribe" / "logs"

        # --- access violation --------------------------------------------
        code = run_child("native", env)
        check("access violation доходит до кода выхода",
              code & 0xFFFFFFFF == 0xC0000005, diagnostics.describe_exit(code))
        session = json.loads((Path(tmp) / "CallCribe" / "session.json").read_text("utf-8"))
        check("фаза пережила падение",
              session.get("phase") == "model_load"
              and session["details"].get("device") == "cuda", str(session.get("details")))
        fault = Path(session["fault"]).read_text("utf-8")
        check("faulthandler записал, где упало",
              "access violation" in fault and "<string>" in fault,
              fault.splitlines()[0] if fault else "пусто")
        log = (logs / "callcribe.log").read_text("utf-8")
        check("print под pythonw попадает в журнал", "printed under pythonw" in log)

        os.environ["LOCALAPPDATA"], os.environ["APPDATA"] = tmp, tmp
        try:
            report = diagnostics.write_crash_report(code, session)
        finally:
            os.environ["LOCALAPPDATA"] = _ORIGINAL_ENV["LOCALAPPDATA"]
            os.environ["APPDATA"] = _ORIGINAL_ENV["APPDATA"]
        body = report.read_text("utf-8")
        check("отчёт собран в один файл", all(
            part in body for part in ("access violation", "<string>", "model_load",
                                      "printed under pythonw")
        ), report.name)
        check("файл faulthandler после сборки убран", not Path(session["fault"]).exists())

        # --- необработанное исключение Python ------------------------------
        code = run_child("python", env)
        log = (logs / "callcribe.log").read_text("utf-8")
        check("необработанное исключение — свой код выхода",
              code == diagnostics.EXIT_UNHANDLED, str(code))
        check("и трассировка в журнале",
              "ValueError: boom at startup" in log and "Traceback" in log)

        # --- исключение в потоке -------------------------------------------
        code = run_child("thread", env)
        log = (logs / "callcribe.log").read_text("utf-8")
        check("поток умер — процесс жив и выходит штатно", code == 0, str(code))
        check("а сбой потока записан", "worker-x crashed" in log and "ZeroDivisionError" in log)

        # --- весь цикл наблюдателя ------------------------------------------
        # Первый запуск падает на видеокарте, человек жмёт «на процессоре»,
        # второй запуск обязан стартовать уже с ним.
        shown: list = []

        def fake_dialog(code, session, report):
            shown.append((code, session, report))
            return "cpu"

        saved_dialog, saved_command = supervisor.show_crash_dialog, supervisor._child_command
        supervisor.show_crash_dialog = fake_dialog
        supervisor._child_command = lambda argv: [sys.executable, "-c", _CRASH_CHILD, *argv]
        os.environ["LOCALAPPDATA"], os.environ["APPDATA"] = tmp, tmp
        try:
            code = supervisor.supervise(["twice"])
            exited_shown = len(shown)
            exited_code = supervisor.supervise(["exited"])
        finally:
            supervisor.show_crash_dialog, supervisor._child_command = saved_dialog, saved_command
            os.environ["LOCALAPPDATA"] = _ORIGINAL_ENV["LOCALAPPDATA"]
            os.environ["APPDATA"] = _ORIGINAL_ENV["APPDATA"]
            set_language(saved_language)

        check("падение показано окном ровно один раз", exited_shown == 1, str(len(shown)))
        if shown:
            crash_code, crash_session, crash_report = shown[0]
            check("окну известно, что делал процесс",
                  (crash_session or {}).get("phase") == "model_load")
            check("и где лежит отчёт", crash_report is not None and crash_report.exists())
        second = Path(tmp) / "second.txt"
        check("«на процессоре» — второй запуск стартует с cpu",
              second.exists() and second.read_text() == "cpu",
              second.read_text() if second.exists() else "второго запуска не было")
        check("после штатного второго запуска наблюдатель выходит с 0", code == 0, str(code))
        check("упал уже после сохранения — окном не пугаем",
              len(shown) == exited_shown and supervisor.is_crash(exited_code),
              f"окон: {len(shown) - exited_shown}")
        check("но отчёт и о нём записан",
              len(list(logs.glob("crash-*.txt"))) >= 3, str(sorted(logs.glob("crash-*.txt"))))


_ORIGINAL_ENV = {
    "LOCALAPPDATA": os.environ.get("LOCALAPPDATA", ""),
    "APPDATA": os.environ.get("APPDATA", ""),
}


def main() -> int:
    use_utf8_console()
    parser = argparse.ArgumentParser()
    parser.add_argument("--load-model", action="store_true", help="загрузить whisper (долго)")
    args = parser.parse_args()

    print(f"CallCribe selftest · Python {sys.version.split()[0]} · {sys.platform}")

    test_resampler()
    test_filters()
    test_i18n()
    test_settings()
    test_languages()
    test_language_routing()
    test_model_switch()
    test_device_setting()
    test_compute()
    test_vad()
    test_duplicates()
    test_echo()
    test_settled()
    test_echo_worker()
    test_outputs()
    test_devices()
    test_dual_capture()
    test_capture_supervisor()
    test_crash_handling()
    test_copy_message()
    test_cuda()
    if args.load_model:
        test_model_load()

    summary = f"\nИтого: {PASSED} пройдено, {FAILED} провалено"
    if WARNED:
        summary += f", {WARNED} предупреждение(й)"
    print(summary)
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
