"""Распознавание речи. Один поток на весь процесс — модель грузится
один раз, очередь фраз естественным образом сериализует доступ к ней.

ВАЖНО: self.model принадлежит этому потоку и только ему. Модель
CTranslate2 не потокобезопасна, и обращение к ней извне не просто
портит результат — процесс падает с 0xC0000409 при завершении, уже
после того как всё отработало и вывод выглядит корректным. Никогда не
вызывайте worker.model напрямую, отправляйте фразы в очередь.

По той же причине смена модели из окна сделана заявкой (ModelSetting), а
не присваиванием: и создание, и уничтожение модели должны случиться
здесь же, в этом потоке.
"""

from __future__ import annotations

import gc
import logging
import queue
import threading
import time

from . import diagnostics, filters
from .capture import LOOPBACK_LABEL
from .config import (
    KNOWN_LANGUAGES,
    Config,
    DeviceSetting,
    LanguageSetting,
    ModelSetting,
    language_name,
)
from .cuda import (
    cuda_device_count,
    missing_cuda_libraries,
    prepare_cuda_dll_path,
    supported_compute_types,
)
from .echo import EchoFilter
from .i18n import t
from .models import Line, Utterance
from .settings import is_builtin_model, model_display
from .status import Notifier
from .transcript import TranscriptWriter

_LOG = logging.getLogger("callcribe")

# Глубина очереди, после которой имеет смысл сказать пользователю,
# что распознавание отстаёт от разговора.
_LAG_WARN_ITEMS = 6

# Что брать, когда формат не задан руками, — в порядке предпочтения.
# Первый поддержанный и побеждает.
#
# На cuda первым стоит float16: он вдвое легче по памяти и быстрее всего
# там, где вообще есть. Дальше идут форматы с int8-весами — они и на старых
# картах работают, и в скромную видеопамять влезают, а это на четырёх
# гигабайтах, из которых половину занял браузер, решает.
_COMPUTE_PREFERENCE: dict[str, tuple[str, ...]] = {
    "cuda": ("float16", "int8_float16", "int8_float32", "float32"),
    "cpu": ("int8", "int8_float32", "float32"),
}


class TranscriberWorker(threading.Thread):
    def __init__(
        self,
        cfg: Config,
        transcribe_queue: "queue.Queue[Utterance]",
        gui_queue: "queue.Queue[Line]",
        stop_event: threading.Event,
        notifier: Notifier,
        writer: TranscriptWriter,
        language: LanguageSetting | None = None,
        model_setting: ModelSetting | None = None,
        device_setting: DeviceSetting | None = None,
    ):
        super().__init__(daemon=True, name="transcriber")
        self.cfg = cfg
        self.q = transcribe_queue
        self.gui_queue = gui_queue
        self.stop_event = stop_event
        self.notifier = notifier
        self.writer = writer
        # None — не «Авто», а «настройку не передали»: тогда язык берётся из
        # конфигурации и дальше не меняется. Так работает selftest, которому
        # окно не нужно.
        self.language = language if language is not None else LanguageSetting(cfg.language)
        self.model_setting = (
            model_setting if model_setting is not None else ModelSetting(cfg.whisper_model)
        )
        # None — устройство берётся из конфигурации (так гоняется selftest);
        # иначе его выбирают в окне, и новое значение действует со
        # следующей загрузки модели.
        self.device_setting = device_setting
        # Каким было устройство, когда поднималась текущая модель: если смена
        # не удалась, возвращаться надо и к модели, и к нему.
        self._loaded_device = self._requested_device()

        self.ready = threading.Event()
        self.failed = threading.Event()
        # Взведён, пока модель грузится, — и при старте, и при смене на ходу.
        # Окно по нему показывает, что происходит: смена large-v3 занимает
        # десятки секунд, и без этого выглядит как зависание.
        self.loading = threading.Event()
        self.loading_name = ""
        self.device_label = ""
        self.model = None
        self._auto_fix_reported = False
        # Поток, который кладёт фразы в очередь (наблюдатель захвата). При
        # остановке распознавание ждёт его, см. run(). Он же говорит, докуда
        # собеседник уже «рассчитался», — это нужно фильтру эха.
        self.producer: threading.Thread | None = None

        # Эхо колонок в микрофоне (echo.py). Строки «Я» фильтр придерживает,
        # пока не распознано всё, что собеседник сказал одновременно с ними.
        # Замок — потому что при остановке придержанное отпускает и главный
        # поток (finish()), если этот не успел закончить сам.
        self.echo = EchoFilter(cfg)
        self._echo_lock = threading.Lock()
        self._echo_closed = False

    # ------------------------------------------------------------------

    def _requested_device(self) -> str:
        if self.device_setting is not None:
            return self.device_setting.get()
        return (self.cfg.whisper_device or "auto").lower()

    def _resolve_device(self) -> tuple[str, str]:
        requested = self._requested_device()
        device = requested
        if device == "auto":
            count = cuda_device_count()
            device = "cuda" if count > 0 else "cpu"
            if count == 0:
                self.notifier.warn(t("asr.no_cuda"))

        if device == "cuda":
            # Видеокарта видна, а библиотек счёта нет — модель загрузится и
            # будет ронять каждую фразу (см. cuda.missing_cuda_libraries).
            # Молча уйти на CPU нельзя: человек должен узнать, что у него
            # простаивает видеокарта и как это чинится одной командой.
            missing = missing_cuda_libraries()
            if missing:
                self.notifier.warn(t(
                    "asr.cuda_libs_missing", libraries=", ".join(missing)
                ))
                # Выбор "cuda" руками оставляем как выбрали: подменять явное
                # решение — не наше дело, а предупреждение уже прозвучало.
                if requested == "auto":
                    device = "cpu"

        return device, self._resolve_compute(device)

    def _resolve_compute(self, device: str) -> str:
        """Формат вычислений, который эта машина действительно умеет.

        «На cuda всегда float16» было предположением ценой в процесс: на
        Pascal этого формата нет, и модель не отказывалась грузиться, а
        уносила приложение целиком (см. cuda.supported_compute_types).
        Поэтому спрашиваем, а не предполагаем.
        """
        supported = supported_compute_types(device)
        wanted = self.cfg.whisper_compute

        # Спросить не у кого — остаёмся на прежнем поведении: выдумывать
        # тут нечего, а менять его вслепую не лучше, чем не менять.
        if not supported:
            return wanted or ("float16" if device == "cuda" else "int8")

        if wanted and wanted in supported:
            return wanted

        chosen = next(
            (name for name in _COMPUTE_PREFERENCE.get(device, ()) if name in supported),
            sorted(supported)[0],
        )
        if wanted:
            # Явный выбор здесь всё же подменяем — в отличие от выбора
            # устройства. Разница в цене ошибки: неподдержанное устройство
            # работает медленно, неподдержанный формат не работает вовсе.
            self.notifier.warn(t(
                "asr.compute_unsupported",
                compute=wanted, device=device, chosen=chosen,
                available=", ".join(sorted(supported)),
            ))
        elif device == "cuda" and chosen != "float16":
            self.notifier.info(t("asr.compute_fallback", chosen=chosen))
        return chosen

    def _construct(self, model_name: str, device: str, compute: str, phase: str):
        """Сам конструктор модели — единственное место, где процесс может
        исчезнуть без исключения (float16 на Pascal, кончилась видеопамять).
        Поэтому фаза пишется прямо перед ним: по ней наблюдатель узнает, что
        падение случилось именно здесь, и на каком устройстве."""
        from faster_whisper import WhisperModel

        self.notifier.info(
            t("asr.loading", model=model_display(model_name), device=device, compute=compute)
        )
        diagnostics.set_phase(phase, model=model_name, device=device, compute=compute)
        return WhisperModel(model_name, device=device, compute_type=compute)

    def _build_model(self, model_name: str, cpu_fallback: str | None, phase: str = "model_load"):
        """Загрузить модель. Возвращает (модель, имя, подпись устройства).

        cpu_fallback — на что заменить модель, если GPU не поднялся. При
        старте это large-v3-turbo: на CPU он единственный успевает за
        разговором. А при смене модели из окна подменять её нельзя — там
        cpu_fallback=None, и на CPU повторяется та же модель, которую
        попросили: пользователь выбрал явно, и молча дать ему другую
        значит соврать в подписи.
        """
        device, compute = self._resolve_device()

        # Машина без видеокарты. large-v3 здесь загрузится без единой
        # ошибки и будет отставать от разговора навсегда: человек увидит
        # не «медленно», а растущую очередь и пустое окно — и решит, что
        # приложение сломано. Поэтому подменяем модель до загрузки, а не
        # после первой опоздавшей фразы.
        #
        # Только на старте (cpu_fallback задан) и только для имени размера:
        # выбранную вручную папку или репозиторий подменять нечем, да и
        # выбраны они явно.
        if (
            cpu_fallback
            and device == "cpu"
            and model_name != cpu_fallback
            and is_builtin_model(model_name)
        ):
            self.notifier.warn(t(
                "asr.cpu_model_swap",
                requested=model_display(model_name),
                model=model_display(cpu_fallback),
            ))
            model_name = cpu_fallback

        try:
            model = self._construct(model_name, device, compute, phase)
        except Exception as exc:
            diagnostics.log_exception(f"model {model_name} on {device}/{compute}", exc)
            if device != "cuda":
                raise
            # Типовые причины: нет cuDNN 9, нет свободной VRAM (LM Studio),
            # старый драйвер. Ни одна из них не повод падать целиком.
            # Но причина бывает и вовсе не в видеокарте — например, в
            # выбранной папке нет model.bin, — поэтому виноватым здесь
            # никого не назначаем, а просто повторяем на CPU.
            self.notifier.warn(t(
                "asr.gpu_retry",
                model=model_display(model_name),
                error=f"{type(exc).__name__}: {exc}",
            ))
            device = "cpu"
            compute = self._resolve_compute(device)
            model_name = cpu_fallback or model_name
            model = self._construct(model_name, device, compute, phase)

        return model, model_name, f"{model_display(model_name)} · {device}/{compute}"

    def _load_model(self):
        found = prepare_cuda_dll_path()
        if found:
            self.notifier.info(t("asr.cuda_dlls", count=len(found)))

        requested = self.model_setting.get()
        self.loading_name = requested
        self.loading.set()
        self._loaded_device = self._requested_device()
        try:
            model, loaded, label = self._build_model(
                requested, self.cfg.cpu_fallback_model
            )
        finally:
            self.loading.clear()

        self.device_label = label
        self.model_setting.confirm(loaded)
        return model

    def _mark_listening(self) -> None:
        """Фаза «слушаю» — с устройством, на котором реально стоит модель:
        падение посреди звонка на видеокарте лечится иначе, чем на CPU."""
        _name, _sep, placement = self.device_label.rpartition(" · ")
        device, _slash, compute = placement.partition("/")
        diagnostics.set_phase(
            "listening", model=self.model_setting.get(), device=device, compute=compute
        )

    def _switch_model(self, requested: str) -> None:
        """Сменить модель по заявке из окна. Вызывается только этим потоком.

        Старую модель отпускаем ДО загрузки новой, а не после: держать в
        памяти две large-v3 сразу — это лишние 3 ГБ, и на видеокарте
        средних размеров переключение просто не влезет. Расплата за это —
        окно, в котором модели нет вообще, поэтому при неудаче сразу же
        поднимаем обратно прежнюю.
        """
        previous = self.model_setting.get()
        previous_device = self._loaded_device
        wanted_device = self._requested_device()
        self.loading_name = requested
        self.loading.set()
        self.model = None
        gc.collect()

        try:
            model, loaded, label = self._build_model(requested, None, phase="model_switch")
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            # Назад — к модели И к устройству, на котором она работала: если
            # не поднялось как раз новое устройство, прежняя модель на нём
            # не поднимется тоже, и звонок остался бы без расшифровки.
            if self.device_setting is not None and wanted_device != previous_device:
                self.device_setting.set(previous_device)
            try:
                model, loaded, label = self._build_model(previous, None, phase="model_switch")
            except Exception as restore_exc:
                diagnostics.log_exception("restoring the previous model", restore_exc)
                self.loading.clear()
                self.failed.set()
                self.notifier.fatal(t(
                    "asr.model_restore_failed",
                    model=model_display(requested), error=error,
                    current=model_display(previous),
                    restore_error=f"{type(restore_exc).__name__}: {restore_exc}",
                ))
                return
            self.model, self.device_label = model, label
            self.model_setting.confirm(loaded)
            self.loading.clear()
            self._mark_listening()
            self.notifier.warn(t(
                "asr.model_switch_failed",
                model=model_display(requested), error=error,
                current=model_display(previous),
            ))
            return

        self.model, self.device_label = model, label
        self.model_setting.confirm(loaded)
        self._loaded_device = wanted_device
        self.loading.clear()
        self._mark_listening()
        self.notifier.info(t("asr.model_switched", device=label))

    def _decode(self, audio, language: str | None):
        return self.model.transcribe(
            audio,
            language=language,
            initial_prompt=self.cfg.prompt_for(language),
            beam_size=self.cfg.beam_size,
            condition_on_previous_text=False,
            # Второй рубеж после webrtcvad: отсекает сегменты, где речи
            # на самом деле нет, до того как декодер начнёт фантазировать.
            vad_filter=self.cfg.use_whisper_vad_filter,
            vad_parameters={
                "threshold": 0.35,
                "min_silence_duration_ms": 300,
                "speech_pad_ms": 200,
            },
            no_speech_threshold=self.cfg.no_speech_threshold,
            log_prob_threshold=self.cfg.log_prob_threshold,
            compression_ratio_threshold=self.cfg.compression_ratio_threshold,
        )

    def _nearest_known(self, info) -> str | None:
        """Самый вероятный язык ИЗ НАШЕГО списка по раскладке детектора."""
        probs = getattr(info, "all_language_probs", None) or ()
        allowed = [(prob, code) for code, prob in probs if code in KNOWN_LANGUAGES]
        return max(allowed)[1] if allowed else None

    def _resolve_language(self, audio) -> str | None:
        """Определить язык фразы, ничего не декодируя.

        faster-whisper определяет язык СРАЗУ, а сегменты отдаёт лениво: к
        моменту возврата из transcribe() детектор уже отработал, а декодер
        ещё не начинал. Значит, генератор можно закрыть и позвать модель
        второй раз — с явным языком и, что важнее, с промптом этого языка.
        Лишнего прохода энкодера это не добавляет: в режиме «Авто» детектор
        и так кодирует окно отдельно от декодера.
        """
        segments, info = self._decode(audio, None)
        close = getattr(segments, "close", None)
        if close is not None:
            close()

        detected = info.language
        if detected in KNOWN_LANGUAGES or not self.cfg.restrict_auto_language:
            return detected

        nearest = self._nearest_known(info)
        if nearest is None:            # раскладки нет — доверяем детектору
            return detected

        text = t(
            "asr.auto_off_list",
            detected=detected,
            probability=f"{info.language_probability:.0%}",
            chosen=language_name(nearest),
        )
        if self._auto_fix_reported:
            self.notifier.info(text)
        else:
            self._auto_fix_reported = True
            self.notifier.warn(t("asr.auto_off_list_hint", text=text))
        return nearest

    def _transcribe(self, utt: Utterance) -> str:
        language = self.language.get()
        if language is None:
            language = self._resolve_language(utt.audio)
        segments, _info = self._decode(utt.audio, language)

        parts: list[str] = []
        for segment in segments:
            no_speech = getattr(segment, "no_speech_prob", None)
            if no_speech is not None and no_speech > self.cfg.max_no_speech_prob:
                continue
            avg_logprob = getattr(segment, "avg_logprob", None)
            if avg_logprob is not None and avg_logprob < self.cfg.min_avg_logprob:
                continue

            piece = filters.clean(segment.text)
            if not piece or filters.is_hallucination(piece):
                continue
            parts.append(piece)

        text = filters.clean(" ".join(parts))
        if not text or filters.is_hallucination(text):
            return ""
        return text

    # ------------------------------------------------------------------

    def run(self) -> None:
        try:
            self.model = self._load_model()
        except Exception as exc:
            diagnostics.log_exception("loading the model", exc)
            self.failed.set()
            self.ready.set()  # чтобы окно перестало ждать
            self.notifier.fatal(t("asr.load_failed", error=f"{type(exc).__name__}: {exc}"))
            return

        self.notifier.info(t("asr.ready", device=self.device_label))
        self._mark_listening()
        self.ready.set()
        lag_reported = False

        while True:
            # Придержанные фильтром эха строки «Я» — на каждом круге: и после
            # фразы, и на пустой очереди (раз в полсекунды). Собеседник мог
            # за это время замолчать, и ждать больше нечего.
            self._release_held()

            # Заявку на смену модели забираем ПЕРЕД взятием фразы: иначе
            # переключение ждало бы конца текущей — а её как раз и хотят
            # разобрать уже новой моделью.
            self._apply_pending_model()

            try:
                utt = self.q.get(timeout=0.5)
            except queue.Empty:
                # Пустая очередь при остановке — ещё не конец: захват в этот
                # момент дописывает недосказанные фразы. Уйти раньше него —
                # потерять последнюю реплику звонка.
                producer = self.producer
                if self.stop_event.is_set() and not (producer and producer.is_alive()):
                    break
                lag_reported = False
                continue

            if self.failed.is_set():   # модель не поднялась после смены
                continue

            pending = self.q.qsize()
            if pending >= _LAG_WARN_ITEMS and not lag_reported:
                self.notifier.warn(t("asr.lagging", count=pending))
                lag_reported = True

            started = time.monotonic()
            try:
                text = self._transcribe(utt)
            except Exception as exc:
                diagnostics.log_exception("transcribing a phrase", exc)
                self.notifier.warn(
                    t("asr.phrase_failed", error=f"{type(exc).__name__}: {exc}")
                )
                continue

            if not text:
                continue

            line = Line(utt.ts, utt.label, text, utt.ts + utt.duration)
            self._publish(line)

            elapsed = time.monotonic() - started
            if elapsed > utt.duration:
                self.notifier.info(t(
                    "asr.slower_than_realtime",
                    duration=utt.duration, elapsed=elapsed,
                ))

        # Очередь пуста, захват закрыт: всё придержанное — на диск, пока
        # writer ещё открыт (finalize() вызывают после нашего join).
        self.flush_held()

    # ------------------------------------------------------------------
    # эхо
    # ------------------------------------------------------------------

    def _them_settled(self) -> float | None:
        """Раньше какого момента от собеседника больше ничего не придёт.

        Складывается из двух мест, где его фраза может быть сейчас: ещё в
        сегментаторе (наблюдатель захвата) или уже в очереди. Фраза, которую
        распознаёт этот поток, в расчёт не входит: сюда он приходит только
        между фразами. Порядок чтения важен — сначала сегментаторы, потом
        очередь: фраза, переезжающая из первого во второе, так будет видна
        хотя бы в одном месте. None — узнать не у кого.
        """
        settled = getattr(self.producer, "settled_until", None)
        if settled is None:
            return None
        mark = settled(LOOPBACK_LABEL)
        if mark is None:
            return None
        with self.q.mutex:
            pending = [utt.ts for utt in self.q.queue if utt.label == LOOPBACK_LABEL]
        return min([mark, *pending])

    def _emit(self, lines: list[Line]) -> None:
        for line in lines:
            # Сначала на диск, потом в окно: если что-то упадёт при
            # отрисовке, расшифровка всё равно уже сохранена.
            self.writer.append(line)
            self.gui_queue.put(line)

    def _publish(self, line: Line) -> None:
        """Распознанная строка — через фильтр эха на диск и в окно."""
        with self._echo_lock:
            if self._echo_closed:
                self._emit([line])
                return
            mark = self._them_settled()
            # Знаем, докуда распознан собеседник, — ждём ровно до этого, а
            # предел остаётся страховкой. Не знаем — короткий предел.
            self.echo.hold_s = (
                self.cfg.echo_max_hold_s if mark is not None else self.cfg.echo_hold_s
            )
            out = self.echo.push(line)
            if mark is not None:
                out += self.echo.advance(mark)
            self._emit(out)

    def _release_held(self) -> None:
        with self._echo_lock:
            if self._echo_closed or not self.echo.held:
                return
            mark = self._them_settled()
            out = self.echo.advance(mark) if mark is not None else []
            out += self.echo.poll()
            self._emit(out)

    def flush_held(self) -> None:
        """Решить судьбу всего придержанного и отдать на диск и в окно.

        Зовётся при остановке — самим потоком в конце run() или главным из
        finish(), если поток не уложился. После этого фильтр закрыт: строка,
        распознанная позже, идёт мимо него, а не застревает навсегда.
        """
        with self._echo_lock:
            if self._echo_closed:
                return
            self._echo_closed = True
            self._emit(self.echo.flush())
            if self.echo.dropped or self.echo.trimmed:
                _LOG.info(
                    "echo filter: %d line(s) dropped, %d trimmed",
                    self.echo.dropped, self.echo.trimmed,
                )

    def finish(self, timeout: float) -> None:
        """Остановка со стороны главного потока: дождаться потока и в любом
        случае отпустить придержанное — ДО writer.finalize().

        Поток, закончивший штатно, отпускает всё сам. Не уложился в
        таймаут (очередь длинная, CPU медленный) — придержанное отпускаем
        отсюда: строки «Я», уже распознанные, терять нельзя.
        """
        self.join(timeout=max(0.0, timeout))
        self.flush_held()
    def _apply_pending_model(self) -> None:
        if self.model_setting.pending() is None:
            return
        # «Гружусь» взводим ДО того, как забрать заявку. Между этими двумя
        # действиями окно успевает опросить состояние, и увидев «заявки
        # больше нет, и загрузка не идёт», решило бы, что переключение
        # провалилось, — хотя оно ещё и не начиналось.
        self.loading.set()
        requested = self.model_setting.take()
        if requested is None:
            self.loading.clear()
            return
        self.loading_name = requested
        try:
            self._switch_model(requested)
        except Exception as exc:
            # На всякий пожарный: сюда попадать нечем, но остаться без
            # модели молча — худший из исходов.
            diagnostics.log_exception("switching the model", exc)
            self.loading.clear()
            self.failed.set()
            self.notifier.fatal(
                t("asr.load_failed", error=f"{type(exc).__name__}: {exc}")
            )
