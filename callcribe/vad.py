"""Нарезка непрерывного звука на законченные фразы по паузам."""

from __future__ import annotations

import queue
import sys
import threading
import time
from collections import deque
from typing import TYPE_CHECKING

import numpy as np
import webrtcvad

from . import diagnostics
from .config import Config
from .i18n import speaker, t
from .models import Utterance
from .status import Notifier

if TYPE_CHECKING:          # pragma: no cover - только для аннотации ниже
    from .audio import AudioCapture

# Источник звука нужен сегментатору двумя своими полями — label и
# out_queue, — поэтому импорт только для типизации. Иначе разбор этого
# модуля тянет за собой audio.py, а с ним pyaudiowpatch, которого нет
# нигде, кроме Windows: сегментация — чистая арифметика над массивами,
# и запирать её проверку на одной платформе незачем.


class VadSegmenter(threading.Thread):
    """Копит 30-мс кадры, отличает речь от тишины, на паузе отдаёт целую
    фразу (с прероллом) в очередь на распознавание.

    Отличия от наивной схемы:
      * метка времени — НАЧАЛО фразы, а не конец. Иначе 15-секундный монолог
        встанет в расшифровке позже короткой реплики, начавшейся после него;
      * хвостовая тишина обрезается до trailing_silence_keep_ms — длинный
        хвост тишины провоцирует галлюцинации whisper;
      * принудительная нарезка длинного монолога не сбрасывает состояние
        «идёт речь» и оставляет перехлёст, чтобы не разрезать слово пополам.
    """

    def __init__(
        self,
        capture: "AudioCapture",
        cfg: Config,
        transcribe_queue: "queue.Queue[Utterance]",
        stop_event: threading.Event,
        pause_event: threading.Event,
        notifier: Notifier | None = None,
    ):
        super().__init__(daemon=True, name=f"vad-{capture.label}")
        self.capture = capture
        self.cfg = cfg
        self.transcribe_queue = transcribe_queue
        self.stop_event = stop_event
        self.pause_event = pause_event
        # None — жаловаться некуда (так гоняется selftest): тогда отказ
        # уходит в stderr, а не в окно.
        self.notifier = notifier

        self.vad = webrtcvad.Vad(cfg.vad_aggressiveness)
        self.frame_len = cfg.frame_len
        self.frame_dur = cfg.frame_ms / 1000

        self.preroll: deque[np.ndarray] = deque(maxlen=cfg.preroll_frames)
        self.buffer = np.zeros(0, dtype=np.float32)
        self.triggered = False
        self.voiced: list[np.ndarray] = []
        self.flags: list[bool] = []   # речь/тишина по кадрам, параллельно voiced
        self.silence_run = 0
        self.start_ts = 0.0
        self._buf_start_ts = 0.0

        # Докуда этот канал «рассчитался» — см. settled_until(). Пишет поток
        # сегментатора, читает поток распознавания: оба поля — простые
        # значения, присваивание которых атомарно.
        self._preroll_dur = cfg.preroll_frames * self.frame_dur
        self._idle_margin = (cfg.preroll_ms + cfg.read_ms + cfg.frame_ms) / 1000 + 0.1
        self._settled_ts = time.time() - self._idle_margin
        self._waiting = False
        # Когда пришёл последний пакет — чтобы заметить, что звук пропал
        # посреди фразы (см. _end_on_gap).
        self._last_chunk_at = time.monotonic()

    # ------------------------------------------------------------------

    def _is_speech(self, frame: np.ndarray) -> bool:
        pcm16 = (np.clip(frame, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
        return self.vad.is_speech(pcm16, self.cfg.sample_rate_target)

    def _flush(self, *, drop_frames: int = 0, keep_tail: int = 0, continued: bool = False) -> None:
        """Отправляет накопленное на распознавание.

        drop_frames — сколько кадров хвостовой тишины выбросить;
        keep_tail   — сколько кадров оставить началом следующей фразы;
        continued   — остаёмся ли в состоянии «идёт речь».
        """
        keep = max(0, len(self.voiced) - drop_frames)
        payload = self.voiced[:keep] if drop_frames else self.voiced
        if payload:
            audio = np.concatenate(payload)
            duration_ms = len(audio) / self.cfg.sample_rate_target * 1000
            if duration_ms >= self.cfg.min_utterance_ms:
                self.transcribe_queue.put(Utterance(
                    self.capture.label, self.start_ts, audio,
                    self.cfg.sample_rate_target,
                ))

        tail = self.voiced[-keep_tail:] if keep_tail else []
        emitted = len(self.voiced) - len(tail)
        self.voiced = list(tail)
        self.flags = self.flags[-keep_tail:] if keep_tail else []
        self.silence_run = 0
        self.triggered = continued

        if continued:
            self.start_ts += emitted * self.frame_dur
        else:
            self.preroll.clear()
            self.start_ts = 0.0

    def _find_split(self, min_gap: int) -> int | None:
        """Индекс, по которому лучше всего разрезать накопленную речь.

        Ищем самую длинную паузу в буфере и режем по её середине. Порог
        подбирать не нужно — берём лучшее из того, что реально было; если
        подходящей паузы нет вовсе, возвращаем None и режем по живому.
        """
        best_len, best_end, run = 0, -1, 0
        for index in range(self.cfg.min_chunk_frames, len(self.flags)):
            if self.flags[index]:
                run = 0
            else:
                run += 1
                if run > best_len:
                    best_len, best_end = run, index
        if best_len < min_gap:
            return None
        cut = best_end - best_len // 2
        return cut if cut > self.cfg.min_chunk_frames else None

    def _split_at(self, cut: int) -> None:
        """Отдаёт voiced[:cut] на распознавание, остальное продолжает копиться."""
        rest = len(self.voiced) - cut
        self._flush(drop_frames=rest, keep_tail=rest, continued=True)

    def _end_on_gap(self) -> None:
        """Пакетов нет дольше packet_gap_end_ms, а фраза открыта — закрыть.

        Собеседника оборвало посреди фразы: звонилка зависла или звук
        выключили, и loopback молчащего вывода не отдаёт ничего — ни речи,
        ни тишины. Ждать тишины, как обычно, значит ждать возвращения звука:
        фраза не распознаётся, фильтр эха держит строки «Я», а вернувшийся
        звук приклеился бы к старой фразе через дыру во времени.

        Недобранный кусок кадра выбрасывается: его время — до обрыва, и
        склеивать его с тем, что придёт после, нельзя.
        """
        self._flush(drop_frames=max(0, self.silence_run - self.cfg.keep_silence_frames))
        self.buffer = np.zeros(0, dtype=np.float32)
        self._settled_ts = self._buf_start_ts - self._preroll_dur

    def _reset(self) -> None:
        """Сброс состояния — например, при паузе, чтобы не склеить фразы
        по разные стороны от неё."""
        if self.triggered:
            self._flush(drop_frames=max(0, self.silence_run - self.cfg.keep_silence_frames))
        self.buffer = np.zeros(0, dtype=np.float32)
        self.preroll.clear()

    def settled_until(self) -> float:
        """Момент (wall-clock), раньше которого ни одна фраза этого канала
        уже не начнётся, не попав сначала в очередь на распознавание.

        Нужен фильтру эха (echo.py): строку «Я» можно решать, только когда
        всё, что собеседник сказал одновременно с ней, уже распознано. Что
        уже в очереди — видно по очереди; здесь — то, чего в ней ещё нет:
          * фраза идёт — её начало;
          * сегментатор ждёт звука и ничего не копит — «сейчас» минус
            запас на блок чтения и преролл. Именно этот случай важен:
            loopback молчащего вывода не отдаёт НИ ОДНОГО пакета, и по
            времени последнего пакета канал казался бы застрявшим навсегда;
          * разбирает блок — то, на чём он остановился в прошлый раз.
        Поток не запущен или уже закончился — канал ничего не копит.
        """
        if not self.is_alive() or (
            self._waiting and not self.triggered and self.capture.out_queue.empty()
        ):
            return time.time() - self._idle_margin
        return self._settled_ts

    # ------------------------------------------------------------------

    def run(self) -> None:
        """Обёртка над циклом: сегментация не имеет права умереть молча.

        Соседние потоки свои отказы уже переживают — захват считает ошибки
        колбэка, распознавание ловит сбой на каждой фразе. Здесь же любое
        исключение (webrtcvad не принял частоту или длину кадра, кончилась
        память) уносило поток целиком: фразы больше не появляются никогда,
        а окно продолжает бодро показывать «слушаю». Под pythonw, которым
        приложение и запускается ярлыком, трассировка уходит в никуда, так
        что снаружи это выглядит как «ничего не происходит, ошибок нет».
        """
        try:
            self._loop()
        except Exception as exc:
            diagnostics.log_exception(f"segmenter {self.name}", exc)
            text = t(
                "vad.crashed",
                label=speaker(self.capture.label),
                error=f"{type(exc).__name__}: {exc}",
            )
            # Предупреждение, а не отказ: наблюдатель захвата (capture.py)
            # увидит умерший сегментатор и пересоздаст канал сам.
            if self.notifier is not None:
                self.notifier.warn(text)
            else:
                print(text, file=sys.stderr, flush=True)

    def _loop(self) -> None:
        was_paused = False

        gap = self.cfg.packet_gap_end_ms / 1000
        while True:
            self._waiting = True
            try:
                # Посреди фразы просыпаемся чаще: пропавший звук надо
                # заметить вовремя, а не с точностью до полсекунды.
                chunk_ts, chunk = self.capture.out_queue.get(
                    timeout=0.1 if self.triggered else 0.5
                )
            except queue.Empty:
                self._waiting = False
                if self.stop_event.is_set():
                    break
                if self.pause_event.is_set() and not was_paused:
                    self._reset()
                    was_paused = True
                elif self.triggered and time.monotonic() - self._last_chunk_at >= gap:
                    self._end_on_gap()
                continue

            self._waiting = False
            self._last_chunk_at = time.monotonic()
            if was_paused:
                was_paused = False

            # chunk_ts проставлен потоком захвата и означает конец блока,
            # отсюда получаем время начала всего, что лежит в буфере.
            self.buffer = np.concatenate([self.buffer, chunk])
            self._buf_start_ts = chunk_ts - len(self.buffer) / self.cfg.sample_rate_target

            while len(self.buffer) >= self.frame_len:
                frame_ts = self._buf_start_ts
                frame = self.buffer[: self.frame_len]
                self.buffer = self.buffer[self.frame_len :]
                self._buf_start_ts += self.frame_dur

                speech = self._is_speech(frame)

                if not self.triggered:
                    self.preroll.append(frame)
                    if speech:
                        self.triggered = True
                        self.voiced = list(self.preroll)
                        # Преролл — это тишина перед речью, речевой в нём
                        # только последний кадр. flags обязан идти ровно
                        # параллельно voiced, иначе разрез уедет по индексам.
                        self.flags = [False] * (len(self.preroll) - 1) + [True]
                        # Преролл заканчивается текущим кадром, значит фраза
                        # началась на (len(preroll) - 1) кадров раньше него.
                        self.start_ts = frame_ts - (len(self.preroll) - 1) * self.frame_dur
                        self.preroll.clear()
                        self.silence_run = 0
                    continue

                self.voiced.append(frame)
                self.flags.append(speech)
                self.silence_run = 0 if speech else self.silence_run + 1

                if self.silence_run >= self.cfg.end_silence_frames:
                    # Фраза закончилась.
                    self._flush(
                        drop_frames=max(0, self.silence_run - self.cfg.keep_silence_frames)
                    )
                    continue

                # min(), а не soft_frames: жёсткий предел обязан срабатывать
                # даже если мягкий выкрутили выше него.
                if len(self.voiced) < min(self.cfg.soft_frames, self.cfg.max_frames):
                    continue

                # Речь идёт давно. Режем по самой заметной паузе в буфере —
                # так стык приходится на промежуток между словами, а не на
                # середину слова, и текст появляется, не дожидаясь конца
                # монолога.
                cut = self._find_split(self.cfg.split_silence_frames)
                if cut is not None:
                    self._split_at(cut)
                elif len(self.voiced) >= self.cfg.max_frames:
                    # Ни одной паузы за всё время — человек читает список
                    # без единого вдоха. Режем по любой тишине, а если нет
                    # и её, то по живому с перехлёстом.
                    cut = self._find_split(1)
                    if cut is not None:
                        self._split_at(cut)
                    else:
                        self._flush(keep_tail=self.cfg.overlap_frames, continued=True)

            # Блок разобран — точка, в которой состояние согласовано: фраза
            # либо идёт (и тогда раньше её начала ничего не появится), либо
            # нет — и новая начнётся не раньше преролла от разобранного.
            self._settled_ts = (
                self.start_ts if self.triggered else self._buf_start_ts - self._preroll_dur
            )

        # Дослать то, что осталось на момент остановки.
        if self.triggered:
            self._flush(drop_frames=max(0, self.silence_run - self.cfg.keep_silence_frames))
