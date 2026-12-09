"""Эхо колонок в микрофоне — удаление по тексту и времени.

Без наушников голос собеседника выходит из колонок и попадает в микрофон.
Конвейер честно распознаёт оба канала, и каждая фраза собеседника
появляется дважды: строкой «Собеседник» (loopback) и строкой «Я» (эхо).

Звук здесь не трогается: эхо ищется в уже распознанном тексте. Эхо — это
слова строки «Я», которые
  * совпадают со словами строки собеседника (с поправкой на то, что
    whisper дважды один и тот же звук пишет чуть по-разному), и
  * звучали В ТО ЖЕ ВРЕМЯ, что и оригинал.
Второе условие и отличает эхо от живой речи: переспросить дословно
(«В четверг в три?» — «В четверг в три.») можно только ПОСЛЕ оригинала.

Целиком строку выбросить мало. Сегментатор микрофона видит эхо как речь,
и если ответить сразу, как собеседник договорил, эхо и ответ уходят ОДНОЙ
фразой: «Ты выкатил фикс? Да, час назад.» Поэтому из строки вырезаются
куски, а остаётся то, что сказано на самом деле, — «Да, час назад.» Тот
же механизм покрывает и одновременную речь: реплика, вставленная посреди
эха, в строке собеседника не находится и остаётся.

Выбор при сомнении — оставить: лишнее слово эха в расшифровке терпимо, а
потерянные собственные слова — нет.

Модуль — чистая логика без потоков и устройств: время передаётся
параметром, поэтому всё проверяется в selftest без звука и без модели.
"""

from __future__ import annotations

import dataclasses
import re
import time
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Iterable

from . import filters
from .capture import LOOPBACK_LABEL, MIC_LABEL
from .config import Config
from .models import Line

_WORD = re.compile(r"\w+(?:['’]\w+)*", re.UNICODE)
_SENTENCE_END = re.compile(r"[.?!…]")

# Сходство слов. Выше _MATCH — одно и то же слово, записанное чуть иначе
# («накатилась» / «накатилось»). Между порогами — «похоже», такое слово
# вырезается, только если оно зажато между совпадениями или стоит у края
# уже найденного эха (см. _extend_edges).
_MATCH = 0.8
_NEAR = 0.5

# Веса выравнивания (локальное, в духе Смита — Уотермана).
_GAP = -1.0
_MISS = -1.0
_NEAR_SCORE = 0.0

# Сколько слов за краем найденного эха проверять на «искажённое эхо».
_EDGE_WORDS = 2

# Шаги обратного прохода.
_STOP, _PAIR, _ME_2_1, _ME_1_2, _SKIP_ME, _SKIP_THEM = range(6)

MATCH, NEAR, MISS = "match", "near", "miss"


@dataclass(slots=True)
class _Token:
    key: str          # нормализованное слово
    start: int        # позиция в тексте строки
    end: int
    t0: float         # оценка времени слова: начало
    t1: float         # и конец
    src: int = 0      # номер строки-источника (для строк собеседника)
    opens: bool = False
    """Слово начинает предложение: первое в строке или после . ? ! …"""

    @property
    def t(self) -> float:
        return (self.t0 + self.t1) / 2


@dataclass(slots=True)
class _Region:
    """Один найденный кусок эха: пары (слова «Я», слова собеседника, вид)."""

    pairs: list[tuple[tuple[int, ...], tuple[int, ...], str]]
    inserted: list[int]           # слова «Я» внутри куска без пары — живая речь

    @property
    def matches(self) -> int:
        return sum(1 for _me, _them, kind in self.pairs if kind == MATCH)

    def me_indices(self) -> list[int]:
        return [i for me, _them, _kind in self.pairs for i in me]

    def them_indices(self) -> list[int]:
        return [j for _me, them, _kind in self.pairs for j in them]


# ---------------------------------------------------------------------------
# слова и их время
# ---------------------------------------------------------------------------


def line_end(line: Line) -> float:
    return line.end if line.end is not None else line.ts


def _key(word: str) -> str:
    return unicodedata.normalize("NFKC", word).casefold().replace("ё", "е")


def _tokens(line: Line, src: int = 0) -> list[_Token]:
    """Слова строки с оценкой времени каждого.

    Время слова внутри фразы whisper без word_timestamps не отдаёт, поэтому
    оно оценивается: длительность строки делится между словами по числу
    символов. На краях строки оценка точная, в середине ошибается на
    паузы — отсюда щедрый echo_word_slack_s.
    """
    found = list(_WORD.finditer(line.text))
    total = sum(len(m.group()) for m in found)
    span = max(0.0, line_end(line) - line.ts)
    tokens: list[_Token] = []
    done = 0
    previous_end = 0
    for match in found:
        size = len(match.group())
        t0 = line.ts + span * done / total
        done += size
        t1 = line.ts + span * done / total
        opens = not tokens or bool(_SENTENCE_END.search(line.text, previous_end, match.start()))
        tokens.append(_Token(_key(match.group()), match.start(), match.end(), t0, t1, src, opens))
        previous_end = match.end()
    return tokens


def _breaks(me: _Token, them: _Token) -> bool:
    """Здесь у «Я» начинается новое предложение, а у собеседника — нет.

    Кусок эха через такое место не тянется. Это и спасает короткий ответ:
    «Ты посмотрел логи? Да.» против «Ты посмотрел логи, да?» — «Да» после
    вопросительного знака уже не продолжение чужой фразы, а своя реплика,
    хоть и совпадает со словом собеседника.
    """
    return me.opens and not them.opens


@lru_cache(maxsize=4096)
def _similarity(a: str, b: str) -> float:
    """Сходство двух записей одного места речи, 0..1."""
    if a == b:
        return 1.0
    a, b = a.replace("'", "").replace("’", ""), b.replace("'", "").replace("’", "")
    if a == b:
        return 1.0
    # Цифры против слова: whisper пишет то «3», то «three». Сопоставить их
    # без словарей чисел нельзя, поэтому это только «похоже».
    if a.isdigit() != b.isdigit():
        return _NEAR
    # Короткие слова — только точное совпадение: «at» и «it» не похожи.
    if min(len(a), len(b)) < 3:
        return 0.0
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def _kind(similarity: float) -> str:
    if similarity >= _MATCH:
        return MATCH
    if similarity >= _NEAR:
        return NEAR
    return MISS


def _score(kind: str, similarity: float) -> float:
    if kind == MATCH:
        return similarity
    if kind == NEAR:
        return _NEAR_SCORE
    return _MISS


# ---------------------------------------------------------------------------
# выравнивание
# ---------------------------------------------------------------------------


def _pair(me: list[_Token], them: list[_Token], mi: tuple[int, ...],
          tj: tuple[int, ...], tol: float) -> tuple[str, float]:
    """Вид и вес пары групп слов. Разошлись по времени — не пара."""
    if abs(me[mi[0]].t - them[tj[0]].t) > tol:
        return MISS, _MISS
    a = "".join(me[i].key for i in mi)
    b = "".join(them[j].key for j in tj)
    similarity = _similarity(a, b)
    # Склейка двух слов ради одного («we will» / «we'll») — только при
    # полном совпадении: иначе она подбирала бы что угодно.
    kind = _kind(similarity)
    if len(mi) + len(tj) > 2 and kind != MATCH:
        return MISS, _MISS
    return kind, _score(kind, similarity)


def _best_region(me: list[_Token], them: list[_Token], me_used: list[bool],
                 them_used: list[bool], tol: float) -> _Region | None:
    """Лучший ещё не использованный кусок совпадения.

    Локальное выравнивание: совпадение +1, расхождение и пропуск −1.
    Кроме пар слово-слово разрешены склейки 2:1 и 1:2 — whisper то пишет
    «we'll», то «we will».
    """
    n, m = len(me), len(them)
    score = [[0.0] * (m + 1) for _ in range(n + 1)]
    step = [[_STOP] * (m + 1) for _ in range(n + 1)]
    kinds: dict[tuple[int, int], str] = {}
    best, best_at = 0.0, (0, 0)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if me_used[i - 1] or them_used[j - 1]:
                continue                      # барьер: уже разобранное слово
            options = [(0.0, _STOP, "")]

            # Начало своего предложения там, где у собеседника его нет, —
            # с этого места кусок может только начаться заново.
            kind, gain = _pair(me, them, (i - 1,), (j - 1,), tol)
            before = 0.0 if _breaks(me[i - 1], them[j - 1]) else score[i - 1][j - 1]
            options.append((before + gain, _PAIR, kind))
            if i >= 2 and not me_used[i - 2] and not me[i - 1].opens:
                kind, gain = _pair(me, them, (i - 2, i - 1), (j - 1,), tol)
                if kind == MATCH:
                    before = 0.0 if _breaks(me[i - 2], them[j - 1]) else score[i - 2][j - 1]
                    options.append((before + gain, _ME_2_1, kind))
            if j >= 2 and not them_used[j - 2] and not them[j - 1].opens:
                kind, gain = _pair(me, them, (i - 1,), (j - 2, j - 1), tol)
                if kind == MATCH:
                    before = 0.0 if _breaks(me[i - 1], them[j - 2]) else score[i - 1][j - 2]
                    options.append((before + gain, _ME_1_2, kind))
            # Лишнее слово «Я» внутри куска — но не начало своего предложения:
            # иначе кусок перешагнул бы через свою реплику целиком.
            if not me[i - 1].opens:
                options.append((score[i - 1][j] + _GAP, _SKIP_ME, ""))
            options.append((score[i][j - 1] + _GAP, _SKIP_THEM, ""))

            value, move, kind = max(options, key=lambda option: option[0])
            if value <= 0.0:
                continue
            score[i][j], step[i][j] = value, move
            if kind:
                kinds[(i, j)] = kind
            if value > best:
                best, best_at = value, (i, j)

    if best <= 0.0:
        return None

    pairs: list[tuple[tuple[int, ...], tuple[int, ...], str]] = []
    inserted: list[int] = []
    i, j = best_at
    while i > 0 and j > 0 and step[i][j] != _STOP and score[i][j] > 0.0:
        move = step[i][j]
        if move == _PAIR:
            pairs.append(((i - 1,), (j - 1,), kinds[(i, j)]))
            i, j = i - 1, j - 1
        elif move == _ME_2_1:
            pairs.append(((i - 2, i - 1), (j - 1,), kinds[(i, j)]))
            i, j = i - 2, j - 1
        elif move == _ME_1_2:
            pairs.append(((i - 1,), (j - 2, j - 1), kinds[(i, j)]))
            i, j = i - 1, j - 2
        elif move == _SKIP_ME:
            inserted.append(i - 1)
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    inserted.reverse()
    return _Region(pairs, inserted)


# ---------------------------------------------------------------------------
# решение по строке
# ---------------------------------------------------------------------------


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _candidates(line: Line, history: Iterable[Line], slack: float) -> list[Line]:
    """Строки собеседника, с которыми строка «Я» пересекается по времени."""
    start, end = line.ts, line_end(line)
    return sorted(
        (
            other for other in history
            if other.ts - slack <= end and line_end(other) + slack >= start
        ),
        key=lambda other: other.ts,
    )


def _contiguous(indices: list[int]) -> bool:
    return indices == list(range(indices[0], indices[-1] + 1))


def _whole_sentence_echo(region: _Region, me: list[_Token], them: list[_Token],
                         line: Line, sources: list[Line], cfg: Config) -> bool:
    """Короткое эхо — целым предложением.

    Эхо короче echo_min_run («Окей, спасибо.», «Готово?») порогом по числу
    слов не пройдёт. Его признаём, если совпало без единого лишнего слова
      * всё строка «Я» целиком, или
      * целое предложение строки «Я» — с целым предложением собеседника
        («Готово? | Да.» против «Готово?»),
    и оно плотно наложено на оригинал по времени.
    """
    if region.inserted or any(kind != MATCH for _me, _them, kind in region.pairs):
        return False
    mine = sorted(region.me_indices())
    theirs = sorted(region.them_indices())
    if not _contiguous(mine) or not _contiguous(theirs):
        return False
    a, b = mine[0], mine[-1]
    if a == 0 and b == len(me) - 1:
        start, end = line.ts, line_end(line)
    else:
        c, d = theirs[0], theirs[-1]
        if not me[a].opens or (b + 1 < len(me) and not me[b + 1].opens):
            return False
        if not them[c].opens or (d + 1 < len(them) and not them[d + 1].opens):
            return False
        start, end = me[a].t0, me[b].t1

    used = sorted({them[j].src for j in theirs})
    covered = sum(_overlap(start, end, sources[s].ts, line_end(sources[s])) for s in used)
    theirs_span = sum(line_end(sources[s]) - sources[s].ts for s in used)
    shorter = min(end - start, theirs_span)
    if shorter <= 0.0 or covered < cfg.echo_short_overlap * shorter:
        return False

    # Каждое слово — на своём месте, а не где-то в длинной фразе
    # собеседника: «да» в ответ посреди его «да, именно так...» — не эхо.
    near = max(cfg.echo_interval_slack_s, end - start)
    return all(
        abs(me[mi[0]].t - them[tj[0]].t) <= near for mi, tj, _kind in region.pairs
    )


def _extend_edges(region: _Region, me: list[_Token], them: list[_Token],
                  me_used: list[bool], them_used: list[bool],
                  removed: list[bool], tol: float) -> None:
    """Искажённое эхо у краёв найденного куска.

    Выравнивание не тянет кусок через слово, которое лишь «похоже», если
    за ним нет совпадения: «...on Thursday at 3» против «...at three»
    оставило бы в строке «Я» одинокое «3». Здесь проверяются соседи края
    попарно: слово «Я» и ещё не разобранное слово собеседника на том же
    месте. Похожи — это тоже эхо. Реплика посреди эха так не съедается: у
    неё нет незанятого слова собеседника напротив.
    """
    me_idx, them_idx = region.me_indices(), region.them_indices()
    for direction in (-1, 1):
        i = (min(me_idx) if direction < 0 else max(me_idx)) + direction
        j = (min(them_idx) if direction < 0 else max(them_idx)) + direction
        for _ in range(_EDGE_WORDS):
            if not (0 <= i < len(me) and 0 <= j < len(them)):
                break
            if me_used[i] or them_used[j] or them[j].src != them[j - direction].src:
                break
            # Своя новая фраза сразу за эхом — «fix? Yes.» против «fix
            # yet?» — не искажённый хвост, даже если слова похожи.
            if direction > 0 and _breaks(me[i], them[j]):
                break
            if direction < 0 and _breaks(me[i + 1], them[j + 1]):
                break
            kind, _gain = _pair(me, them, (i,), (j,), tol)
            if kind == MISS:
                break
            removed[i] = me_used[i] = them_used[j] = True
            i, j = i + direction, j + direction


def _rebuild(line: Line, tokens: list[_Token], removed: list[bool]) -> Line | None:
    """Строка из того, что осталось. None — не осталось ничего стоящего."""
    kept = [index for index, gone in enumerate(removed) if not gone]
    if not kept:
        return None

    text = line.text
    pieces: list[str] = []
    run_start = kept[0]
    for position, index in enumerate(kept):
        last = position + 1 == len(kept) or kept[position + 1] != index + 1
        if not last:
            continue
        # Кусок тянется до следующего слова: знаки препинания после
        # последнего оставленного слова принадлежат ему.
        stop = tokens[index + 1].start if index + 1 < len(tokens) else len(text)
        pieces.append(text[tokens[run_start].start:stop].strip())
        if position + 1 < len(kept):
            run_start = kept[position + 1]

    result = " ".join(piece for piece in pieces if piece)
    result = result.rstrip(" ,;:-–—").strip()
    if removed[0] and result:
        result = result[0].upper() + result[1:]
    result = filters.clean(result)
    # Фильтр галлюцинаций здесь НЕ применяется. Он рассчитан на строку
    # целиком («Thank you.» на тишине), а остаток после эха — это слова,
    # которых в строке собеседника нет, то есть сказанные на самом деле:
    # «Нет.», «Да.», «Ok.», «Спасибо.» после вопроса. Вся строка этот
    # фильтр уже прошла в asr.py.
    if not result:
        return None

    ts = tokens[kept[0]].t0 if removed[0] else line.ts
    end = tokens[kept[-1]].t1 if removed[-1] else line.end
    return dataclasses.replace(line, text=result, ts=ts, end=end)


def strip_echo(line: Line, history: Iterable[Line], cfg: Config) -> Line | None:
    """Строка «Я» без эха строк собеседника из history.

    Возвращает ту же строку (тот же объект), если эха нет; новую строку с
    вырезанным эхом; None, если строка была эхом целиком.
    """
    sources = _candidates(line, history, cfg.echo_interval_slack_s)
    if not sources:
        return line
    me = _tokens(line)
    if not me:
        return line
    them = [token for src, other in enumerate(sources) for token in _tokens(other, src)]
    if not them:
        return line

    longest = max([line_end(line) - line.ts] + [line_end(o) - o.ts for o in sources])
    tol = max(cfg.echo_word_slack_s, 0.15 * longest)

    me_used = [False] * len(me)
    them_used = [False] * len(them)
    removed = [False] * len(me)
    accepted = 0

    while True:
        region = _best_region(me, them, me_used, them_used, tol)
        if region is None:
            break
        matches = region.matches
        ok = matches >= cfg.echo_min_run or (accepted and matches >= cfg.echo_min_extra_run)
        if not ok and not accepted:
            ok = _whole_sentence_echo(region, me, them, line, sources, cfg)
        if not ok:
            break
        accepted += 1
        for mi, tj, kind in region.pairs:
            for j in tj:
                them_used[j] = True
            for i in mi:
                me_used[i] = True
                # Явное расхождение внутри куска — не эхо, а слово, которое
                # whisper услышал на месте чужого. Оставляем: при сомнении
                # решаем в пользу своей речи.
                if kind != MISS:
                    removed[i] = True
        _extend_edges(region, me, them, me_used, them_used, removed, tol)

    if not any(removed):
        return line
    return _rebuild(line, me, removed)


# ---------------------------------------------------------------------------
# поток строк
# ---------------------------------------------------------------------------


class EchoFilter:
    """Фильтр в потоке распознанных строк.

    Строки собеседника проходят сразу и без изменений — они и есть
    оригинал. Строки «Я» придерживаются: каналы распознаются одной
    очередью, и эхо может прийти РАНЬШЕ оригинала (сегментатор микрофона
    закрыл фразу первым). Строка отпускается, когда:
      * собеседник распознан дальше её конца (пришла его строка, кончающаяся
        не раньше, или advance() сообщил, что до этого момента от него
        ничего больше не будет), или
      * истёк предел ожидания (hold_s) с момента, как строка пришла.
    Тогда же решается её судьба: пропустить, обрезать или выбросить.

    Время — параметр now (монотонные секунды), а не часы внутри: так
    фильтр проверяется без ожидания.
    """

    def __init__(
        self,
        cfg: Config | None = None,
        *,
        me_label: str = MIC_LABEL,
        them_label: str = LOOPBACK_LABEL,
        hold_s: float | None = None,
    ):
        self.cfg = cfg or Config()
        # Предел ожидания. По умолчанию — echo_hold_s: им обходится тот, кто
        # не знает, докуда распознан собеседник. Кто знает и сообщает это
        # через advance() (поток распознавания), ставит предел побольше —
        # он тогда лишь страховка, см. Config.echo_max_hold_s.
        self.hold_s = self.cfg.echo_hold_s if hold_s is None else hold_s
        self.me_label = me_label
        self.them_label = them_label
        self._history: list[Line] = []
        self._held: list[tuple[float, Line]] = []     # (крайний срок, строка)
        self._watermark = float("-inf")
        # Счётчики — для журнала: сколько строк фильтр тронул.
        self.dropped = 0
        self.trimmed = 0

    @property
    def held(self) -> int:
        return len(self._held)

    # ------------------------------------------------------------------

    def push(self, line: Line, now: float | None = None) -> list[Line]:
        """Принять распознанную строку. Возвращает строки, готовые к
        показу, в порядке показа (возможно, пустой список)."""
        now = time.monotonic() if now is None else now
        if not self.cfg.echo_filter:
            return [line]
        if line.label == self.them_label:
            self._remember(line)
            return [line] + self._release(now)
        if line.label != self.me_label:
            return [line]
        self._held.append((now + self.hold_s, line))
        return self._release(now)

    def advance(self, until: float, now: float | None = None) -> list[Line]:
        """От собеседника до момента until (wall-clock) больше ничего не
        придёт — например, его очередь на распознавание пуста."""
        self._watermark = max(self._watermark, until)
        return self._release(time.monotonic() if now is None else now)

    def poll(self, now: float | None = None) -> list[Line]:
        """Отпустить строки, чей срок ожидания истёк."""
        return self._release(time.monotonic() if now is None else now)

    def flush(self) -> list[Line]:
        """Отпустить всё — при остановке."""
        held, self._held = self._held, []
        return [line for line in (self._decide(line) for _, line in held) if line]

    # ------------------------------------------------------------------

    def _remember(self, line: Line) -> None:
        self._history.append(line)
        self._watermark = max(self._watermark, line_end(line))
        horizon = self._watermark - self.cfg.echo_history_s
        self._history = [other for other in self._history if line_end(other) >= horizon]

    def _ready(self, deadline: float, line: Line, now: float) -> bool:
        if now >= deadline:
            return True
        # Строка собеседника, начавшаяся позже этого, может задеть конец
        # строки «Я» не больше чем на допуск — а эхо на самом краю
        # ловить дороже, чем держать каждую реплику лишние секунды.
        return self._watermark >= line_end(line) - self.cfg.echo_interval_slack_s

    def _release(self, now: float) -> list[Line]:
        out: list[Line] = []
        waiting: list[tuple[float, Line]] = []
        for deadline, line in self._held:
            if self._ready(deadline, line, now):
                decided = self._decide(line)
                if decided is not None:
                    out.append(decided)
            else:
                waiting.append((deadline, line))
        self._held = waiting
        return out

    def _decide(self, line: Line) -> Line | None:
        result = strip_echo(line, self._history, self.cfg)
        if result is None:
            self.dropped += 1
        elif result is not line:
            self.trimmed += 1
        return result
