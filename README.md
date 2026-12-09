# CallCribe

Live transcription of work calls on Windows, entirely on your own machine.

It listens to your microphone and to the system audio at the same time, cuts
speech into phrases at the pauses, transcribes with `faster-whisper`, and
shows the text in a window you can copy from — all of it with **Copy all**, or
one phrase with the **Copy** button that appears when you hover over it. From
the keyboard, pick a phrase with the **Up** and **Down** arrows and copy it with
**Ctrl+C** (**Esc** drops the choice). A single phrase is copied without its
timestamp and speaker label. Every line is also written to a Markdown file as it
arrives.

**Nothing is sent anywhere.** No audio, no text ever leaves the machine. The
only network access in the app's whole life is the one-time model download on
first start, and you can [avoid even that](#fully-offline-install).

Interface in English or Russian; speech recognition in Russian, English or
Spanish. Those two are separate settings — an English interface transcribes a
Russian call just fine.

> Читаете по-русски? [README.ru.md](README.ru.md) — та же документация,
> подробнее в местах про русскую речь.

---

## Requirements

Read this bit. Most of what can go wrong is here.

| | |
|---|---|
| **OS** | Windows 10 or 11. Not portable — system audio is captured through WASAPI loopback, a Windows-only API. |
| **Python** | 3.10 – 3.12. 3.11 or 3.12 are the safe picks; the newest release often has no `PyAudioWPatch` wheel yet. The app refuses to start below 3.10 with a message saying so. |
| **Disk** | ~2 GB for the environment, plus the model: about 1.6 GB for `large-v3-turbo`, about 3 GB for `large-v3`. Models are cached in `%USERPROFILE%\.cache\huggingface`, not in this folder. |
| **Internet** | Once, to download the model. After that the app is fully offline — see [Fully offline install](#fully-offline-install) if it must never touch the network. |
| **GPU** | Optional. An NVIDIA card with a current driver gets you a ~25x real-time margin. Without one it runs on the CPU and automatically starts with a lighter model. No system-wide CUDA toolkit needed — the wheels carry their own DLLs. |
| **Headphones** | Recommended. Over speakers the other party's voice also reaches your microphone and would be transcribed twice, once per channel. An [echo filter](#speaker-echo), on by default, removes those repeats from the transcript — but its thresholds have not yet been checked on real calls, so headphones remain the reliable option. |

## Install

```powershell
git clone https://github.com/dx125/CallCribe.git
cd CallCribe
powershell -ExecutionPolicy Bypass -File setup.ps1
```

That is the whole thing. `setup.ps1` finds a suitable Python, creates `.venv`,
and installs dependencies — with the CUDA wheels if it sees an NVIDIA driver
and without them if it does not. Force the choice with `-Gpu` or `-Cpu` when
the guess is wrong.

<details>
<summary>Doing it by hand instead</summary>

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt        # CPU
.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt    # + CUDA 12, ~700 MB
```

`requirements-gpu.txt` includes `requirements.txt`, so it is one command
either way, never both.
</details>

Check the machine before you rely on it in a real call:

```powershell
.venv\Scripts\python.exe selftest.py
```

It runs synthetic audio through the resampler and the VAD, exercises the
hallucination filter, verifies the message catalog against the code, saves and
reloads settings, switches models against a stub, then lists the audio devices
it found and says whether transcription will land on the GPU or the CPU. No
model needed. Add `--load-model` to also load whisper for real and transcribe
one phrase.

## Run

Create a desktop shortcut once:

```powershell
powershell -ExecutionPolicy Bypass -File install-shortcut.ps1
```

From then on, double-click **CallCribe** before the call starts.

```
CallCribe.lnk (desktop)  ->  pythonw.exe -m callcribe    no console, for everyday use
run.cmd                  ->  python.exe  -m callcribe    with a console, for diagnostics
```

The shortcut runs `pythonw.exe`, so there is **no console window**. That is
deliberate: a console sitting next to the transcript window is easy to close by
mistake, and closing it kills the process hard. With the shortcut there is one
window, and it shuts down cleanly.

**Use `run.cmd` for the first start** — the model download prints its progress
there, and a silent 3 GB wait is otherwise indistinguishable from a hang. Use
it any time something misbehaves and you want to see why.

Either way, CallCribe runs as two processes: a small supervisor, and the app
itself underneath it. If the app ever dies — even from a native crash inside
the GPU stack that Python cannot catch — the supervisor shows what happened
and saves a report instead of the window silently vanishing. See
[When it crashes](#when-it-crashes).

Both accept flags that preset the window:

| Flag | Values | Sets |
|---|---|---|
| `--lang` | `ru` `en` `es` `auto` | Speech language |
| `--ui-lang` | `en` `ru` | Interface language |
| `--model` | a size name, a Hugging Face repo id, or a folder path | Whisper model |
| `--device` | `auto` `cuda` `cpu` | Where to run (this launch only; the **Device:** dropdown remembers it) |
| `--compute` | `auto` `int8` `int8_float32` `float16` `float32` … | Compute type |

None of them are required — everything is switchable inside the window. They
just supply a different starting value instead of the saved one, and behave
exactly like the dropdowns: they reach the settings file as soon as you change
anything in the window. A bad `--model` path is rejected immediately rather
than after half a minute of loading.

Transcripts are saved to `%USERPROFILE%\call-transcripts\call_YYYYMMDD_HHMMSS.md`.

### First start, step by step

1. The window opens right away and says `Loading the model...`.
2. `faster-whisper` downloads the weights — about 1.6 GB on a CPU machine
   (`large-v3-turbo`), about 3 GB with a GPU (`large-v3`). Once only; after
   that the model comes from the local cache.
3. The status line turns into `ready, listening (...)`, naming the model and
   whether it is on `cuda` or `cpu`.
4. Speak, or start the call. Text appears 1–3 seconds after each phrase ends.

### Fully offline install

If this machine must never reach the network, fetch the model elsewhere and
point CallCribe at the folder:

1. On a machine with internet, download a **CTranslate2** conversion — for
   example [`Systran/faster-whisper-large-v3`](https://huggingface.co/Systran/faster-whisper-large-v3)
   or the smaller [`deepdml/faster-whisper-large-v3-turbo-ct2`](https://huggingface.co/deepdml/faster-whisper-large-v3-turbo-ct2).
   You need `model.bin`, `config.json` and a tokenizer file.
2. Copy the folder across.
3. Pick it with **Browse...** in the **Model:** dropdown, or start with
   `run.cmd --model "D:\models\faster-whisper-large-v3"`.

On a machine that *is* allowed online once, step 1 and 2 collapse into naming
the repository directly: `run.cmd --model Systran/faster-whisper-large-v3`.

The choice is remembered, so this is a one-time step. See
[Choosing a model](#choosing-a-model) for what makes a folder valid.

## Where your choices are stored

Four things you change in the window — interface language, speech language,
model and device — survive a restart. They live in

```
%APPDATA%\CallCribe\settings.json
```

The file is written immediately on each change, not at exit: the app runs for
a whole call and may not reach a clean shutdown, and losing the model choice
to that would be the most annoying way to lose it. The model and the device are
the exception in one direction — they are saved only once the model has
**actually loaded** with them, so a broken pick cannot survive a restart and
turn the next launch into a failure.

A corrupt file breaks nothing: the app says so in the status line and falls
back to defaults. To return to what is written in `config.py`, delete it.

## How it works

```
                     CaptureSupervisor                    watches Windows' device list
                     reopens capture when                 and the capture threads;
                     devices change                       rebuilds both below
    ┌────────────────────────┴───────┐
Microphone                  System audio (loopback, one per output device)
    │                                │
    ▼                                ▼
AudioCapture                    AudioCapture          one thread per source:
  reads WASAPI,                   reads WASAPI,       read, mix to mono,
  resamples to 16 kHz             resamples to 16 kHz resample, timestamp
    │                                │
    ▼                                ▼
VadSegmenter                    VadSegmenter          one thread per source:
  cuts phrases at pauses          cuts phrases        webrtcvad, preroll,
    │                                │                trailing-silence trim
    └────────────────┬───────────────┘
                     ▼
             shared phrase queue
                     ▼
           TranscriberWorker                          one thread per process:
      a single faster-whisper model,                  the queue itself
      hallucination filtering,                        serializes model access
      echo filter (holds Me lines until
      the overlapping Them phrase is done)
                     ▼
        ┌────────────┴────────────┐
        ▼                         ▼
  TranscriptWriter            GUI queue
  writes .md as it goes           ▼
                          TranscriptWindow            main thread:
                          Tkinter, copy               Tkinter requires it
```

| Module | Role |
|---|---|
| [config.py](callcribe/config.py) | Defaults in one dataclass, plus the language and model lists and the per-language prompts |
| [i18n.py](callcribe/i18n.py) | Message catalog: English and Russian interface |
| [settings.py](callcribe/settings.py) | What the user picked — read at start, written on every change |
| [audio.py](callcribe/audio.py) | Device selection and WASAPI capture |
| [capture.py](callcribe/capture.py) | Keeps capture open on the devices that exist *now*, across unplugs and switches |
| [endpoints.py](callcribe/endpoints.py) | Live list of Windows audio devices (MMDevice API), to notice that it changed |
| [diagnostics.py](callcribe/diagnostics.py) | Log file, crash capture, what the app was doing when it died |
| [supervisor.py](callcribe/supervisor.py) | Parent process: starts the app, turns a crash into a dialog and a report |
| [resample.py](callcribe/resample.py) | Streaming anti-aliased resampling to 16 kHz |
| [vad.py](callcribe/vad.py) | Cutting the stream into phrases at pauses |
| [asr.py](callcribe/asr.py) | Loading whisper, transcription, CPU fallback |
| [filters.py](callcribe/filters.py) | Hallucination filtering |
| [echo.py](callcribe/echo.py) | Removing speaker echo from `Me` lines, by text and timing |
| [transcript.py](callcribe/transcript.py) | Writing the `.md`, during and at the end |
| [ui.py](callcribe/ui.py) | The live text window |
| [app.py](callcribe/app.py) | Wiring and the main loop |

> **A note for contributors:** the interface and this documentation are
> bilingual, but the comments and docstrings inside the code are in Russian.
> They carry a lot of the reasoning — measurements, why a threshold is what it
> is, which failure a guard is for — so they are worth running through a
> translator rather than skipping.

## Configuration

Everything lives in [config.py](callcribe/config.py).

Four of the values — `ui_language`, `language`, `whisper_model` and
`whisper_device` — are **first-launch** defaults only. After that whatever you picked in the window
wins, from `settings.json` (see [Where your choices are stored](#where-your-choices-are-stored)).

| Setting | Default | Why change it |
|---|---|---|
| `whisper_device` | `auto` | First-launch device; the **Device:** dropdown changes it live and remembers it. `auto` takes the GPU when there is one and falls back to the CPU by itself |
| `whisper_model` | `large-v3` | First-launch model: a size name, a Hugging Face repo id, or a folder path. Changed live in the window, see [Choosing a model](#choosing-a-model) |
| `cpu_fallback_model` | `large-v3-turbo` | What to use **at startup** when there is no usable GPU. On the CPU everything is dominated by a fixed per-call cost — `large-v3` ~3.1 s, turbo ~2.6 s, with a six times smaller slope. On the 2–5 s phrases a conversation is made of, `large-v3` falls behind real time and turbo keeps up. This substitution never applies to a model you picked in the window — that one loads as asked |
| `ui_language` | `en` | First-launch interface language: `en` or `ru`. Unrelated to the speech language |
| `language` | `ru` | First-launch **speech** language — switchable live, see [Choosing a language](#choosing-a-language). `None` means auto-detect. **Change this if you do not transcribe Russian**, or just pick another one in the window |
| `restrict_auto_language` | `True` | In Auto mode, replace an off-list detected language with the nearest one on the list. Turn it off only if your calls contain something other than Russian, English and Spanish |
| `prompts` | a term list per language | The only terminology hint in v1. Keep your actual stack here — measured, it is the single most effective accuracy lever. The shipped lists are ASP.NET / EF Core terms; **replace them with yours**. Whisper silently truncates the prompt at 223 tokens, and `selftest` warns if you cross it |
| `vad_aggressiveness` | `2` (0–3) | Higher: fewer false triggers on noise, more risk of clipping quiet speech |
| `end_silence_ms` | `600` | How much silence ends a phrase |
| `packet_gap_end_ms` | `1000` | How long the sound may be missing altogether — not silent, absent — before an open phrase is closed. System audio delivers no packets at all while nothing plays, so when the other side cuts out mid-sentence (the meeting app freezes) there is no silence to end the phrase on. Without this it stayed open until the sound returned: untranscribed, and holding your lines in the [echo filter](#speaker-echo). Keep it well above `read_ms` (100): packets normally arrive every 100 ms, with some jitter; below 500 the app warns at startup |
| `soft_utterance_ms` | `8000` | How long a monologue must run before the segmenter starts looking for a pause to cut at. Lower: text appears more often, phrases fragment more |
| `max_utterance_ms` | `20000` | Hard cap. Never set above 30000 — whisper's window is exactly 30 s |
| `beam_size` | `5` | **Do not lower it.** Measured 30% WER at `beam_size=1` against 5.9%: the model does not degrade gracefully, it drops 20–30 second stretches whole |
| `show_speaker_labels` | `False` | `Me` / `Them` labels (or `Я` / `Собеседник`, following the interface language). Free — the two sources are genuinely separate channels |
| `output_dir` | `~/call-transcripts` | Where the `.md` files go |
| `echo_filter` | `True` | Removes speaker echo from your `Me` lines, see [Speaker echo](#speaker-echo). Set it to `False` to turn the filter off |

### Echo filter thresholds

Used only while `echo_filter` is `True`. They were derived from synthetic tests
and **have not been checked on real calls** — treat them as a starting point.

| Setting | Default | What it does |
|---|---|---|
| `echo_interval_slack_s` | `0.5` | How far apart in time a `Me` line and a `Them` line may be and still be the same phrase: output and microphone latencies differ, and the VAD cuts the quieter echo in slightly different places. Raise it if echo from speakers with a long output delay (Bluetooth) slips through |
| `echo_word_slack_s` | `1.5` | Timing tolerance for a single word. Times of words inside a line are only estimated (by their share of the characters), hence generous; for lines longer than 10 s it grows to 15% of the line's length. It must stay shorter than the pause before you repeat what you just heard — that is what separates an echo from a repeat. Higher: your word-for-word repeats start being removed. Lower: echo in long lines slips through |
| `echo_min_run` | `3` | How many words in a row make a piece of a line echo. Lower, and common word pairs ("the fix", "да, конечно") start eating your own speech |
| `echo_min_extra_run` | `2` | The same for further pieces of a line in which echo has already been found: when you talk over each other, the echo breaks into fragments |
| `echo_short_overlap` | `0.5` | An echo shorter than `echo_min_run` ("Okay, thanks.") counts only as a whole line or a whole sentence, and only if it overlaps the original in time by at least this share of the shorter of the two |
| `echo_hold_s` | `2.0` | How long a `Me` line is held when it is unknown how far the other side has been transcribed. In the app this is known, and `echo_max_hold_s` applies instead |
| `echo_max_hold_s` | `30.0` | Safety limit on holding a `Me` line in the app. Normally a line waits exactly until the overlapping `Them` phrase is transcribed, and not at all when they are silent |
| `echo_history_s` | `30.0` | How long `Them` lines are remembered for comparison |

## Choosing a language

The **Speech:** dropdown holds **Русский · English · Español · Auto**. It
switches during a call: the language is re-read for every phrase, so a change
takes effect on the very next one, including phrases already queued.

Language names are written in their own language and do not follow the
interface language — people scan a language list for a familiar shape, and
"Spanish" does not help with that. Only "Auto" is translated; it is a mode,
not a language.

Switching the language also switches the terminology hint: a list of Russian
words fed to English speech drags the output back into Russian, so `prompts`
holds a separate one per language.

**Auto is a second-class mode, and here is why.** Whisper detects the language
per phrase, not per call. On a one-to-two-second remark it will happily pick
Welsh or Korean out of its hundred languages — and then it *translates*
instead of transcribing. So:

- the set of expected languages is known, which makes the miss obvious: if the
  detector names something off-list, the most probable on-list language is used
  instead (`restrict_auto_language`). This is cheap — faster-whisper detects
  the language **before** it starts decoding, so the wrong pass is cancelled
  before it computes anything;
- the first time this happens the app says so in the status line — a hint that
  you should pick the call's language explicitly;
- when you know the language, an explicit pick always beats Auto. English
  technical terms inside Russian speech are recognized fine with "Русский".

Auto is for calls where you genuinely do not know what language will be
spoken, or where it changes partway through.

## Interface language

The **Interface:** dropdown holds **English · Русский**, English by default.
It is a completely separate setting from the speech language.

It switches live, with no restart — labels, buttons, status and messages are
all redrawn immediately.

The saved transcript is the interesting case. Speaker labels in it (`**Me**` /
`**Я**`) are stored as a channel marker rather than as text, and the file is
rebuilt whole on a clean close. So even if you switched language mid-call, the
resulting file comes out in one language — the one selected at the end.

Messages live in [i18n.py](callcribe/i18n.py) as a single key -> {en, ru}
dictionary. `selftest` checks that every key has both languages, that
placeholders (`{model}`, `{error}`) match across translations, and that the set
of keys in the catalog is exactly the set used in the code — catching both a
typo in a call and a forgotten translation.

Adding a third language is mechanical: add the code to `UI_LANGUAGES` and a
third value to each key in `MESSAGES`. `selftest` will list whatever you missed.

## Choosing a model

The **Model:** dropdown holds the names `faster-whisper` downloads itself,
plus **Browse...** for a model folder on disk.

```
tiny · base · small · medium · large-v2 · large-v3 · large-v3-turbo · distil-large-v3
```

A **Hugging Face repo id** works too, anywhere a model name is accepted —
`--model deepdml/faster-whisper-large-v3-turbo-ct2` downloads that specific
conversion into the same cache. Repo ids are remembered like browsed folders
and show up in the dropdown next time, listed by their last part, with the
organization added if two of them collide. Anything else containing a slash is
treated as a path, so an existing folder named `org/model` stays a folder.

Not any folder will do: it must be a model **converted to CTranslate2**, not
the original OpenAI `.pt`. The app checks the folder before loading and
requires `model.bin`, `config.json` and a tokenizer (`tokenizer.json`, or
`vocabulary.txt` / `vocabulary.json`). The tokenizer matters on its own:
without it `faster-whisper` silently goes to Hugging Face for one, and in an
offline app that is not an error, it is a hang. A ready example sits in the
cache already: `%USERPROFILE%\.cache\huggingface\hub\models--*\snapshots\*`.

Browsed folders are remembered — the last eight — and appear in the list next
time. The list shows the folder name rather than the full path, which would be
wider than the window; if two names collide, the parent folder disambiguates.

Switching models is not an assignment but tens of seconds of work, and the
**transcription thread** does it, not the window: a CTranslate2 model belongs
to the thread that created it, and touching it from outside crashes the process
(`0xC0000409`). The window files a request, the thread picks it up between
phrases. Hence the behavior:

- the current phrase finishes on the old model, the next one runs on the new;
- while it loads, the status line says `Loading ...` — otherwise tens of
  seconds of silence would look like a hang;
- the old model is released **before** the new one loads. Two `large-v3` at
  once is 3 GB extra, and on a mid-range card the switch simply would not fit;
- if the new one fails to load, the old one comes back and the call keeps
  being transcribed. That choice is not written to settings — otherwise the
  failure would survive a restart.

### Device: GPU or CPU

The **Device:** dropdown holds **Auto · GPU (CUDA) · CPU**. Changing it reloads
the current model on the new device, through the same path as a model switch:
the old one is released first, and if the new device fails, the model comes
back on the previous one and the call keeps being transcribed. The choice is
saved only after the model actually loads.

Pick **CPU** on a small or shared graphics card. A 4 GB card with a browser
open often lacks the free memory, and older cards (GTX 10xx) cannot run the
fastest compute type at all. The compute type follows the device on its own
(`float16` where the card supports it, `int8` variants elsewhere). The status
line always shows where the model really runs, e.g. `large-v3-turbo · cpu/int8`.

## What is done about hallucinations

Whisper was trained on YouTube subtitles and, given silence, confidently emits
pieces of that corpus: "Продолжение следует...", "Субтитры сделал DimaTorzok",
`Thanks for watching`, `Suscríbete al canal`. The clichés differ per language,
so the list covers all three. With two channels permanently open this is the
main source of garbage, so filtering happens in three layers:

1. **webrtcvad** — a segment never reaches the model at all if there is no
   speech in it.
2. **Thresholds inside faster-whisper** — `vad_filter`, `no_speech_threshold`,
   `log_prob_threshold`, `compression_ratio_threshold`, plus trimming trailing
   silence from the segment (a long silent tail provokes invention more than
   anything else).
3. **[filters.py](callcribe/filters.py)** — an explicit list of subtitle
   clichés and a decoder-loop detector. Looping comes in two sizes: by word
   ("да да да да да...") and by whole sentence, where whisper repeats a phrase
   verbatim two or three times. The `compression_ratio` threshold does not
   catch the second — measured 1.6 at two repeats and 2.4 at three against a
   threshold of 2.6 — so repeated runs are searched for explicitly. How many
   rounds are needed depends on the run's length: a short one people genuinely
   repeat ("one, two, three, one, two, three" is a real transcript line), so
   that needs four rounds, while a whole sentence twice verbatim is cut
   immediately. Across 896 lines of saved transcripts this rule did not touch
   a single genuine line.

If a cliché that is not on the list turns up in your transcript, add it to
`_EXACT_RAW` or `_MARKERS_RAW`. Keep markers (substrings) long: `subtítulo`
alone would also cut a real conversation about localization, whereas
`subtítulos realizados por` only catches the cliché.

## Speaker echo

Without headphones, the other side's voice comes out of the speakers and into
your microphone as well. Both channels are transcribed, so each of their
phrases would appear twice: once as `Them` and once as `Me`. The echo filter
([echo.py](callcribe/echo.py)) removes those repeats. **It is on by default.**

It works on the transcribed text, not on the sound. A piece of a `Me` line is
treated as echo when its words match a `Them` line **and** were spoken at the
same time. The timing condition is what tells an echo from you repeating their
words back: a repeat comes after the original, an echo comes with it.

| `Me` line as transcribed | `Them` line | What is kept |
|---|---|---|
| `Did you push the fix to staging?` | `Did you push the fix to staging?` | nothing, the line is dropped |
| `Did you push the fix to staging? Yes, an hour ago.` | the same question | `Yes, an hour ago.` |
| `Did you push the fix? No.` | `Did you push the fix?` | `No.` |
| `So the migration failed, wait, really? Because the connection string was wrong.` | `So the migration failed because the connection string was wrong.` | `Wait, really?` |
| `Thursday at three.`, a second after they finished | `Thursday at three?` | everything: a repeat, not an echo |

The second row is the most common case, and the reason the filter cuts pieces
out of lines instead of only dropping whole lines: if you answer right after
they finish, the microphone's segmenter sees no pause, and the echo and your
answer arrive as a single phrase.

The rules, briefly:

- Whisper transcribes the same sound slightly differently each time, so the
  comparison tolerates case, punctuation, word endings, `we'll` / `we will`
  and `3` / `three`.
- A piece counts as echo from `echo_min_run` (3) words in a row. A shorter
  echo ("Okay, thanks.", "Готово?") is removed only as a whole line or a
  whole sentence that overlaps the original in time.
- Where your text starts a new sentence and theirs does not, the echo ends
  there. In `Ты посмотрел логи? Да.` against `Ты посмотрел логи, да?` your
  answer `Да.` is kept, even though their question ends with the same word.
- Whatever remains after the echo is yours and is kept however short it is:
  `No.`, `Да.`, `Ok.`, `Thank you.`. The [hallucination
  filter](#what-is-done-about-hallucinations) is not applied to it.
- When in doubt, the text is kept. A stray word of echo left in the transcript
  is tolerable; your own words going missing is not.

**Your lines may wait.** Both channels share one transcription queue, so the
echo can be transcribed before the original. A `Me` line is therefore held
until everything the other side said at the same time has been transcribed.
The app knows where their phrase is: still being recorded, waiting in the
queue, or done. When they are silent, your lines appear without delay. When
you talk over each other, your line waits for their phrase, which on the CPU
can take a few seconds. If their sound cuts out mid-sentence — the meeting app
freezes — their phrase is closed after `packet_gap_end_ms` (1 s) without
audio, transcribed as it is, and your lines are released. `echo_max_hold_s`
(30 s) is only a safety limit. A held line is shown *when it is released*,
which affects the order in the window but not in the file, see
[Limitations](#limitations).

**On exit** held lines are decided and written before the file is finalized,
even if transcription does not finish within its 30-second shutdown budget.

**Status: the thresholds have not been checked on real calls.** They were
derived from synthetic tests in `selftest.py`: text with realistic timing, plus
phrase boundaries from the real segmenter on simulated room echo. Expect some
echo to slip through now and then, and — less often — a word of yours to be
removed when it coincides with theirs in both wording and time. When the app
exits, the log (`%LOCALAPPDATA%\CallCribe\logs\callcribe.log`) records how
many lines it touched: `echo filter: N line(s) dropped, M trimmed`.

**Turning it off.** In [config.py](callcribe/config.py) change

```python
    echo_filter: bool = True
```

to `False` and restart. Both copies of every echoed phrase come back; set
`show_speaker_labels = True` to tell them apart. Worth doing if you always use
headphones — the filter then has nothing to remove but still holds your lines
while the other side is talking — or if you notice your own words going
missing. In the second case a note of the phrase helps: real examples are what
the thresholds need.

## Long speech and performance

Measured on an RTX 4070 Ti, `large-v3`/`float16`/`beam=5`, live Russian speech:

| Fragment length | Transcription time | RTF |
|---|---|---|
| 1 s | 0.17 s | 0.17 |
| 5 s | 0.34 s | 0.07 |
| 20 s | 0.88 s | 0.04 |
| 45 s | 1.88 s | 0.04 |

That is **a fixed ~0.17 s per call plus ~0.034 s per second of audio**. The
fixed part is the encoder: whisper always works on a 30-second window and pads
the input with silence, so a one-second remark costs nearly as much as a
twenty-second one.

Two consequences:

- **A 25x speed margin.** The latency bottleneck is not computation but
  `end_silence_ms` (0.6 s waiting for the phrase to end) plus the time to a cut
  in a long monologue. A faster model or more VRAM does not change that.
- **Cutting long speech up helps accuracy too.** WER against a reference
  (102 s of Russian technical speech, 170 words): the whole file at once 5.9%,
  cut into phrases 4.1%. With `condition_on_previous_text=False` short pieces
  do not drag an error along, and each gets the `initial_prompt` terms afresh.

What mattered in that measurement and what did not:

| Change | WER | Verdict |
|---|---|---|
| phrase segmentation instead of the whole file | 5.9% -> 4.1% | clearly helps |
| `initial_prompt` with terms off -> on | 7.1% -> 5.9% | the most accessible lever |
| `beam_size` 5 -> 1 | 5.9% -> **30.0%** | never do this |
| `beam_size` 5 -> 10 | 5.9% -> 5.9% | pointless |
| `large-v3` -> `large-v3-turbo` (segmented) | 4.1% -> 4.1% | a tie on this passage, three times faster |

The collapse at `beam_size=1` is not graceful degradation: the model loses
20–30 second stretches whole.

Given a 25x speed margin, it follows that changing the model or adding VRAM is
pointless. The one lever that actually moves accuracy is keeping the stack you
really talk about in `initial_prompt`.

What happens to a monologue longer than 30 seconds:

1. It never reaches whisper in that form. `end_silence_ms` ends a phrase at any
   pause of 0.6 s — in live speech, roughly every 12 seconds.
2. If someone talks without such pauses, after `soft_utterance_ms` (8 s) the
   segmenter finds the **quietest moment** in the buffer and cuts through its
   middle, so the seam falls between words rather than inside one.
3. If there are no pauses at all (reading a list aloud), `max_utterance_ms`
   (20 s) applies a hard cut with a 200 ms overlap so the word at the seam is
   not lost.

**Memory will not run away.** A phrase buffer is bounded by
`max_utterance_ms` by construction: 20 s at 16 kHz float32 is 1.28 MB, no
matter how long someone talks. Capture, segmentation and transcription live in
different threads, so the system keeps listening while it computes the previous
chunk. The only thing that can grow without bound is the phrase queue, if
transcription turns out slower than real time — a 25x margin on the GPU, and on
the CPU the app warns in the status line.

## Limitations

- **1–3 second latency** after a phrase ends. Whisper is architecturally not
  streaming: segmentation follows pauses, not words. Word-by-word subtitles
  need a fundamentally different model (NVIDIA Parakeet with cache-aware
  streaming, for instance).
- **Speaker echo is filtered by text, and the filter is not tuned on real
  calls.** Over speakers the other party's voice also reaches your microphone.
  The [echo filter](#speaker-echo), on by default, removes the resulting
  repeats from your `Me` lines, but its thresholds come from synthetic tests
  only: some echo may still get through, and occasionally a word of yours that
  matches theirs at the same moment (both saying "yes" at once) may be removed.
  There is no acoustic echo cancellation — the echo is still transcribed, which
  costs CPU time, and only then removed. Headphones remain the reliable
  option. To turn the filter off, set `echo_filter` to `False` in
  [config.py](callcribe/config.py).
- **In the window, a `Me` line can appear after a later `Them` line.** The
  window shows lines in the order they are released, not sorted. With the
  echo filter on, a `Me` line is held until the overlapping `Them` phrase is
  transcribed, so it can land below a line of theirs that started later. The
  timestamp in front of each line is its real start time. **The saved file has
  the correct order:** on a clean close it is re-sorted by start time (during
  the call the `.md` is in arrival order too). When echo is cut from the start
  of a line, its timestamp moves to the estimated start of your own words.
- **Every audio output is captured**, and everything they play, not just the
  call: music, a browser video, notifications all land in the transcript. Each
  output gets its own capture thread — speakers, a second headset, a monitor
  over HDMI — so nothing you can hear is missed. That is what the **Pause**
  button is for. Two consequences worth knowing: each extra output adds load
  to the single transcription thread, so on a CPU-only machine several active
  outputs can make it fall behind (the status line says so, and a lighter
  model fixes it); and if two of your outputs carry the *same* sound — a
  virtual cable mirroring the speakers, say — that audio is transcribed once
  per output. Only the default output is required; any other that fails to
  open is reported as a warning and skipped.
- **No diarization.** In a group call the entire far side is one `Them`
  channel, with no separation into individual participants. Multiple outputs
  share that one label too: the transcript stays two-sided no matter how many
  devices are being listened to. The window's bottom line names them all.
- **One language per phrase.** The dropdown switches recognition as a whole; a
  phrase where someone switches from Russian to English mid-sentence is parsed
  as monolingual. Auto does not help — it detects per phrase, not per part.
- **Bluetooth headsets in hands-free mode (HFP)** drop the input sample rate to
  8 kHz; recognition of the other party will noticeably suffer.
- **Exclusive-mode output devices.** If an application has grabbed the output
  exclusively, loopback will not work — the app shows a clear error at startup.
- **Device changes cost a second or two.** When Windows' device list changes
  mid-call — a Bluetooth headset reconnects or switches to hands-free, the call
  app moves to another output — CallCribe reopens capture on what exists now.
  It waits for the list to settle first (about 1.5 s), so a word or two spoken
  exactly during the switch can be lost; everything before and after is kept.
- **The microphone is optional**: without one the app starts anyway and records
  only the other side, with a warning.
- **Clipboard and closing the window.** Tk loses ownership of the clipboard on
  exit, so paste what "Copy all" gave you before closing the window. The saved
  file is unaffected — it is written independently.
- **Close the transcript window, not the console.** The console next to it is
  the log. Closing that one kills the process hard (CTranslate2 carries an
  Intel runtime with its own console-close handler) and the file is not
  re-sorted by time. The lines are on disk regardless — they are written as
  they arrive — except `Me` lines the echo filter is still holding at that
  moment, which are lost.

## Saving

Lines are written to the `.md` **as they are transcribed**, not at the end: a
crash or a kill should not eat a forty-minute call. On a clean window close the
file is rewritten, sorted by phrase start time — two independent channels
arrive interleaved. The window is never re-sorted: it shows lines as they are
released, and with the echo filter on a `Me` line can appear after a later
`Them` line (see [Limitations](#limitations)). The saved file is the one with
the correct order.

## When it crashes

CallCribe should not disappear without a word. What happens instead:

- **Errors it survives** — a phrase that fails, a device that will not open, a
  model that will not load — appear in the status line, or in a dialog when
  they stop transcription. Transcription carries on wherever it can.
- **Crashes it cannot survive** (a native fault inside the GPU driver or
  CTranslate2) end in a dialog from the supervisor process. It says what the
  app was doing, where the transcript so far is saved, and where the report
  is. If the crash happened on the graphics card, it offers **Start on the
  CPU**, which switches the device setting and restarts.

Everything is written down, whichever way the app is launched:

```
%LOCALAPPDATA%\CallCribe\logs\callcribe.log          running log, rotated at 2 MB
%LOCALAPPDATA%\CallCribe\logs\crash-YYYYMMDD-HHMMSS.txt   one per crash
```

A crash report holds the exit code and its meaning, the phase the app was in
(model, device and compute type included), the stack of every thread at the
moment of a native fault, your `settings.json`, the machine (CPU, RAM, GPU and
driver) and the last 300 log lines. **When reporting a problem, send that
file.** It contains no audio and no transcript text — only paths.

## Troubleshooting

**`setup.ps1` will not run: "running scripts is disabled on this system".**
That is PowerShell's default execution policy. The command in
[Install](#install) already works around it with `-ExecutionPolicy Bypass`,
which applies to that one invocation and changes nothing permanently.

**"No Python 3.10 or newer found", but Python is installed.** Most likely
`python` is the Microsoft Store stub, which does nothing but open the Store.
Install from [python.org](https://www.python.org/downloads/windows/) with
"Add python.exe to PATH" ticked, or check `py --list`.

**"Loopback device not found" at startup.** WASAPI loopback attaches to the
*current default output device*. Play something to confirm you know which
device that is, and check Windows Settings → System → Sound. If an application
holds the output in exclusive mode, release it and restart CallCribe.

**"CUDA compute libraries are missing (cublas64_12.dll, ...)".** You have an
NVIDIA GPU and its driver, but not the CUDA wheels — most often from installing
`requirements.txt` instead of `requirements-gpu.txt` on a GPU machine. The
driver alone is enough for the GPU to be *visible* but not to compute on, so
CallCribe checks for the compute libraries up front and transcribes on the CPU
instead. Nothing is broken; the card is just idle. To use it:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
```

`selftest.py` reports this too, under **CUDA**.

**The window says it is falling behind, and the queue keeps growing.** You are
on the CPU with too heavy a model. Pick `large-v3-turbo` or smaller in the
**Model:** dropdown. From a cold start the app already does this for you; it
does not second-guess a model you chose yourself.

**Text appears doubled, two nearly identical lines.** Speaker echo through
speakers. Set `show_speaker_labels = True` in `config.py` to confirm — you will
see `Me` and `Them` rather than one line twice. The [echo
filter](#speaker-echo) should remove such lines; check that `echo_filter` is
`True`. If a doubled line still gets through, your microphone's copy was most
likely transcribed too differently to match, or arrived too late — speakers
with a long output delay, such as Bluetooth ones, can need a larger
`echo_interval_slack_s`. Headphones remove the problem at the source.

**Some of my own words are missing.** The echo filter took them for echo. That
only happens when your words match what the other side said at the same
moment. Set `echo_filter = False` in `config.py` to rule it out, and if you can,
note the phrase: the thresholds have not been tuned on real calls, and real
examples are what is needed to tune them.

**My line appears below a later line of theirs.** Expected with the echo
filter on: your line waited for their overlapping phrase to be transcribed.
The timestamps are right, and the saved file is sorted by them on close. See
[Limitations](#limitations).

**It transcribes music and browser videos.** Loopback takes everything the
system plays. Use **Pause**.

**Nothing at all appears, no errors.** Read
`%LOCALAPPDATA%\CallCribe\logs\callcribe.log`, or run `run.cmd` instead of the
shortcut and read the console; then `selftest.py`, which will tell you whether
the devices were found and where the model landed.

**One side stopped being transcribed mid-call, and a restart fixed it.** The
audio device under it changed — typically a Bluetooth headset reconnecting or
switching profile when the call app opened its microphone. CallCribe now
notices and reopens capture by itself: the status line says *Audio devices
changed — listening again* and the bottom line lists what is being heard. If
it happens and that message never shows, send the log: it records every
device change and every reconnection.

**"CallCribe stopped unexpectedly" while loading the model on the graphics
card.** The exit code is usually `0xC0000005`, an access violation inside the
CUDA stack — a native crash, which Python cannot catch. Click **Start on the
CPU** in that dialog. Two causes, both on the GPU side:

- **The card cannot do `float16`.** CTranslate2 needs compute capability 7.0,
  and Pascal cards (GTX 10xx) are 6.1. CallCribe asks CTranslate2 what the
  device supports and picks the best available, so this should not happen by
  itself — but if you forced the type with `--compute float16`, drop the flag.
- **Not enough free VRAM.** Check `nvidia-smi`: a 4 GB card with a browser and
  a few Electron apps open can have under 1.5 GB free, while `large-v3-turbo`
  needs about 1.6 GB at `float16`. Close things, or use `--compute int8_float32`
  to roughly halve the weights.

`--device cpu` sidesteps the GPU entirely and is a perfectly good answer on a
small or busy card — `large-v3-turbo` is chosen for CPU precisely because it
keeps pace with a conversation there.

## Running the checks on Linux (no audio, no GPU)

The app itself (`python -m callcribe`) is Windows-only, but `selftest.py` is
not. It pushes synthetic audio through the resampler and the VAD, exercises the
hallucination filter, the echo filter, the message catalog, settings and
model switching, and drives the recognition thread with a stub in place of
`faster-whisper`. It needs
no sound device, no GPU and no network. It was run on Ubuntu 24.04 with
Python 3.12 and 3.13; 3.12 is the recommended version.

Minimal install, which is enough for the self-test:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install numpy webrtcvad-wheels soxr
python selftest.py
```

Full install (adds `faster-whisper`; `requirements.txt` installs
`PyAudioWPatch` on Windows only):

```bash
pip install -r requirements.txt
python selftest.py
```

What is skipped, with a warning rather than a failure:

- audio capture, in the **Audio devices** and **Two sources at once** sections:
  it uses WASAPI loopback, which exists only on Windows;
- real process crashes: they are checked on Windows only;
- the Tkinter window check, when Tkinter or a display is missing;
- CUDA, when there is no NVIDIA GPU;
- loading a real model: `--load-model` downloads one and needs the network, so
  do not pass it offline.

Known issue: with the full install on a machine that has no CUDA GPU, one check
in the device-selection section ("with the libraries in place, `auto` picks the
GPU") currently fails, because it asks the real CTranslate2 which compute types
the GPU supports. The minimal install does not hit it.

## Roadmap (v2+)

- Term normalization with a small local LLM (LM Studio / `llama-server`) as
  post-processing on the saved file, leaving live latency untouched.
- `show_speaker_labels=True` with visual styling (different colors for `Me`
  and `Them`).
- Replacing pause-based segmentation with a streaming model for word-by-word
  subtitles.
- An "Export" button with a format choice (`.txt`, `.docx`).
- Tuning the echo filter's thresholds on recordings of real calls.
- Acoustic echo cancellation (on the sound, before transcription), so the echo
  is not transcribed at all — today it costs CPU time before the filter drops
  it.
- More interface languages.

## License

MIT — see [LICENSE](LICENSE).
