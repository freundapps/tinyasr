//! tinyasr-cli — ПРОГРАММА, КОТОРОЙ У АПСТРИМА НЕТ.
//!
//! `dkaraush/tinyasr` отдаёт библиотеку (`rlib`/`staticlib`/`cdylib`), а не исполняемый файл,
//! поэтому «поставить движок» на ПК без этой обёртки нечего. Обёртка тонкая: разобрать
//! аргументы, прочитать веса (в том числе `.tzf.gz`), прочитать WAV, позвать `tinyasr`.
//!
//! ДВА РЕЖИМА — ОДИН ПРОТОКОЛ КАПСУЛЫ `audio` (`go/internal/handlers`):
//!   * файл  — `tinyasr-cli <model> --vad <onnx> [--lang ru] <file.wav>` → ОДНА строка JSON;
//!   * поток — `tinyasr-cli <model> --stream --vad <onnx>`: float32 LE 16 кГц в stdin, на каждое
//!             обновление строка `{"committed":"…","tentative":"…"}`, где `committed` —
//!             НАКОПИТЕЛЬНЫЙ текст. Ровно это уже читает `audio_stream_session.go`, поэтому второго
//!             протокола не заводится: движок подключается данными, а не правкой Go.
//!
//! ЯЗЫК. `--lang ru` фиксирует один; `--lang ru,en` разрешает несколько (движок прогоняет каждый
//! полный контекст и берёт самый уверенный); пусто/`auto` — все языки пакета, то есть
//! автоопределение ВНУТРИ пакета. Отдельного языкового детектора (tinylid) здесь нет: библиотека
//! умеет это сама, и второй ответ на «какой язык» разошёлся бы с первым.
//!
//! ЛИЦЕНЗИЯ. Крейт линкует tinyasr (GPL-3.0-or-later), значит сам распространяется под
//! GPL-3.0-or-later. Исходник публикуется в форке `freundapps/tinyasr` (каталог `cli/`), поэтому
//! требование «бинарь и соответствующий исходник в одном месте» выполнено.

use std::env;
use std::fs;
use std::io::{self, Read, Write};
use std::process::ExitCode;

use flate2::read::GzDecoder;
use tinyasr::{Models, Options, Session, Transcription, Word};

const SAMPLE_RATE: u32 = 16_000;
/// Сколько байт PCM читается из stdin за один раз. Кратно 4 (float32) — см. `run_stream`.
const STDIN_CHUNK: usize = 64 * 1024;

struct Args {
    model: String,
    vad: String,
    para: Option<String>,
    /// Коды языков; пусто — все языки пакета (авто).
    langs: Vec<String>,
    beam: usize,
    threads: usize,
    stream: bool,
    wav: Option<String>,
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(Some(args)) => args,
        Ok(None) => return ExitCode::SUCCESS, // --version / --help уже напечатали ответ
        Err(why) => {
            eprintln!("{why}");
            return ExitCode::from(2);
        }
    };
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            // ОТКАЗ ЧИТАЕТСЯ ЧЕЛОВЕКОМ И КАПСУЛОЙ: `audioEngineReason` берёт последнюю непустую
            // строку stderr, поэтому причина обязана быть здесь, а не в коде возврата.
            eprintln!("{why}");
            ExitCode::from(2)
        }
    }
}

fn parse_args() -> Result<Option<Args>, String> {
    let mut a = Args {
        model: String::new(),
        vad: String::new(),
        para: None,
        langs: Vec::new(),
        beam: 0,
        threads: 0,
        stream: false,
        wav: None,
    };
    let mut positional: Vec<String> = Vec::new();
    let mut it = env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut take = |name: &str| -> Result<String, String> {
            it.next().ok_or_else(|| format!("{name} needs a value"))
        };
        match arg.as_str() {
            "--version" | "-V" => {
                println!(
                    "tinyasr-cli {} (library v{})",
                    env!("CARGO_PKG_VERSION"),
                    tinyasr::version()
                );
                return Ok(None);
            }
            "--help" | "-h" => {
                println!(
                    "tinyasr-cli <model.tzf[.gz]> --vad <silero_vad.onnx> [--lang ru[,en]] [--beam N] \
                     [--threads N] [--para tinypar.tpar] <file.wav>\n\
                     tinyasr-cli <model.tzf[.gz]> --stream --vad <silero_vad.onnx> [--lang …]   (float32 LE in)"
                );
                return Ok(None);
            }
            "--model" => a.model = take("--model")?,
            "--vad" => a.vad = take("--vad")?,
            "--para" => a.para = Some(take("--para")?),
            "--lang" | "--language" => {
                let raw = take("--lang")?;
                a.langs = split_langs(&raw);
            }
            "--beam" => {
                a.beam = take("--beam")?
                    .parse()
                    .map_err(|_| "--beam is a number".to_string())?
            }
            "--threads" => {
                a.threads = take("--threads")?
                    .parse()
                    .map_err(|_| "--threads is a number".to_string())?
            }
            "--stream" => a.stream = true,
            flag if flag.starts_with('-') => return Err(format!("unknown flag: {flag}")),
            other => positional.push(other.to_string()),
        }
    }
    // ПОЗИЦИОННЫЕ — МОДЕЛЬ И ЗВУК. Порядок важен: капсула `audio` кладёт путь модели ПЕРВЫМ
    // аргументом (`exec.Command(bin, append([]string{modelPath}, args...)...)`), поэтому первым
    // разбирается модель, а не файл.
    if a.model.is_empty() {
        if positional.is_empty() {
            return Err("no model: pass <model.tzf[.gz]> or --model".to_string());
        }
        a.model = positional.remove(0);
    }
    if !positional.is_empty() {
        a.wav = Some(positional.remove(0));
    }
    if a.vad.is_empty() {
        return Err("no VAD: tinyasr_load needs silero_vad.onnx (--vad)".to_string());
    }
    if !a.stream && a.wav.is_none() {
        return Err("nothing to recognize: pass a .wav or --stream".to_string());
    }
    Ok(Some(a))
}

/// `ru`, `ru,en`, `auto` (или пусто) → список разрешённых языков.
fn split_langs(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
        .collect()
}

fn run(a: &Args) -> Result<(), String> {
    let asr = read_weights(&a.model)?;
    let vad = read_weights(&a.vad)?;
    let para = match &a.para {
        Some(path) => Some(read_weights(path)?),
        None => None,
    };

    let mut models = Models::load(tinyasr::Files { asr: &asr, vad: &vad })
        .map_err(|why| format!("tinyasr не загрузил модель: {why}"))?;
    if let Some(para) = &para {
        models
            .set_para(Some(para))
            .map_err(|why| format!("tinypar не загрузился: {why}"))?;
    }
    let threads = if a.threads > 0 {
        a.threads
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 8)
    };
    models.set_threads(threads);

    // КОДЫ ЯЗЫКОВ — ИЗ МОДЕЛИ, А НЕ ИЗ ДОКУМЕНТАЦИИ: если человек назвал язык, которого в пакете
    // нет, это отказ с перечнем, а не тихое «все языки» (иначе он думает, что выбрал).
    let available = models.langs();
    let langs: Vec<&str> = a.langs.iter().map(|s| s.as_str()).collect();
    if !langs.is_empty() {
        for want in &langs {
            if !available.iter().any(|have| have.eq_ignore_ascii_case(want)) {
                return Err(format!(
                    "языка '{want}' нет в пакете {}; есть: {}",
                    a.model,
                    available.join(", ")
                ));
            }
        }
    }

    if a.stream {
        run_stream(&models, &langs, a.beam)
    } else {
        run_file(
            &models,
            &langs,
            a.beam,
            a.wav.as_deref().unwrap_or_default(),
        )
    }
}

/// Веса читаются ЦЕЛИКОМ в память: `tinyasr_load` копирует их себе и дальше держит только своё.
/// `.gz` распаковывается на лету — второй файл на диске не нужен (33 МБ вместо 45 на язык).
fn read_weights(path: &str) -> Result<Vec<u8>, String> {
    let raw = fs::read(path).map_err(|e| format!("не прочитал {path}: {e}"))?;
    if raw.is_empty() {
        return Err(format!("файл пуст: {path}"));
    }
    if !path.to_ascii_lowercase().ends_with(".gz") {
        return Ok(raw);
    }
    let mut out = Vec::new();
    GzDecoder::new(&raw[..])
        .read_to_end(&mut out)
        .map_err(|e| format!("{path} не распаковался (битый gzip?): {e}"))?;
    if out.is_empty() {
        return Err(format!("{path} распаковался в пустой файл"));
    }
    Ok(out)
}

/// Файл целиком: только полноконтекстный проход, куски приходят по мере декодирования.
fn run_file(models: &Models, langs: &[&str], beam: usize, wav: &str) -> Result<(), String> {
    let raw = fs::read(wav).map_err(|e| format!("не прочитал {wav}: {e}"))?;
    let pcm = wav_pcm16_mono(&raw, wav)?;
    let mut t = Transcription::new(models, &pcm, langs, beam);
    let mut segments: Vec<String> = Vec::new();
    let mut all: Vec<Word> = Vec::new();
    for piece in t.by_ref() {
        for w in &piece {
            segments.push(format!(
                "{{\"text\":\"{}\",\"start\":{:.3},\"end\":{:.3}}}",
                esc(&w.text),
                w.start,
                w.end
            ));
        }
        all.extend(piece);
    }
    let text = join_words(&all);
    let stdout = io::stdout();
    let mut out = stdout.lock();
    writeln!(
        out,
        "{{\"text\":\"{}\",\"language\":\"{}\",\"chunk_ms\":{},\"segments\":[{}]}}",
        esc(&text),
        esc(t.lang()),
        models.chunk_ms(),
        segments.join(",")
    )
    .map_err(|e| format!("не написал ответ: {e}"))
}

/// Живая сессия: звук приходит кусками, каждая строка — состояние черновика.
fn run_stream(models: &Models, langs: &[&str], beam: usize) -> Result<(), String> {
    let mut session = Session::new(
        models,
        langs,
        Options {
            beam,
            ..Default::default()
        },
    );

    let stdin = io::stdin();
    let mut input = stdin.lock();
    let mut buf = vec![0u8; STDIN_CHUNK];
    // ХВОСТ, НЕ КРАТНЫЙ 4, НЕ ТЕРЯЕТСЯ: байты копятся между чтениями. Иначе на границе куска
    // float32 разрезался бы пополам, и в модель уехал бы мусор.
    let mut carry: Vec<u8> = Vec::new();
    let mut committed = String::new();
    let mut tentative = String::new();
    let stdout = io::stdout();
    let mut out = stdout.lock();

    loop {
        let n = input.read(&mut buf).map_err(|e| format!("stdin: {e}"))?;
        if n == 0 {
            break;
        }
        carry.extend_from_slice(&buf[..n]);
        let usable = carry.len() / 4 * 4;
        if usable == 0 {
            continue;
        }
        let pcm: Vec<f32> = carry[..usable]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        carry.drain(..usable);
        let events = session.push(&pcm);
        if apply(&mut committed, &mut tentative, events) {
            emit(&mut out, &committed, &tentative, session.lang())?;
        }
    }

    if !carry.is_empty() {
        return Err("stdin закрылся на половине float32 — кусок PCM не кратен 4 байтам".to_string());
    }
    let events = session.finish();
    apply(&mut committed, &mut tentative, events);
    // ПОСЛЕДНЯЯ СТРОКА — ВСЕГДА, даже на тишине: хост считает «сайдкар не отдал ни одного кадра»
    // отказом, и пустая запись обязана быть пустым ответом, а не поломкой.
    emit(&mut out, &committed, &tentative, session.lang())
}

/// Свернуть события библиотеки в два поля: что уже непреложно и что ещё может поменяться.
/// Возвращает `true`, если текст изменился и кадр стоит отдать.
fn apply(committed: &mut String, tentative: &mut String, events: Vec<tinyasr::Event>) -> bool {
    let mut changed = false;
    for event in events {
        match event {
            tinyasr::Event::Commit(words) => {
                let add = join_words(&words);
                if !add.is_empty() {
                    if !committed.is_empty() {
                        committed.push(' ');
                    }
                    committed.push_str(&add);
                    changed = true;
                }
            }
            tinyasr::Event::Replace(words) => {
                *committed = join_words(&words);
                changed = true;
            }
            tinyasr::Event::Partial { open, tail } => {
                let mut all = open;
                all.extend(tail);
                let now = join_words(&all);
                if now != *tentative {
                    *tentative = now;
                    changed = true;
                }
            }
            // Язык уже попал в `session.lang()`; `Eou` — диагностика, в текст не идёт.
            tinyasr::Event::Language(_) | tinyasr::Event::Eou { .. } => {}
        }
    }
    changed
}

fn emit(out: &mut impl Write, committed: &str, tentative: &str, lang: &str) -> Result<(), String> {
    writeln!(
        out,
        "{{\"committed\":\"{}\",\"tentative\":\"{}\",\"language\":\"{}\"}}",
        esc(committed),
        esc(tentative),
        esc(lang)
    )
    .and_then(|_| out.flush())
    .map_err(|e| format!("не написал кадр: {e}"))
}

/// Слова → строка. `join` у слова значит «без пробела перед ним» (китайский, кхмерский): это
/// правило письменности, а не наша пунктуация, и терять его значило бы склеивать слоги в кашу.
fn join_words(words: &[Word]) -> String {
    let mut out = String::new();
    for w in words {
        if !out.is_empty() && !w.join {
            out.push(' ');
        }
        out.push_str(&w.text);
    }
    out
}

/// WAV → float32. Требование библиотеки (`Audio: mono float, 16 kHz, [-1, 1]`) проверяется ДО
/// чтения: «пересчитать молча» значило бы отдать в модель шум с видом нормальной работы.
fn wav_pcm16_mono(raw: &[u8], name: &str) -> Result<Vec<f32>, String> {
    if raw.len() < 12 || &raw[0..4] != b"RIFF" || &raw[8..12] != b"WAVE" {
        return Err(format!("{name}: не RIFF/WAVE"));
    }
    let mut off = 12;
    while off + 8 <= raw.len() {
        let id = &raw[off..off + 4];
        let size = u32::from_le_bytes([
            raw[off + 4],
            raw[off + 5],
            raw[off + 6],
            raw[off + 7],
        ]) as usize;
        let body = off + 8;
        if body + size > raw.len() {
            break;
        }
        if id == b"fmt " && size >= 16 {
            let channels = u16::from_le_bytes([raw[body + 2], raw[body + 3]]);
            let rate = u32::from_le_bytes([
                raw[body + 4],
                raw[body + 5],
                raw[body + 6],
                raw[body + 7],
            ]);
            let bits = u16::from_le_bytes([raw[body + 14], raw[body + 15]]);
            if rate != SAMPLE_RATE || channels != 1 || bits != 16 {
                return Err(format!(
                    "{name}: нужен 16 кГц mono 16 бит (пришло {rate} Гц / {channels} канала / {bits} бит)"
                ));
            }
        }
        if id == b"data" {
            let n = size / 2;
            let mut pcm = Vec::with_capacity(n);
            for i in 0..n {
                let s = i16::from_le_bytes([raw[body + i * 2], raw[body + i * 2 + 1]]);
                pcm.push(s as f32 / 32768.0);
            }
            return Ok(pcm);
        }
        off = body + size + (size & 1);
    }
    Err(format!("{name}: в WAV нет data"))
}

/// Экранирование для JSON-строки: кавычки, обратные слэши и управляющие символы.
fn esc(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o
}
