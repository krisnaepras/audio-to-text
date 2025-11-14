import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def _require_deps():
    """
    Pastikan dependency terpasang, kalau belum berikan pesan yang jelas.
    """
    try:
        from pydub import AudioSegment  # noqa: F401
    except ImportError:
        raise SystemExit(
            "Modul 'pydub' belum terpasang.\n"
            "Install dengan:\n"
            "  pip install pydub\n"
            "dan pastikan 'ffmpeg' sudah ter-install di sistem."
        )


_require_deps()

from pydub import AudioSegment, effects  # type: ignore  # noqa: E402


_ffmpeg_bin = os.environ.get("FFMPEG_BINARY")
if _ffmpeg_bin:
    AudioSegment.converter = _ffmpeg_bin
    AudioSegment.ffmpeg = _ffmpeg_bin

_ffprobe_bin = os.environ.get("FFPROBE_BINARY")
if _ffprobe_bin:
    AudioSegment.ffprobe = _ffprobe_bin


AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".flac", ".ogg"}


def detect_leading_silence(sound: AudioSegment, silence_threshold: float = -40.0, chunk_size: int = 10) -> int:
    """
    Deteksi panjang silent di awal (ms).
    """
    trim_ms = 0
    while trim_ms < len(sound):
        chunk = sound[trim_ms : trim_ms + chunk_size]
        if chunk.dBFS > silence_threshold:
            break
        trim_ms += chunk_size
    return trim_ms


def trim_silence_ends(sound: AudioSegment, silence_margin_db: float = 16.0) -> AudioSegment:
    """
    Pangkas silence di awal dan akhir, hanya ujungnya saja.
    """
    silence_threshold = sound.dBFS - silence_margin_db

    start_trim = detect_leading_silence(sound, silence_threshold=silence_threshold)
    reversed_sound = sound.reverse()
    end_trim = detect_leading_silence(reversed_sound, silence_threshold=silence_threshold)

    duration = len(sound)
    trimmed_sound = sound[start_trim : duration - end_trim]
    return trimmed_sound


def clean_audio(src: Path, dst: Path) -> Path:
    """
    - Konversi ke mono
    - Turunkan sample rate ke 16k (lebih ringan untuk STT)
    - Normalisasi volume
    - Pangkas silent di awal & akhir

    Jika ffmpeg tidak tersedia (sehingga pydub gagal),
    fallback: hanya salin file apa adanya.
    """
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        audio = AudioSegment.from_file(src)
        audio = audio.set_channels(1)
        audio = audio.set_frame_rate(16_000)
        audio = audio.set_sample_width(2)  # 16-bit PCM
        audio = effects.normalize(audio)
        audio = trim_silence_ends(audio)
        audio.export(dst, format="wav")
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] Gagal merapikan audio ({exc}), menggunakan file asli tanpa pembersihan.")
        return src

    return dst


def transcribe_with_whisper_cpp(
    cli_path: Path,
    model_path: Path,
    audio_path: Path,
    txt_path: Path,
    language: str = "id",
    openvino_device: str = "GPU",
) -> None:
    """
    Transkrip satu file audio menggunakan whisper.cpp (whisper-cli).
    Diasumsikan whisper-cli sudah dibangun dengan dukungan OpenVINO agar Intel Arc bisa dipakai.
    """
    print(f"[TRANSCRIBE] {audio_path.name} via whisper-cli")

    txt_path.parent.mkdir(parents=True, exist_ok=True)
    base_out = txt_path.with_suffix("")

    cmd = [
        str(cli_path),
        "-m",
        str(model_path),
        "-f",
        str(audio_path),
        "-l",
        language,
        "-otxt",
        "-of",
        str(base_out),
    ]

    if openvino_device:
        cmd.extend(["-oved", openvino_device])

    print("[CMD]", " ".join(cmd))

    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    if result.returncode != 0:
        print(result.stdout)
        raise SystemExit(f"whisper-cli gagal (exit {result.returncode}). Lihat output di atas.")

    if not txt_path.exists():
        raise SystemExit(f"whisper-cli selesai tapi file teks tidak ditemukan: {txt_path}")


def process_folder(
    input_dir: Path,
    clean_dir: Path,
    out_dir: Path,
    cli_path: Path,
    model_path: Path,
    language: str = "id",
    openvino_device: str = "GPU",
) -> None:
    if not input_dir.exists():
        raise SystemExit(f"Folder input tidak ditemukan: {input_dir}")

    audio_files = sorted(
        p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    )

    if not audio_files:
        print(f"Tidak ada file audio di folder: {input_dir}")
        return

    for src in audio_files:
        cleaned_target = clean_dir / f"{src.stem}_clean.wav"
        txt_out = out_dir / f"{src.stem}.txt"

        print(f"[CLEAN] {src.name} -> {cleaned_target}")
        cleaned = clean_audio(src, cleaned_target)

        transcribe_with_whisper_cpp(
            cli_path=cli_path,
            model_path=model_path,
            audio_path=cleaned,
            txt_path=txt_out,
            language=language,
            openvino_device=openvino_device,
        )
        print(f"[DONE] Transkrip tersimpan di: {txt_out}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Transkrip otomatis semua audio di folder (default: ./file) "
            "dan merapikan audio (mono, normalisasi, pangkas silence)."
        )
    )
    parser.add_argument(
        "-i",
        "--input",
        type=str,
        default="file",
        help="Folder berisi file audio wawancara (default: file)",
    )
    parser.add_argument(
        "--clean-dir",
        type=str,
        default="clean",
        help="Folder untuk menyimpan audio yang sudah dibersihkan (default: clean)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default="transkrip",
        help="Folder output untuk file .txt hasil transkrip (default: transkrip)",
    )
    parser.add_argument(
        "--whisper-cli",
        type=str,
        default="whisper-cli",
        help="Path ke binary whisper-cli (whisper.cpp) (default: cari di PATH)",
    )
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        required=True,
        help="Path ke file model ggml Whisper (mis. models/ggml-small.bin)",
    )
    parser.add_argument(
        "-l",
        "--language",
        type=str,
        default="id",
        help="Kode bahasa ISO (mis. id, en). Default: id",
    )
    parser.add_argument(
        "--ov-device",
        type=str,
        default="GPU",
        help="Nama device OpenVINO untuk encoder (CPU, GPU, AUTO, dll). Default: GPU",
    )
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    input_dir = Path(args.input)
    clean_dir = Path(args.clean_dir)
    out_dir = Path(args.output)
    cli_path = Path(args.whisper_cli)
    model_path = Path(args.model)

    if not cli_path.exists():
        # Kalau user hanya menulis nama binary, coba cari di PATH
        if "/" not in str(cli_path):
            resolved = shutil.which(str(cli_path))
            if resolved:
                cli_path = Path(resolved)
        if not cli_path.exists():
            raise SystemExit(
                f"Binary whisper-cli tidak ditemukan: {args.whisper_cli}\n"
                "Pastikan whisper.cpp sudah di-build dan whisper-cli ada di PATH "
                "atau berikan path lengkap, misal: --whisper-cli /path/ke/whisper.cpp/build/bin/whisper-cli"
            )

    if not model_path.exists():
        raise SystemExit(
            f"File model ggml tidak ditemukan: {model_path}\n"
            "Unduh model ggml via skrip whisper.cpp, mis.:\n"
            "  cd whisper.cpp\n"
            "  sh ./models/download-ggml-model.sh base\n"
            "dan berikan path ke file .bin yang sesuai."
        )

    process_folder(
        input_dir=input_dir,
        clean_dir=clean_dir,
        out_dir=out_dir,
        cli_path=cli_path,
        model_path=model_path,
        language=args.language,
        openvino_device=args.ov_device,
    )


if __name__ == "__main__":
    main(sys.argv[1:])
