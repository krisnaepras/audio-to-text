# to-text

Script sederhana untuk:
- merapikan audio wawancara (`file/` → `clean/`)
- mentranskrip otomatis ke teks (`transkrip/`)

## Persiapan

1. Buat dan aktifkan virtualenv (opsional tapi disarankan):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   ```
2. Install dependency:
   ```bash
   pip install pydub
   ```
3. Siapkan `ffmpeg` di sistem (Linux: `sudo apt install ffmpeg`, Windows: pakai ffmpeg.exe di PATH).
4. Siapkan `whisper.cpp` (build `whisper-cli`) dan download model ggml (misalnya `ggml-small.bin`).

## Cara pakai

1. Taruh semua file audio wawancara di folder `file/`.
2. Jalankan:
   ```bash
   python to-text.py \
     -m /path/ke/whisper.cpp/models/ggml-small.bin \
     --whisper-cli /path/ke/whisper.cpp/build/bin/whisper-cli \
     -l id
   ```
3. Hasil:
   - audio yang sudah dibersihkan: `clean/`
   - teks transkrip: `transkrip/*.txt`
