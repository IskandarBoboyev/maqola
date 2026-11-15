# Audio ASR Pipeline (Bandpass + Denoise + VAD + LUFS + Faster-Whisper)

Air-gapped Ubuntu server (2× NVIDIA RTX A5000 24 GB) uchun lokal transkripsiya zanjiri.
Tojik HF/SSB radio: **sof `denoise()`** — generative `enhance()` o‘chirilgan (ingliz fonema hallucinatsiyasi).

## Oqim

1. **16 kHz mono** yuklash
2. **Butterworth bandpass** 120–3800 Hz (**2nd-order**) — frikativlar + fundamental
3. **VAD Cascade (Silero)** — `speech_pad_ms=100`, fade 20 ms, gap **200 ms**
4. **Resemble `denoise()`** (`cuda:0`) — shovqinni olib tashlaydi, fonetikani o‘zgartirmaydi  
   Ixtiyoriy: `DOC_RESEMBLE_USE_LIGHT_ENHANCER=1` → `enhance(lambd=0.15, tau=0.5, nfe=32)`
5. **Peak −1.0 dBFS + LUFS −16.0** (`02_denoised` va `03_vad`)
6. **Faster-Whisper** (`cuda:1`, `float16`)

## Studio bosqichlari

| Fayl | Mazmun |
|---|---|
| `01_original.wav` | Asl 16 kHz |
| `02_denoised.wav` | Bandpass + denoise + LUFS −16 |
| `03_vad.wav` | Smooth VAD + LUFS −16 |

## Env

```bash
DOC_RESEMBLE_MODE=denoise
DOC_RESEMBLE_USE_LIGHT_ENHANCER=0   # 1 = light enhance(lambd=0.15)
DOC_RADIO_BANDPASS_LOW_HZ=120
DOC_RADIO_BANDPASS_HIGH_HZ=3800
DOC_RADIO_BANDPASS_ORDER=2
DOC_VAD_SPEECH_PAD_MS=100
DOC_VAD_FADE_MS=20
DOC_VAD_GAP_MS=200
DOC_TARGET_LUFS=-16.0
```

## Modullar

- `radio_prefilter.py` — bandpass
- `resemble_enhance_service.py` — sof `denoise()` / light enhance
- `vad_cascade.py` — fade/gap stitch
- `loudness.py` — LUFS/peak
- `studio_audio_pipeline.py` / `audio_asr_pipeline.py`
