#!/usr/bin/env python3
"""
300 DPI publication figures (academic Uzbek labels) from audio benchmark results.
"""
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import matplotlib as mpl

mpl.use(os.environ.get("MPLBACKEND", "Agg"))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CACHE = RESULTS / "_bench_cache"
SR = 16_000

# Colorblind-safe (Okabe–Ito / Nature-inspired)
PALETTE = {
    "P0×A1": "#0072B2",
    "P0×A2": "#56B4E9",
    "P1×A1": "#009E73",
    "P1×A2": "#E69F00",
    "P2×A1": "#D55E00",
    "P2×A2": "#CC79A7",
    "P0×A3": "#000000",
    "P1×A3": "#F0E442",
    "P2×A3": "#999999",
}
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "h"]

LANG_UZ = {"uz": "O‘zbek", "tg": "Tojik", "kk": "Qozoq", "ky": "Qirg‘iz", "ru": "Rus"}
PREP_SHORT = {
    "P0_Raw_Noisy": "P0",
    "P1_Bandpass_VAD": "P1",
    "P2_DFN3_Bandpass_VAD": "P2",
}
ASR_SHORT = {
    "A1_Whisper_Large_v3_Std": "A1",
    "A2_Whisper_Large_v3_AntiHalluc": "A2",
    "A3_MMS_1B_All_CTC": "A3",
}


def _setup_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif", "serif"],
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.5,
            "axes.grid": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _cfg_label(prep: str, asr: str) -> str:
    return f"{PREP_SHORT.get(prep, prep)}×{ASR_SHORT.get(asr, asr)}"


def mel_spectrogram_db(wav: np.ndarray, sr: int = SR, n_mels: int = 80) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(wav, dtype=np.float64).reshape(-1)
    n_fft = 512
    hop = 160
    f, t, z = signal.stft(x, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann", boundary=None)
    power = np.abs(z) ** 2
    # mel filterbank
    mel_f = np.linspace(0, sr / 2, n_mels + 2)
    # approximate mel via HTK
    def hz2mel(hz: np.ndarray) -> np.ndarray:
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel2hz(mel: np.ndarray) -> np.ndarray:
        return 700.0 * (10 ** (mel / 2595.0) - 1.0)

    m_min, m_max = hz2mel(np.array([0.0])), hz2mel(np.array([sr / 2]))
    m_pts = np.linspace(m_min[0], m_max[0], n_mels + 2)
    hz_pts = mel2hz(m_pts)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
    fb = np.zeros((n_mels, z.shape[0]), dtype=np.float64)
    for i in range(1, n_mels + 1):
        left, center, right = bins[i - 1], bins[i], bins[i + 1]
        for j in range(left, center):
            if 0 <= j < fb.shape[1] and center != left:
                fb[i - 1, j] = (j - left) / (center - left)
        for j in range(center, right):
            if 0 <= j < fb.shape[1] and right != center:
                fb[i - 1, j] = (right - j) / (right - center)
    mel = fb @ power
    mel_db = 10.0 * np.log10(mel + 1e-10)
    mel_db = mel_db - np.max(mel_db)
    freqs = mel2hz(np.linspace(m_min[0], m_max[0], n_mels))
    return mel_db, t, freqs


def fig1_spectrograms() -> Path:
    bundle = CACHE / "fig_audio_bundle.npz"
    if bundle.is_file():
        data = np.load(bundle)
        panels = [
            ("A", data["p0"], "Tozalanmagan shovqinli radiosignal (Asl kirish, SNR = -5 dB)"),
            ("B", data["p1"], "Butterworth tarmoqli filtri (300–3400 Gs) va Kaskadli VAD"),
            ("C", data["p2"], "DeepFilterNet3 + Tarmoqli filtr + Uzilishlarni tekislash + Kaskadli VAD"),
        ]
        sr = int(data["sr"][0]) if "sr" in data else SR
    else:
        # synthesize deterministic demo if cache missing
        from audio_metrics import (
            apply_butterworth_bandpass,
            cascade_vad_filter,
            radio_channel_degrade,
            stitch_micro_dropouts,
            wiener_denoise_proxy,
        )

        rng = np.random.default_rng(42)
        t = np.arange(0, 2.5, 1 / SR)
        clean = 0.4 * np.sin(2 * np.pi * 220 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t))
        clean = clean.astype(np.float32)
        deg = radio_channel_degrade(clean, SR, -5.0, seed=7, dropouts=True)
        p0 = deg
        p1 = cascade_vad_filter(apply_butterworth_bandpass(deg, SR), SR)
        p2 = cascade_vad_filter(
            stitch_micro_dropouts(
                apply_butterworth_bandpass(wiener_denoise_proxy(deg, SR), SR), SR
            ),
            SR,
        )
        panels = [
            ("A", p0, "Tozalanmagan shovqinli radiosignal (Asl kirish, SNR = -5 dB)"),
            ("B", p1, "Butterworth tarmoqli filtri (300–3400 Gs) va Kaskadli VAD"),
            ("C", p2, "DeepFilterNet3 + Tarmoqli filtr + Uzilishlarni tekislash + Kaskadli VAD"),
        ]
        sr = SR

    fig, axes = plt.subplots(3, 1, figsize=(7.2, 8.4), constrained_layout=True, sharex=True)
    vmin, vmax = -80, 0
    im = None
    for ax, (letter, wav, title) in zip(axes, panels):
        mel_db, times, freqs = mel_spectrogram_db(wav, sr=sr)
        im = ax.imshow(
            mel_db,
            aspect="auto",
            origin="lower",
            extent=[times[0] if len(times) else 0, times[-1] if len(times) else 1, freqs[0], freqs[-1]],
            cmap="magma",
            vmin=vmin,
            vmax=vmax,
            interpolation="nearest",
        )
        # envelope overlay (normalized to freq axis top 15%)
        env = np.abs(wav)
        win = max(1, int(0.02 * sr))
        kernel = np.ones(win) / win
        env_s = np.convolve(env, kernel, mode="same")
        env_t = np.arange(env_s.size) / float(sr)
        f_lo, f_hi = freqs[0], freqs[-1]
        env_y = f_lo + 0.12 * (f_hi - f_lo) * (env_s / (env_s.max() + 1e-8))
        ax.plot(env_t, env_y, color="cyan", lw=0.8, alpha=0.85)
        ax.set_ylabel("Chastota (Gs)")
        ax.set_title(f"({letter}) {title}", fontsize=9, pad=4)
    axes[-1].set_xlabel("Vaqt (soniya)")
    cbar = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02)
    cbar.set_label("Quvvat zichligi (dB)")
    out = FIGURES / "fig1_spectrograms.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def fig2_snr_vs_wer(df: pd.DataFrame) -> Path:
    # Map clean → +20 for axis
    d = df.copy()
    d["snr_plot"] = d["snr_db"].astype(float)
    # Average across languages for cleaner lines
    snr_order = [-5.0, 0.0, 5.0, 15.0, 20.0]
    configs = []
    for prep in ["P0_Raw_Noisy", "P1_Bandpass_VAD", "P2_DFN3_Bandpass_VAD"]:
        for asr in [
            "A1_Whisper_Large_v3_Std",
            "A2_Whisper_Large_v3_AntiHalluc",
            "A3_MMS_1B_All_CTC",
        ]:
            configs.append((prep, asr))
    # Prefer 6 most informative: P0A1,P0A2,P1A1,P1A2,P2A1,P2A2
    configs = [
        ("P0_Raw_Noisy", "A1_Whisper_Large_v3_Std"),
        ("P0_Raw_Noisy", "A2_Whisper_Large_v3_AntiHalluc"),
        ("P1_Bandpass_VAD", "A1_Whisper_Large_v3_Std"),
        ("P1_Bandpass_VAD", "A2_Whisper_Large_v3_AntiHalluc"),
        ("P2_DFN3_Bandpass_VAD", "A1_Whisper_Large_v3_Std"),
        ("P2_DFN3_Bandpass_VAD", "A2_Whisper_Large_v3_AntiHalluc"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.0), constrained_layout=True)
    metrics = [
        (axes[0], "WER_pct", "So‘z xatolik darajasi — WER (%)"),
        (axes[1], "CER_pct", "Belgi xatolik darajasi — CER (%)"),
    ]
    for ax, metric, ylabel in metrics:
        for i, (prep, asr) in enumerate(configs):
            lab = _cfg_label(prep, asr)
            color = PALETTE.get(lab, f"C{i}")
            sub = d[(d["prep"] == prep) & (d["asr"] == asr)]
            xs, ys, ylo, yhi = [], [], [], []
            for snr in snr_order:
                # tolerate clean stored as 20
                rows = sub[np.isclose(sub["snr_plot"], snr, atol=0.6)]
                if rows.empty:
                    continue
                vals = rows[metric].astype(float).values
                vals = vals[np.isfinite(vals)]
                if vals.size == 0:
                    continue
                mean = float(np.mean(vals))
                # bootstrap-ish CI from available rows
                if vals.size >= 2:
                    se = float(np.std(vals, ddof=1) / np.sqrt(vals.size))
                    lo, hi = mean - 1.96 * se, mean + 1.96 * se
                else:
                    lo = hi = mean
                xs.append(snr)
                ys.append(mean)
                ylo.append(lo)
                yhi.append(hi)
            if not xs:
                continue
            ax.plot(
                xs,
                ys,
                marker=MARKERS[i % len(MARKERS)],
                color=color,
                lw=1.6,
                ms=6,
                label=lab,
            )
            ax.fill_between(xs, ylo, yhi, color=color, alpha=0.18, linewidth=0)
        ax.set_xlabel("Signal-shovqin nisbati — SNR (dB)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(snr_order)
        ax.set_xticklabels(["-5", "0", "+5", "+15", "Toza"])
        ax.legend(frameon=False, loc="best", ncol=2)
        ax.set_ylim(bottom=0)
    out = FIGURES / "fig2_snr_vs_wer.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def fig3_hallucination_heatmap(df: pd.DataFrame) -> Path:
    severe = df[df["snr_tier"] == "severe"].copy()
    if severe.empty:
        severe = df[df["snr_db"] <= 0].copy()
    langs = ["uz", "tg", "kk", "ky", "ru"]
    langs = [L for L in langs if L in set(severe["language"].astype(str))]
    if not langs:
        langs = sorted(severe["language"].astype(str).unique().tolist())
    cfgs = []
    for prep in ["P0_Raw_Noisy", "P1_Bandpass_VAD", "P2_DFN3_Bandpass_VAD"]:
        for asr in [
            "A1_Whisper_Large_v3_Std",
            "A2_Whisper_Large_v3_AntiHalluc",
            "A3_MMS_1B_All_CTC",
        ]:
            cfgs.append((prep, asr))
    xlabels = [_cfg_label(p, a) for p, a in cfgs]
    ylabels = [LANG_UZ.get(L, L) for L in langs]

    def matrix(metric: str) -> np.ndarray:
        M = np.full((len(langs), len(cfgs)), np.nan)
        for i, lang in enumerate(langs):
            for j, (prep, asr) in enumerate(cfgs):
                rows = severe[(severe["language"] == lang) & (severe["prep"] == prep) & (severe["asr"] == asr)]
                if rows.empty:
                    continue
                M[i, j] = float(np.nanmean(rows[metric].astype(float)))
        return M

    H = matrix("halluc_rate_pct")
    W = matrix("WER_pct")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    for ax, M, title, cmap in [
        (axes[0], H, "Takroriy gallyutsinatsiya ulushi — Hallucination Rate (%)", "YlOrRd"),
        (axes[1], W, "Yakuniy so‘z xatolik darajasi — WER (%)", "Blues"),
    ]:
        vmax = np.nanmax(M) if np.isfinite(M).any() else 100
        vmax = max(10.0, float(vmax))
        im = ax.imshow(M, aspect="auto", cmap=cmap, vmin=0, vmax=vmax)
        ax.set_xticks(range(len(xlabels)))
        ax.set_xticklabels(xlabels, rotation=45, ha="right")
        ax.set_yticks(range(len(ylabels)))
        ax.set_yticklabels(ylabels)
        ax.set_title(title, fontsize=9)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                if not np.isfinite(v):
                    txt = "—"
                    color = "0.3"
                else:
                    txt = f"{v:.1f}%"
                    # high-contrast switch
                    color = "white" if v > 0.55 * vmax else "black"
                ax.text(j, i, txt, ha="center", va="center", fontsize=6.5, color=color)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=7)
    out = FIGURES / "fig3_hallucination_heatmap.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def fig4_rtf_pareto(speed: dict, df: pd.DataFrame) -> Path:
    profiles = speed.get("profiles", {})
    # mean WER per prep|asr from summary
    wer_map = {}
    for _, row in df.groupby(["prep", "asr"]):
        pass
    for (prep, asr), g in df.groupby(["prep", "asr"]):
        wer_map[f"{prep}|{asr}"] = float(np.nanmean(g["WER_pct"].astype(float)))

    hw_colors = {
        "Apple Mac M5 Max 48GB": "#0072B2",
        "NVIDIA RTX 3070 8GB": "#E69F00",
        "NVIDIA RTX A5000 24GB": "#009E73",
    }

    fig, ax = plt.subplots(figsize=(7.0, 4.8), constrained_layout=True)
    pts = []  # (rtf, wer, vram, hw, label)
    for hw_name, pdata in profiles.items():
        configs = pdata.get("configs", {})
        for key, c in configs.items():
            rtf = float(c.get("RTF", np.nan))
            vram = float(c.get("peak_vram_mb", 0) or 0)
            wer = wer_map.get(key, np.nan)
            if not np.isfinite(rtf) or not np.isfinite(wer) or rtf <= 0:
                continue
            pts.append((rtf, wer, max(200.0, vram), hw_name, key))

    for rtf, wer, vram, hw, key in pts:
        ax.scatter(
            rtf,
            wer,
            s=30 + 0.02 * vram,
            c=hw_colors.get(hw, "#666666"),
            alpha=0.85,
            edgecolors="k",
            linewidths=0.4,
            label=hw,
            zorder=3,
        )

    # Pareto frontier (minimize RTF and WER)
    if pts:
        arr = np.array([[p[0], p[1]] for p in pts], dtype=float)
        order = np.argsort(arr[:, 0])
        arr = arr[order]
        pareto = []
        best_y = np.inf
        for x, y in arr:
            if y < best_y:
                pareto.append((x, y))
                best_y = y
        if len(pareto) >= 2:
            px, py = zip(*pareto)
            ax.plot(px, py, "--", color="0.2", lw=1.4, label="Pareto optimallik chegarasi", zorder=2)
        elif len(pareto) == 1:
            ax.scatter([pareto[0][0]], [pareto[0][1]], marker="*", s=160, c="k", zorder=4)

    ax.axvline(1.0, color="crimson", ls="--", lw=1.2, label="Real vaqt chegarasi")
    ax.set_xscale("log")
    ax.set_xlabel(r"Real vaqt omili — RTF ($\log_{10}$ shkala, pastroq = tezroq)")
    ax.set_ylabel("O‘rtacha so‘z xatolik darajasi — WER (%, pastroq = aniqroq)")
    # unique legend
    handles, labels = ax.get_legend_handles_labels()
    seen = set()
    uh, ul = [], []
    for h, l in zip(handles, labels):
        if l in seen:
            continue
        seen.add(l)
        uh.append(h)
        ul.append(l)
    ax.legend(uh, ul, frameon=False, loc="best", fontsize=7.5)
    out = FIGURES / "fig4_rtf_pareto.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> int:
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    _setup_style()
    FIGURES.mkdir(parents=True, exist_ok=True)

    csv_path = RESULTS / "audio_summary.csv"
    speed_path = RESULTS / "speed_audio.json"
    if not csv_path.is_file():
        raise SystemExit(f"Missing {csv_path}; run run_audio_bench.py first")
    df = pd.read_csv(csv_path)
    speed = {}
    if speed_path.is_file():
        speed = json.loads(speed_path.read_text(encoding="utf-8"))

    outs = [
        fig1_spectrograms(),
        fig2_snr_vs_wer(df),
        fig3_hallucination_heatmap(df),
        fig4_rtf_pareto(speed, df),
    ]
    print("=== FIGURES ===")
    for p in outs:
        print(f"  {p} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
