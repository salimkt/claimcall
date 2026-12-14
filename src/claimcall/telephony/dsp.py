"""Telephone-line DSP in numpy: G.711 mu-law, resampling, 300-3400 Hz band, DTMF tones + Goertzel."""
from __future__ import annotations

import numpy as np

PHONE_SR = 8000
_BIAS, _CLIP = 0x84, 32635

DTMF_ROWS = (697, 770, 852, 941)
DTMF_COLS = (1209, 1336, 1477, 1633)
DTMF_KEYS = ("123A", "456B", "789C", "*0#D")


def float_to_pcm16(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, -1.0, 1.0) * 32767).astype(np.int16)


def mulaw_encode(x: np.ndarray) -> bytes:
    """float [-1, 1] -> G.711 mu-law bytes (what Twilio Media Streams carries)."""
    s = float_to_pcm16(x).astype(np.int32)
    sign = (s < 0).astype(np.int32)
    s = np.minimum(np.abs(s), _CLIP) + _BIAS
    exponent = np.clip(np.floor(np.log2(s)).astype(np.int32) - 7, 0, 7)
    mantissa = (s >> (exponent + 3)) & 0x0F
    u = ~((sign << 7) | (exponent << 4) | mantissa) & 0xFF
    return u.astype(np.uint8).tobytes()


def mulaw_decode(b: bytes) -> np.ndarray:
    u = ~np.frombuffer(b, dtype=np.uint8).astype(np.int32) & 0xFF
    sign = u & 0x80
    exponent = (u >> 4) & 0x07
    mantissa = u & 0x0F
    s = (((mantissa << 3) + _BIAS) << exponent) - _BIAS
    s = np.where(sign != 0, -s, s)
    return (s / 32768.0).astype(np.float32)


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Band-limited resampling via libswresample (PyAV)."""
    if sr_in == sr_out or len(x) == 0:
        return x.astype(np.float32)
    import av

    r = av.AudioResampler(format="flt", layout="mono", rate=sr_out)
    frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(x, dtype=np.float32)[None, :], format="flt", layout="mono")
    frame.sample_rate = sr_in
    out = [f.to_ndarray().reshape(-1) for f in r.resample(frame)]
    out += [f.to_ndarray().reshape(-1) for f in r.resample(None)]
    return np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)


def telephone_band(x: np.ndarray, sr: int = PHONE_SR, lo: float = 300.0, hi: float = 3400.0) -> np.ndarray:
    """Smooth 300-3400 Hz band-pass (POTS voice channel)."""
    if len(x) < 16:
        return x
    n = len(x)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / sr)
    w = np.ones_like(f)
    w[f < lo - 100] = 0
    m = (f >= lo - 100) & (f < lo)
    w[m] = 0.5 - 0.5 * np.cos(np.pi * (f[m] - (lo - 100)) / 100)
    w[f > hi + 200] = 0
    m = (f > hi) & (f <= hi + 200)
    w[m] = 0.5 + 0.5 * np.cos(np.pi * (f[m] - hi) / 200)
    return np.fft.irfft(X * w, n).astype(np.float32)


def phone_line(x: np.ndarray, sr_in: int, snr_db: float | None = 35.0, seed: int = 0) -> np.ndarray:
    """Render audio as it sounds after a PSTN hop: 8 kHz, band-limited, line hiss, mu-law round trip."""
    y = telephone_band(resample(x, sr_in, PHONE_SR))
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 0:
        y = y * (0.6 / peak)
    if snr_db is not None and len(y):
        rms = float(np.sqrt(np.mean(y ** 2))) or 1e-4
        y = y + np.random.default_rng(seed).normal(0, rms / (10 ** (snr_db / 20)), len(y)).astype(np.float32)
    return mulaw_decode(mulaw_encode(y))


def silence(seconds: float, sr: int = PHONE_SR) -> np.ndarray:
    return np.zeros(int(round(seconds * sr)), dtype=np.float32)


def dtmf_tones(digits: str, sr: int = PHONE_SR, tone_s: float = 0.12, gap_s: float = 0.08, amp: float = 0.3) -> np.ndarray:
    out = []
    t = np.arange(int(tone_s * sr)) / sr
    for d in digits:
        r = next(i for i, row in enumerate(DTMF_KEYS) if d in row)
        c = DTMF_KEYS[r].index(d)
        tone = amp * (np.sin(2 * np.pi * DTMF_ROWS[r] * t) + np.sin(2 * np.pi * DTMF_COLS[c] * t))
        out += [tone.astype(np.float32), silence(gap_s, sr)]
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def _goertzel(block: np.ndarray, freq: float, sr: int) -> float:
    k = 2 * np.cos(2 * np.pi * freq / sr)
    s1 = s2 = 0.0
    for v in block:
        s0 = v + k * s1 - s2
        s2, s1 = s1, s0
    return s1 * s1 + s2 * s2 - k * s1 * s2


def dtmf_decode(x: np.ndarray, sr: int = PHONE_SR, n: int = 205) -> str:
    """In-band DTMF detection (Goertzel, 205-sample blocks, energy-ratio + twist checks, debounce)."""
    out, prev, run = [], None, 0
    for i in range(0, len(x) - n + 1, n):
        b = x[i:i + n].astype(np.float64)
        e = float(np.dot(b, b))
        d = None
        if e > 1e-4:
            rows = [_goertzel(b, f, sr) for f in DTMF_ROWS]
            cols = [_goertzel(b, f, sr) for f in DTMF_COLS]
            ri, ci = int(np.argmax(rows)), int(np.argmax(cols))
            ratio = (rows[ri] + cols[ci]) / (e * n / 2)
            twist = rows[ri] / max(cols[ci], 1e-12)
            second_r = sorted(rows)[-2] / max(rows[ri], 1e-12)
            second_c = sorted(cols)[-2] / max(cols[ci], 1e-12)
            if ratio > 0.6 and 0.16 < twist < 6.3 and second_r < 0.1 and second_c < 0.1:
                d = DTMF_KEYS[ri][ci]
        if d is not None and d == prev:
            run += 1
            if run == 2:
                out.append(d)
        else:
            run = 1 if d is not None else 0
        prev = d
    return "".join(out)
