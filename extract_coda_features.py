#!/usr/bin/env python3
"""
5 coda features, ported from MATLAB (makeCs/Ae/Rt/FS/Dp).
Runs on RAW audio with a MATLAB-style peak envelope and a linspace freq axis, kept 1:1 with the .m files.
"""

import logging
import numpy as np
import scipy.io.wavfile as wavfile
from scipy.signal import find_peaks
from scipy.interpolate import CubicSpline


logger = logging.getLogger(__name__)


def matlab_envelope_peak(x):
    # x: 1-D signal
    # returns: upper envelope, same length as x
    ax = np.abs(x)
    pk, _ = find_peaks(ax)               

    if len(pk) < 2:
        return ax                        # too few peaks to interpolate -> just hand back |x|

    xi = list(pk)
    yv = list(ax[pk])
    if pk[0] != 0:                       
        xi = [0] + xi
        yv = [ax[0]] + yv
    if pk[-1] != len(x) - 1:            
        xi = xi + [len(x) - 1]
        yv = yv + [ax[-1]]

    xi = np.array(xi)
    yv = np.array(yv)

    if len(xi) >= 4:
        env = CubicSpline(xi, yv)(np.arange(len(x)))
    else:
        env = np.interp(np.arange(len(x)), xi, yv)

    return np.maximum(env, 0)            # an envelope can't go negative


def normalized_cross_correlation_matlab(data, ref, fft_flag=True, norm_flag=True):
    # data, ref: 1-D signals;  fft_flag / norm_flag: the two NormCorrVer0 switches
    # returns: real, energy-normalized cross-correlation
    data = np.array(data).flatten().astype(np.float64)
    ref = np.array(ref).flatten().astype(np.float64)

    k = np.sqrt(np.sum(ref * np.conj(ref)))
    nr = len(ref)
    nd = len(data)

    i0 = nr - 1
    i1 = nd + nr - 2

    if fft_flag:
        nfft = 2 ** int(np.ceil(np.log2(nr + nd - 1)))   
        # corr = ifft( fft(data) .* fft(conj(flip(ref))) )
        df = np.fft.fft(data, nfft)
        rf = np.fft.fft(np.conj(np.flip(ref)), nfft)
        full = np.fft.ifft(df * rf)
        c = full[i0:i1 + 1]                              # keep only the useful chunk

        if norm_flag:
            # pad with zeros so the running-energy window has room either side
            xp = np.concatenate([np.zeros(nr - 1), data, np.zeros(nr)])
            s2 = np.sum(np.abs(xp[i0:i0 + nr]) ** 2)     # energy in the first window

            cn = np.zeros_like(c, dtype=np.complex128)
            for n in range(len(c)):
                j = i0 + n
                cn[n] = c[n] / np.sqrt(s2) if s2 > 0 else 0
                if j + nr < len(xp):
                    s2 = s2 + np.abs(xp[j + nr]) ** 2 - np.abs(xp[j]) ** 2
                    s2 = max(s2, 0)                     
            c = cn

    if norm_flag and k > 0:
        c = c / k
    return np.real(c)


def make_cs_exact(clicks):
    # clicks: list of click waveforms
    # returns: Cs (float) - click-shape coherence
    n = len(clicks)
    if n < 2:
        return 0.0

    m = np.eye(n)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            a = clicks[i]
            b = clicks[j]
            L = min(len(a), len(b))      # compare over the shorter of the two
            if L == 0:
                continue
            cc = normalized_cross_correlation_matlab(a[:L], b[:L], True, True)
            m[i, j] = np.max(np.abs(cc))  # best alignment score between click i and j

    try:
        lam = np.max(np.real(np.linalg.eigvals(m)))     # dominant eigenvalue
        return float(lam * np.sum(m) / n / (n - 1))
    except Exception:
        return 0.0


def make_ae_exact(clicks):
    # clicks: list of click waveforms
    # returns: Ae (float) - how even the click amplitudes are
    if len(clicks) < 2:
        return 0.0

    amps = [np.max(w) for w in clicks if len(w) > 0]    # signed peak of each click
    if len(amps) < 2:
        return 0.0

    amps = np.array(amps)
    n = len(amps)
    s = np.sum(amps)
    s2 = np.sum(amps ** 2)
    if s2 == 0:
        return 0.0
    return float(s ** 2 / n / s2)        # the evenness ratio


def make_rt_exact(times):
    # times: click onset times in seconds
    # returns: Rt (float) in [0,1] - rhythm regularity
    if len(times) < 3:
        return 0.0
    times = np.array(times)

    dt = np.diff(times)                  # inter-click intervals
    if len(dt) < 2:
        return 0.0
    ddt = np.diff(dt)
    mu = np.mean(dt)
    if mu <= 0:
        return 0.0
    return float(np.mean(np.exp(-np.abs(ddt / mu))))


def make_fs_exact(clicks, fs, f1=2000, f2=12000):
    # clicks: list of waveforms;  fs: sample rate;  f1,f2: band edges in Hz
    # returns: FS (float) - share of spectral energy that lands in the f1..f2 band
    if len(clicks) == 0:
        return 0.0

    n = max(len(w) for w in clicks)      # everything gets zero-padded up to this length
    if n == 0:
        return 0.0

    faxis = np.linspace(-fs / 2, fs / 2, n)
    lo = np.argmin(np.abs(faxis - f1))
    hi = np.argmin(np.abs(faxis - f2))

    mag = np.zeros(n)
    cnt = 0
    for w in clicks:
        if len(w) == 0:
            continue
        if len(w) < n:
            p = np.zeros(n)
            p[:len(w)] = w
            w = p
        mag = mag + np.abs(np.fft.fftshift(np.fft.fft(w)))
        cnt += 1

    if cnt == 0:
        return 0.0
    mag = mag / cnt                      # mean magnitude spectrum

    half = int(np.ceil(n / 2)) - 1       # index where the positive half starts (0-indexed)
    band = np.sum(mag[lo:hi + 1] ** 2)   # energy inside the comm band
    tot = np.sum(mag[half:] ** 2)        # energy across the whole positive side
    if tot == 0:
        return 0.0
    return float(band / tot)


def make_dp_exact(clicks, fs, t1=0.001, t2=0.003):
    # clicks: list of waveforms;  fs: sample rate;  t1,t2: decay window in seconds
    # returns: Dp (float) - mean fraction of envelope energy inside the t1..t2 window
    if len(clicks) == 0:
        return 0.0

    fr = []
    for w in clicks:
        if len(w) == 0:
            continue
        env = matlab_envelope_peak(w)
        # MATLAB-style rounding (.5 rounds up), then clamp into a valid range
        a = int(t1 * fs + 0.5)
        b = int(t2 * fs + 0.5)
        a = max(0, min(a, len(env) - 1))
        b = max(a, min(b, len(env) - 1))
        tot = np.sum(env)
        if tot > 0:
            fr.append(np.sum(env[a:b + 1]) / tot)   # early-window energy / total energy

    if len(fr) == 0:
        return 0.0
    return float(np.mean(fr))


def load_audio_raw(path):
    # path: wav file
    # returns: (audio as float64 in [-1,1], sample rate)
    fs, x = wavfile.read(path)
    if x.ndim > 1:
        x = x[:, 0]                      # first channel only

    if x.dtype == np.int16:
        x = x.astype(np.float64) / 32768.0
    elif x.dtype == np.int32:
        x = x.astype(np.float64) / 2147483648.0
    elif x.dtype == np.float32:
        x = x.astype(np.float64)
    elif x.dtype == np.float64:
        pass
    else:
        x = x.astype(np.float64)
        if np.max(np.abs(x)) > 1:
            x = x / np.max(np.abs(x))
    return x, fs


def extract_clicks_from_audio(audio, fs, click_len=0.02):
    # audio, fs: signal + rate;  click_len: clip length per click in seconds
    # returns: (list of click waveforms, list of click times)
    win = int(0.001 * fs)                # 1 ms energy window
    hop = max(1, int(0.0001 * fs))       # 0.1 ms hop

    e = []
    for i in range(0, len(audio) - win, hop):
        e.append(np.sum(audio[i:i + win] ** 2))   # short-time energy
    if len(e) == 0:
        return [], []

    e = np.array(e)
    if np.max(e) == 0:
        return [], []
    e = e / np.max(e)                    # normalise to [0,1]

    thr = np.mean(e) + 1.5 * np.std(e)   # a peak has to clear mean + 1.5 sigma
    gap = max(1, int(0.025 * fs / hop))  # clicks must sit at least 25 ms apart
    pk, _ = find_peaks(e, height=thr, distance=gap)

    times = pk * hop / fs                # peak index -> seconds

    clicks = []
    keep = []
    ns = int(click_len * fs) + 1
    for t in times:
        s = int(round(t * fs))
        en = s + ns - 1
        if s >= 0 and en < len(audio):
            clicks.append(audio[s:en + 1])   # +1 so the end sample is included
            keep.append(t)
    return clicks, keep


def extract_all_features_exact(path):
    # path: wav file
    # returns: dict(Cs,Ae,Rt,Fs,Dp,n_clicks), or None if <3 clicks / on error
    try:
        audio, fs = load_audio_raw(path)
        clicks, times = extract_clicks_from_audio(audio, fs, click_len=0.02)
        if len(clicks) < 3:
            return None                  # need a handful of clicks for the stats to mean anything
        return {
            'Cs': make_cs_exact(clicks),
            'Ae': make_ae_exact(clicks),
            'Rt': make_rt_exact(times),
            'Fs': make_fs_exact(clicks, fs, f1=2000, f2=12000),
            'Dp': make_dp_exact(clicks, fs, t1=0.001, t2=0.003),
            'n_clicks': len(clicks),
        }
    except Exception as e:
        logger.error(f"Error extracting features: {e}")
        # print(f"Error extracting features: {e}")
        return None


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    import sys

    if len(sys.argv) > 1:
        wav_path = sys.argv[1]
        logger.info(f"Extracting features from: {wav_path}")
        # print(f"Extracting features from: {wav_path}")
        feats = extract_all_features_exact(wav_path)
        if feats:
            logger.info(f"  Cs: {feats['Cs']:.4f}")
            # print(f"  Cs: {feats['Cs']:.4f}")
            logger.info(f"  Ae: {feats['Ae']:.4f}")
            # print(f"  Ae: {feats['Ae']:.4f}")
            logger.info(f"  Rt: {feats['Rt']:.4f}")
            # print(f"  Rt: {feats['Rt']:.4f}")
            logger.info(f"  FS: {feats['Fs']:.4f}")
            # print(f"  FS: {feats['Fs']:.4f}")
            logger.info(f"  Dp: {feats['Dp']:.4f}")
            # print(f"  Dp: {feats['Dp']:.4f}")
            logger.info(f"  n_clicks: {feats['n_clicks']}")
            # print(f"  n_clicks: {feats['n_clicks']}")
        else:
            logger.info("  Failed (fewer than 3 clicks detected)")
            # print("  Failed (fewer than 3 clicks detected)")
    else:
        logger.info("Usage: python3 extract_coda_features.py <wav_file>")
        # print("Usage: python3 extract_coda_features.py <wav_file>")
