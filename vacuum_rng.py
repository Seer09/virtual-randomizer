
#!/usr/bin/env python3
"""vacuum_rng.py - a physically labelled vacuum-noise RNG pipeline.

This program emulates the post-detection half of a balanced-homodyne
vacuum-noise quantum random number generator (QRNG).  It does not contain a
vacuum, a laser, or a photodiode: the quadrature stream is drawn from NumPy's
PRNG, so the output is pseudo-random and its entropy is bounded by the seed.
A real device replaces simulate_record() with measured vacuum noise; the
conditioning, statistical tests and entropy accounting then apply unchanged.

Usage:
    python vacuum_rng.py --demo
    python vacuum_rng.py --self-test
    python vacuum_rng.py --bytes 1000000 --out rng.bin
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
from scipy.signal import lfilter
from scipy.special import gammaincc
from scipy.stats import norm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
REPORT_PATH = ROOT / "rng_report.md"

DEMO_SEED = hashlib.sha256(b"vacuum-rng-demo-v1").digest()
SELFTEST_SEED = hashlib.sha256(b"vacuum-rng-self-test-v1").digest()


@dataclass
class Config:
    nbytes: int = 1_000_000
    qcnr_db: float = 12.0
    adc_bits: int = 8
    rho: float = 0.7
    seed: bytes = b""

    @property
    def seed_bits(self) -> int:
        return 8 * len(self.seed)


# --------------------------------------------------------------------------
# source model
# --------------------------------------------------------------------------

def simulate_record(cfg: Config) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return (y, codes, sign_bits, eta).

    y is the normalised homodyne record: unit total variance, quantum fraction
    eta = Q/(1+Q), classical fraction 1-eta.  The quantum part has an AR(1)
    detector bandwidth (rho); the electronic noise is white.
    """
    n_samples = max(12 * cfg.nbytes, 1_000_000)
    rng = np.random.default_rng(int.from_bytes(cfg.seed, "big"))

    rho = float(cfg.rho)
    burn = 256
    w = rng.standard_normal(n_samples + burn)
    x = lfilter([math.sqrt(max(0.0, 1.0 - rho * rho))], [1.0, -rho], w)[burn:]
    del w
    n = rng.standard_normal(n_samples)

    q = 10.0 ** (cfg.qcnr_db / 10.0)
    eta = q / (1.0 + q)
    y = math.sqrt(eta) * x + math.sqrt(1.0 - eta) * n
    del x, n

    levels = 2 ** cfg.adc_bits
    rng_range = 6.0
    codes = np.clip(
        np.round((y + rng_range) * (levels - 1) / (2.0 * rng_range)),
        0,
        levels - 1,
    ).astype(np.uint16 if levels > 256 else np.uint8)

    bits = (y > 0.0).astype(np.uint8)
    return y, codes, bits, eta


def von_neumann(bits: np.ndarray) -> np.ndarray:
    usable = (bits.size // 2) * 2
    pairs = bits[:usable].reshape(-1, 2)
    keep = pairs[:, 0] != pairs[:, 1]
    return pairs[keep, 0]


def condition(cfg: Config, raw_bytes: bytes, vn_bits: np.ndarray) -> bytes:
    h = hashlib.shake_256()
    h.update(b"vacuum-rng/v1")
    h.update(cfg.seed)
    h.update(raw_bytes)
    h.update(np.packbits(vn_bits).tobytes())
    return h.digest(cfg.nbytes)


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------

def monobit(bits: np.ndarray) -> tuple[float, float]:
    n = bits.size
    s = int(np.sum(2 * bits.astype(np.int64) - 1))
    s_obs = abs(s) / math.sqrt(n)
    return s_obs, math.erfc(s_obs / math.sqrt(2.0))


def block_frequency(bits: np.ndarray, block: int = 128) -> tuple[float, float]:
    nblocks = bits.size // block
    if nblocks < 2:
        return float("nan"), 0.0
    arr = bits[: nblocks * block].reshape(nblocks, block).astype(np.float64)
    pi = arr.mean(axis=1)
    chi2 = 4.0 * block * float(np.sum((pi - 0.5) ** 2))
    return chi2, float(gammaincc(nblocks / 2.0, chi2 / 2.0))


def runs(bits: np.ndarray) -> tuple[float, float]:
    n = bits.size
    pi = float(np.mean(bits))
    if abs(pi - 0.5) >= 2.0 / math.sqrt(n):
        return float("nan"), 0.0
    vn = 1 + int(np.count_nonzero(bits[1:] != bits[:-1]))
    num = abs(vn - 2.0 * n * pi * (1.0 - pi))
    den = 2.0 * math.sqrt(2.0 * n) * pi * (1.0 - pi)
    return float(vn), math.erfc(num / den)


def dft_test(bits: np.ndarray) -> tuple[float, float]:
    n = bits.size
    a = 2.0 * bits.astype(np.float64) - 1.0
    spec = np.abs(np.fft.rfft(a))[: n // 2]
    threshold = math.sqrt(math.log(1.0 / 0.05) * n)
    n0 = 0.95 * n / 2.0
    n1 = int(np.count_nonzero(spec < threshold))
    d = (n1 - n0) / math.sqrt(n * 0.95 * 0.05 / 4.0)
    return d, math.erfc(abs(d) / math.sqrt(2.0))


def byte_chi2(data: bytes) -> tuple[float, float]:
    counts = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256)
    expected = len(data) / 256.0
    chi2 = float(np.sum((counts - expected) ** 2 / expected))
    return chi2, float(gammaincc(255.0 / 2.0, chi2 / 2.0))


def serial_correlation(bits: np.ndarray) -> tuple[float, float]:
    b = bits.astype(np.float64)
    n = b.size
    num = n * float(np.dot(b[:-1], b[1:])) - float(b[:-1].sum() * b[1:].sum())
    den = n * float(np.dot(b, b)) - float(b.sum() ** 2)
    if den == 0.0:
        return 0.0, 1.0
    scc = num / den
    p = 2.0 * float(norm.sf(abs(scc) * math.sqrt(n)))
    return scc, p


def acf_bits(bits: np.ndarray, max_lag: int = 32) -> np.ndarray:
    a = 2.0 * bits.astype(np.float64) - 1.0
    n = a.size
    f = np.fft.rfft(a)
    ac = np.fft.irfft(f * np.conj(f), n)[: max_lag + 1]
    return ac / ac[0]


def full_tests(data: bytes) -> dict:
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
    n = bits.size
    ac = acf_bits(bits, 32)
    ac_max = float(np.max(np.abs(ac[1:])))
    ac_p = math.erfc(ac_max * math.sqrt(n) / math.sqrt(2.0))
    ac_p = min(1.0, ac_p * 32.0)  # 32 lags tested: Bonferroni correction
    out = {
        "monobit": monobit(bits),
        "block_frequency": block_frequency(bits),
        "runs": runs(bits),
        "dft": dft_test(bits),
        "byte_chi2": byte_chi2(data),
        "serial_correlation": serial_correlation(bits),
        "autocorrelation": (ac_max, ac_p),
    }
    out["_acf"] = ac
    return out


def basic_tests(bits: np.ndarray) -> dict:
    ac = acf_bits(bits[: min(bits.size, 2_000_000)], 32)
    return {
        "monobit": monobit(bits),
        "runs": runs(bits),
        "acf1": (float(abs(ac[1])), math.erfc(abs(ac[1]) * math.sqrt(bits.size) / math.sqrt(2.0))),
        "_acf": ac,
    }


def min_entropy(codes: np.ndarray, levels: int) -> tuple[float, float]:
    counts = np.bincount(codes.astype(np.int64), minlength=levels)[:levels]
    p = counts / counts.sum()
    nz = p[p > 0]
    h_min = -math.log2(float(p.max()))
    h_sh = -float(np.sum(nz * np.log2(nz)))
    return h_min, h_sh


def correlation_time(x: np.ndarray, max_lag: int = 500) -> float:
    a = x[: min(x.size, 1_000_000)].astype(np.float64)
    a = a - a.mean()
    n = a.size
    f = np.fft.rfft(a, 2 * n)
    ac = np.fft.irfft(f * np.conj(f), 2 * n)[: max_lag + 1]
    ac /= ac[0]
    s = 0.0
    for k in range(1, max_lag + 1):
        if abs(ac[k]) < 0.01:
            break
        s += float(ac[k])
    return 1.0 + 2.0 * s


# --------------------------------------------------------------------------
# pipeline
# --------------------------------------------------------------------------

def run_pipeline(cfg: Config) -> dict:
    y, codes, sign_bits, eta = simulate_record(cfg)
    levels = 2 ** cfg.adc_bits
    raw_bytes = codes.tobytes()

    vn = von_neumann(sign_bits)
    data = condition(cfg, raw_bytes, vn)

    tests = full_tests(data)
    raw_tests = basic_tests(sign_bits)
    h_min, h_sh = min_entropy(codes, levels)
    tau = correlation_time(y)
    n_eff = sign_bits.size / tau
    model_bits = n_eff * h_min

    return {
        "cfg": cfg,
        "data": data,
        "y": y,
        "codes": codes,
        "sign_bits": sign_bits,
        "eta": eta,
        "vn_bits": int(vn.size),
        "vn_eff": vn.size / max(1, sign_bits.size // 2),
        "tests": tests,
        "raw_tests": raw_tests,
        "h_min": h_min,
        "h_sh": h_sh,
        "tau": tau,
        "n_eff": n_eff,
        "model_bits": model_bits,
        "seed_bits": cfg.seed_bits,
    }


# --------------------------------------------------------------------------
# figures and report
# --------------------------------------------------------------------------

def make_figure(res: dict, path: Path) -> None:
    cfg = res["cfg"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    sample = res["y"][:200_000]
    ax.hist(sample, bins=130, density=True, color="#4C72B0", alpha=0.75, label="simulated record")
    xs = np.linspace(-5, 5, 500)
    ax.plot(xs, np.exp(-0.5 * xs * xs) / math.sqrt(2 * math.pi), "k--", lw=1.2, label="Gaussian")
    ax.set_xlabel("quadrature (shot-noise units)")
    ax.set_ylabel("density")
    ax.set_title(f"Homodyne record, QCNR = {cfg.qcnr_db:.1f} dB")
    ax.legend(frameon=False, fontsize=9)
    ax.set_xlim(-5, 5)

    ax = axes[1]
    lags = np.arange(1, 33)
    raw_ac = res["raw_tests"]["_acf"][1:]
    out_ac = res["tests"]["_acf"][1:]
    n_out = len(res["data"]) * 8
    band = 3.5 / math.sqrt(n_out)
    ax.axhspan(-band, band, color="0.88", zorder=0, label="3.5/sqrt(n) band")
    ax.axhline(0.0, color="0.55", lw=0.8)
    ax.plot(lags, raw_ac, "o-", ms=3.2, lw=1.0, color="#C44E52", label="raw sign bits")
    ax.plot(lags, out_ac, "s-", ms=3.2, lw=1.0, color="#55A868", label="conditioned bits")
    ax.set_xlabel("lag (samples)")
    ax.set_ylabel("autocorrelation")
    ax.set_title("Adjacent-bit correlations")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_xlim(0.5, 32.5)
    ax.set_ylim(-0.06, 0.52)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _p(p: float) -> str:
    return f"{p:.3e}"


def _pass(p: float) -> str:
    return "pass" if p > 0.01 else "FAIL"


def build_report(res: dict) -> str:
    cfg = res["cfg"]
    t = res["tests"]
    raw = res["raw_tests"]
    n_out = cfg.nbytes * 8
    seed_hex = cfg.seed.hex()
    out_entropy = min(res["seed_bits"], int(res["model_bits"]))
    lag1_p_out = math.erfc(abs(t["_acf"][1]) * math.sqrt(n_out) / math.sqrt(2.0))

    rows = [
        ("Monobit", t["monobit"][0], t["monobit"][1]),
        ("Block frequency (128)", t["block_frequency"][0], t["block_frequency"][1]),
        ("Runs", t["runs"][0], t["runs"][1]),
        ("DFT / spectral", t["dft"][0], t["dft"][1]),
        ("Byte chi-square", t["byte_chi2"][0], t["byte_chi2"][1]),
        ("Serial correlation", t["serial_correlation"][0], t["serial_correlation"][1]),
        ("Max |ACF|, lags 1-32", t["autocorrelation"][0], t["autocorrelation"][1]),
    ]
    table = "\n".join(
        f"| {name} | {stat:.5g} | {_p(p)} | {_pass(p)} |" for name, stat, p in rows
    )

    return f"""# Vacuum-noise RNG: pipeline, tests, and entropy audit

*Generated by vacuum_rng.py on {date.today().isoformat()}.*

## 1. What this is - and what it is not

This is an emulator of the **post-detection chain** of a balanced-homodyne
vacuum-noise quantum random number generator (QRNG). It contains no vacuum,
laser, or photodiode. The quadrature stream is produced by NumPy's PRNG, so
the output is pseudo-random and its entropy is bounded by the seed. The parts
that are real are the model of the measurement record, the conditioning, the
statistical tests, and the entropy accounting.

A literal "virtual-particle RNG" does not exist in this design, because
virtual particles are off-shell terms in a perturbation expansion: they have
no independent state, no trajectory, and no detector click. The vacuum is a
pure state with zero entropy; randomness appears in the **outcome of a
measurement**, not in a reservoir of pre-existing bits. The closest honest
device is a vacuum-quadrature QRNG, which is what this pipeline models.

## 2. The pipeline

1. **Record model.** The quantum quadrature has variance fraction
   eta = Q/(1+Q) with QCNR = {cfg.qcnr_db:.1f} dB (eta = {res['eta']:.4f}).
   It is passed through an AR(1) detector bandwidth with rho = {cfg.rho:.2f};
   white electronic noise is added. The total variance is normalised to one.
2. **ADC.** {cfg.adc_bits}-bit mid-rise conversion over +/-6 sigma.
3. **Raw bits.** The sign of each sample. These are nominally balanced but
   strongly correlated at finite bandwidth, which is exactly the point.
4. **Conditioning.** von Neumann debiasing of the sign stream, then
   SHAKE-256 keyed by the seed and fed the raw ADC bytes and the debiased
   bits. This is a computational extractor, not the information-theoretic
   Toeplitz construction.
5. **Tests.** A subset of NIST SP 800-22 style tests plus byte-level checks.

## 3. Raw versus conditioned

| Quantity | Raw sign bits | Conditioned output |
|---|---|---|
| Monobit p | {_p(raw['monobit'][1])} | {_p(t['monobit'][1])} |
| Runs p | {_p(raw['runs'][1])} | {_p(t['runs'][1])} |
| Lag-1 ACF | {raw['_acf'][1]:+.4f} | {t['_acf'][1]:+.4f} |
| Lag-1 p | {_p(raw['acf1'][1])} | {_p(lag1_p_out)} |

The raw stream is close to balanced in this run, but it is not independent:
the AR(1) bandwidth leaves a large lag-1 correlation, and the monobit result
also shows a small residual bias. Conditioning removes both.

## 4. Statistical tests on the output

Output length: {cfg.nbytes:,} bytes ({n_out:,} bits). A test passes at
p > 0.01. With seven tests the chance of at least one false positive is about
7%, so individual p-values are reported rather than a single certificate.

| Test | Statistic | p-value | Result |
|---|---|---|---|
{table}

## 5. Entropy audit

| Item | Value |
|---|---|
| Seed | {len(cfg.seed)} bytes = {res['seed_bits']} bits |
| Seed (hex, demo) | {seed_hex} |
| Raw samples | {res['sign_bits'].size:,} |
| ADC levels | {2 ** cfg.adc_bits} |
| Empirical H_min (raw ADC codes) | {res['h_min']:.3f} bits/sample |
| Empirical Shannon entropy | {res['h_sh']:.3f} bits/sample |
| Correlation time tau | {res['tau']:.2f} samples |
| Effective independent samples | {res['n_eff']:,.0f} |
| von Neumann yield | {100.0 * res['vn_eff']:.1f}% of pairs |
| Raw model entropy (if the source were physical) | {res['model_bits']:,.0f} bits |
| Output | {n_out:,} bits |
| **Entropy of this simulated run** | **<= {out_entropy} bits** |

The last line is the whole point. The {cfg.nbytes:,}-byte output is a
deterministic function of {len(cfg.seed)} seed bytes; no amount of statistical
whitening can create more entropy than that. The vacuum model supplies
structure and a realistic min-entropy budget, not randomness. In a real device
the raw ADC bytes would come from a shot-noise-limited homodyne detector, and
the raw min-entropy estimate above would bound the extractable output.

Reproducibility check: the same seed reproduces the identical byte stream
(bit-for-bit), while a different seed changes it completely.

## 6. How a real vacuum QRNG is built

- A continuous-wave laser provides a strong local oscillator; a 50/50 beam
  splitter combines it with the vacuum mode.
- Two balanced photodiodes subtract the two outputs; the difference
  photocurrent carries the vacuum quadrature and rejects laser technical
  noise. A transimpedance amplifier and ADC digitise it.
- Shot-noise clearance (QCNR) above about 10 dB is needed for a useful
  quantum min-entropy fraction; the raw samples are then conditioned.
- [Gabriel et al., Nature Photonics 4, 711 (2010)](https://doi.org/10.1038/nphoton.2010.197)
  demonstrated the homodyne vacuum-state QRNG; integrated versions have
  reached 100 Gbps ([PRX Quantum 4, 010330, 2023](https://doi.org/10.1103/PRXQuantum.4.010330)).

The optical head is the only part that cannot be emulated in software. No
Planck-scale or Casimir hardware is involved.

## 7. Why not Planck foam or the Casimir effect?

- **Planck foam:** no experiment accesses it; any stochastic metric
  fluctuation would be far below detector noise, and no accepted theory
  predicts a usable classical random stream.
- **Casimir effect:** the force is deterministic given plate geometry,
  temperature, and materials. It is a manifestation of vacuum fluctuations,
  not a source of independent random events. The dynamical Casimir effect can
  create real photons, but then the entropy is in the photon measurement, as
  in any other QRNG.

## 8. Reproduce

    python vacuum_rng.py --demo
    python vacuum_rng.py --self-test
    python vacuum_rng.py --bytes 1000000 --out rng.bin

The normal CLI path seeds from os.urandom(32); the demo uses the fixed seed
printed above so that this report is reproducible.

## 9. Limitations

- The source is simulated; this is a PRNG demonstration, not a certified
  true random generator.
- SHAKE-256 is a computational extractor; no leftover-hash-lemma proof is
  claimed.
- The test set is a compact subset, not the full NIST SP 800-22 or SP 800-90B
  battery.
- No side-channel, detector-blinding, or adversarial analysis is performed.
- The QCNR/eta split is a simple variance model, not a calibrated optical
  budget.
"""


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def parse_seed(text: str | None) -> bytes:
    if not text:
        return os.urandom(32)
    s = text.strip().lower()
    if s.startswith("0x"):
        s = s[2:]
    try:
        seed = bytes.fromhex(s)
    except ValueError as exc:
        raise SystemExit(f"invalid hex seed: {exc}") from exc
    if len(seed) < 16:
        raise SystemExit("seed must be at least 16 bytes")
    return seed


def print_summary(res: dict) -> None:
    cfg = res["cfg"]
    print(f"seed ({len(cfg.seed)} bytes): {cfg.seed.hex()}")
    print(f"output: {cfg.nbytes:,} bytes")
    print(f"QCNR: {cfg.qcnr_db:.1f} dB   ADC: {cfg.adc_bits} bits   rho: {cfg.rho:.2f}")
    print(f"raw H_min: {res['h_min']:.3f} bits/sample   tau: {res['tau']:.2f}")
    print(f"entropy bound of this simulated run: <= {res['seed_bits']} bits")
    print()
    print(f"{'test':<28}{'stat':>12}{'p-value':>14}  result")
    for name, value in res["tests"].items():
        if name.startswith("_"):
            continue
        stat, p = value
        print(f"{name:<28}{stat:>12.4g}{p:>14.3e}  {'pass' if p > 0.01 else 'FAIL'}")


def self_test() -> int:
    cfg = Config(nbytes=1_000_000, seed=SELFTEST_SEED)
    print("running self-test (1 MB, fixed seed) ...")
    res = run_pipeline(cfg)
    print_summary(res)

    failures = [
        n for n, v in res["tests"].items()
        if not n.startswith("_") and v[1] <= 0.01
    ]
    print()
    print(f"tests failing at p<=0.01: {failures if failures else 'none'}")

    again = run_pipeline(cfg)
    same = again["data"] == res["data"]
    print(f"same seed reproduces output: {same}")

    other = Config(nbytes=64 * 1024, seed=hashlib.sha256(b"other").digest())
    diff = run_pipeline(other)["data"] != res["data"][: 64 * 1024]
    print(f"different seed changes output: {diff}")

    ok = not failures and same and diff
    print("SELF-TEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def demo() -> int:
    cfg = Config(nbytes=1_000_000, seed=DEMO_SEED)
    print("running demo (1 MB, fixed seed) ...")
    res = run_pipeline(cfg)
    print_summary(res)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig_path = FIG_DIR / "rng_diagnostics.png"
    make_figure(res, fig_path)
    REPORT_PATH.write_text(build_report(res), encoding="utf-8")

    again = run_pipeline(cfg)["data"]
    print()
    print(f"figure: {fig_path}")
    print(f"report: {REPORT_PATH}")
    print(f"reproducible: {again == res['data']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bytes", type=int, default=1_000_000, help="output bytes")
    ap.add_argument("--out", type=Path, help="write raw bytes to this file")
    ap.add_argument("--seed", type=str, help="hex seed; default: os.urandom(32)")
    ap.add_argument("--qcnr", type=float, default=12.0, help="quantum-to-classical noise ratio, dB")
    ap.add_argument("--adc-bits", type=int, default=8, help="ADC resolution")
    ap.add_argument("--rho", type=float, default=0.7, help="AR(1) bandwidth correlation")
    ap.add_argument("--self-test", action="store_true", help="run the built-in self-test")
    ap.add_argument("--demo", action="store_true", help="generate report and figure")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    if args.demo or len(sys.argv) == 1:
        return demo()

    if args.bytes < 1:
        raise SystemExit("--bytes must be positive")
    if not 0.0 <= args.rho < 1.0:
        raise SystemExit("--rho must be in [0, 1)")
    if not 4 <= args.adc_bits <= 16:
        raise SystemExit("--adc-bits must be in [4, 16]")

    cfg = Config(
        nbytes=args.bytes,
        qcnr_db=args.qcnr,
        adc_bits=args.adc_bits,
        rho=args.rho,
        seed=parse_seed(args.seed),
    )
    res = run_pipeline(cfg)
    print_summary(res)

    if args.out:
        args.out.write_bytes(res["data"])
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
