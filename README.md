# Virtual-Randomizer

A reproducible emulator of the **post-detection chain** of a balanced-homodyne vacuum-noise quantum random number generator (QRNG).

The program models a shot-noise-limited homodyne record, digitises it, extracts sign bits, conditions them with von Neumann debiasing plus SHAKE-256, and runs a compact statistical and min-entropy audit. It is a software model of the signal path, not a physical random-number source.

> **Entropy warning:** the quadrature stream is drawn from NumPy's PRNG. The output is deterministic given the seed, so the entropy of a simulated run is bounded by the seed (256 bits in the demo), not by the output length.

## What it does

- Models a quantum quadrature with a chosen quantum-to-classical noise ratio (QCNR) and AR(1) detector bandwidth.
- Adds white electronic noise and performs a mid-rise ADC conversion.
- Uses the sample sign as a raw bit, then applies von Neumann debiasing and a SHAKE-256 extractor keyed by the seed.
- Runs monobit, block-frequency, runs, DFT, byte chi-square, serial-correlation, and autocorrelation tests.
- Reports empirical min-entropy, Shannon entropy, correlation time, effective sample count, and the seed-bounded entropy of the simulated output.
- Produces a report and diagnostic figure from a fixed demo seed.

## Results

Demo configuration: 1 MB output, 12.0 dB QCNR, 8-bit ADC, AR(1) correlation 0.70.

| Check | Raw sign bits | Conditioned output |
|---|---:|---:|
| Monobit p-value | 2.363e-03 | 0.5516 |
| Runs p-value | 0.000e+00 | 0.4518 |
| Lag-1 autocorrelation | +0.4579 | -0.0003 |

All seven output tests pass at p > 0.01 in the demo run.

| Entropy audit | Value |
|---|---:|
| Seed | 32 bytes = 256 bits |
| Raw ADC min-entropy | 5.737 bits/sample |
| Correlation time | 5.33 samples |
| Effective independent samples | 2,250,690 |
| von Neumann yield | 27.1% of pairs |
| Raw model entropy (if the source were physical) | 12,911,397 bits |
| Output | 8,000,000 bits |
| Entropy of this simulated run | <= 256 bits |

The last row is the point: statistical whitening cannot create entropy that the seed does not contain.

## Quick start

Python 3.11 or newer is required. Run these commands from the repository root.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python vacuum_rng.py --self-test
python vacuum_rng.py --demo
```

On Linux or macOS, activate with `source .venv/bin/activate`.

`--self-test` checks the statistical gates, fixed-seed reproducibility, and seed sensitivity. `--demo` regenerates `rng_report.md` and `figures/rng_diagnostics.png`.

## Generate bytes

```powershell
python vacuum_rng.py --bytes 1000000 --out rng.bin
python vacuum_rng.py --bytes 1000000 --seed 00112233445566778899aabbccddeeff --out rng.bin
```

Without `--seed`, the normal CLI path draws a fresh 32-byte seed from `os.urandom`. A supplied seed must be at least 16 bytes of hex.

### Options

| Option | Meaning |
|---|---|
| `--bytes N` | output size in bytes |
| `--out PATH` | write the conditioned bytes to a file |
| `--seed HEX` | fixed seed; at least 16 bytes |
| `--qcnr DB` | quantum-to-classical noise ratio in dB |
| `--adc-bits N` | ADC resolution, 4-16 bits |
| `--rho R` | AR(1) bandwidth correlation, 0 <= R < 1 |
| `--self-test` | run validation checks and exit |
| `--demo` | regenerate report and figure |

## What this is not

- It is not a physical vacuum, laser, or photodiode.
- It is not a certified true random number generator.
- The extractor is computational, not an information-theoretic leftover-hash construction.
- The test set is a compact subset of NIST SP 800-22-style tests, not the full battery or SP 800-90B.
- No side-channel, detector-blinding, or adversarial analysis is included.

A real device replaces the simulated record with measured shot noise; the conditioning, tests, and entropy accounting then apply unchanged. The optical head is the only part that cannot be emulated in software.

## Repository layout

```text
vacuum_rng.py              pipeline, tests, report, CLI
rng_report.md              generated audit
figures/rng_diagnostics.png
requirements.txt           runtime dependencies
.github/workflows/ci.yml   test and demo workflow
```

Generated figures and the audit are committed so the repository is readable without running the code.

## Validation

CI runs on Python 3.12 and 3.13. It compiles the script, runs `--self-test`, generates the demo report and figure, and performs a CLI byte-output smoke test.

Locally:

```powershell
python vacuum_rng.py --self-test
```

## License

MIT. See `LICENSE`.