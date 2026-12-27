# CoReNav: Counterfactual Recovery of Trustworthy Positioning Under GNSS Spoofing

Code, configurations, trained models, per-epoch run logs, and aggregated results for the paper

> D. Vasan, M. Hammoudeh, and Y. Xue, "Counterfactual Recovery of Trustworthy Positioning Under GNSS Spoofing for Autonomous IoT Systems," *IEEE Internet of Things Journal*, under review.

CoReNav models the navigation stack of an autonomous IoT platform (GNSS receiver, IMU, wheel odometer) as a physics-informed neural structural causal model (SCM) and treats spoofing as an intervention on the signal mechanisms of the spoofed satellites. During an attack it answers a counterfactual question: *which position would the receiver have reported, for the motion actually performed, had the spoofer never transmitted?* It

1. localizes the spoofed channels with a mechanism-shift test referenced to an inertial-only prediction,
2. recovers the counterfactual solution by abduction, action and prediction,
3. certifies it with an inertially anchored protection level, or abstains, and
4. selects the mitigation action (counterfactual recovery, inertial fallback, safe stop) counterfactually.

This repository reproduces every table and figure of the experimental study (Sections V and VI of the paper). It ships the aggregated results and the per-epoch logs of all 179 runs, so the paper's numbers can be checked, and the aggregation repeated, without re-running any experiment (see [Verify the paper's numbers](#verify-the-papers-numbers-without-re-running)).

---

## Contents

- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Data](#data)
- [Experimental setup](#experimental-setup)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Verify the paper's numbers without re-running](#verify-the-papers-numbers-without-re-running)
- [Which script produces which result](#which-script-produces-which-result)
- [Tests](#tests)
- [Notes and known limitations](#notes-and-known-limitations)
- [Citation and license](#citation-and-license)

---

## Repository layout

```
CoReNav/
├── corenav/                  Python package (the method and the baselines)
│   ├── io/                   readers for GNSS-SDR dumps and RINEX 3 files
│   ├── models/               closed-form GPS models m^ι(x, ξ^s), ephemeris, residuals, conditional normalizing flows g_θ
│   ├── nav/                  strapdown INS, tightly coupled error-state EKF Π, single-point positioning
│   ├── detect/               mechanism-shift test (per-satellite and joint CUSUM, k0 latching, attribution)
│   ├── recover/              counterfactual recovery: abduction, do(A = ∅), prediction
│   ├── certify/              innovation test, ζ_det, protection level, consistency test
│   ├── baselines/            Unprot., Gating, RAIM-FDE, RAIM-INS (INS-FB lives in scripts/run_p1.py)
│   ├── sim/                  IMU/odometry synthesis, adaptive attack profiles, synthetic GPS for tests
│   └── paths.py              data and output locations (environment variables)
├── configs/                  filter tuning, flow architecture, IMU grade (datasheet values), measured attack onsets, GNSS-SDR template
├── scripts/                  entry points (preprocessing, training, runs, aggregation, validation)
├── experiments/              one folder per experimental step, with job lists and run scripts
│   ├── 01_preprocess/        TEXBAT download, GNSS-SDR, onsets, dynamic reference trajectory
│   ├── 02_train_flows/       residual flows on attack-free data
│   ├── 03_calibrate_detector/ attack-free statistics for the detector thresholds
│   ├── 04_P1_texbat/         Protocol P1: the eight TEXBAT scenarios (50 runs)
│   ├── 05_P2_adaptive/       Protocol P2: six adaptive attack profiles (36 runs)
│   ├── 06_ablation/          ablations (87 runs)
│   ├── 07_latency/           per-epoch latency (6 runs)
│   ├── 08_aggregate_and_figures/  tables and figures from the run logs
│   └── run_jobs.sh           runs a job list locally or on SLURM
├── models/flows/             trained flows used in the paper (cleanStatic/cleanDynamic, L = 5 and L = 0)
├── runs/                     per-epoch logs of the 179 runs reported in the paper (*.parquet, 253 MB)
├── results/                  aggregated results behind every table and figure of the paper
├── figures/                  plot_results.py and the paper's result figures
├── tests/                    unit tests (55)
├── data/fetch_texbat.sh      resumable download of TEXBAT
├── environment.yml           Python environment
└── environment-gnsssdr.yml   GNSS-SDR environment
```

---

## Installation

Linux, Python 3.11. All experiments run on a single CPU core; no GPU is needed.

```bash
git clone https://github.com/danishwasan/CoReNav.git
cd CoReNav
conda env create -f environment.yml          # Python environment "corenav"
conda env create -f environment-gnsssdr.yml  # GNSS-SDR 0.0.21, only for step 1
conda activate corenav
export PYTHONNOUSERSITE=1                    # keep ~/.local packages from shadowing the env
python -m pytest -q tests/                   # 55 tests; those that need the processed cleanStatic data are skipped without it
```

GNSS-SDR is kept in its own environment so that its GNU Radio stack cannot conflict with PyTorch. `scripts/run_gnsssdr.sh` looks for it in `$GNSSSDR_ENV` (default `~/.conda/envs/gnsssdr`).

### Data and output locations

| Variable | Content | Default |
|---|---|---|
| `TEXBAT_RAW` | raw TEXBAT recordings (`*.bin`, ~430 GB) | `~/Datasets/TEXBAT` |
| `CORENAV_OBS` | GNSS-SDR outputs and per-run logs (`*.parquet`, ~2 GB) | `~/Datasets/TEXBAT_obs` |
| `CORENAV_FLOWS` | trained flows | `models/flows/` of this repository |
| `CORENAV_RESULTS` | aggregated CSV files | `results/` of this repository |
| `CORENAV_PYTHON` | interpreter used by the run scripts | `python` |

---

## Data

### TEXBAT

The [Texas Spoofing Test Battery](https://rnl-data.ae.utexas.edu/datastore/texbat/) (Humphreys et al., ION GNSS 2012) contains GPS L1 C/A RF recordings at 25 MS/s (complex int16): two attack-free recordings and eight spoofing scenarios that replay them as the authentic signal.

| Recording | Type | Authentic stream | Attack |
|---|---|---|---|
| `cleanStatic` | attack-free, static | – | – |
| `cleanDynamic` | attack-free, vehicle | – | – |
| `ds1` | static | cleanStatic | switch |
| `ds2` | static | cleanStatic | overpowered time push (10 dB) |
| `ds3` | static | cleanStatic | matched-power time push (1.3 dB) |
| `ds4` | static | cleanStatic | matched-power position push (0.4 dB) |
| `ds5` | dynamic | cleanDynamic | overpowered time push (9.9 dB) |
| `ds6` | dynamic | cleanDynamic | matched-power position push (0.8 dB) |
| `ds7` | static | cleanStatic | matched-power time push, carrier-phase aligned |
| `ds8` | static | cleanStatic | ds7 + zero-delay security code estimation and replay |

Because each scenario replays a clean recording, the clean recording is the counterfactual ground truth. `data/fetch_texbat.sh` downloads everything (resumable, md5-checked). The recordings are not redistributed here.

### Attack onsets

TEXBAT does not publish the onset times. They were measured against the clean recordings (`scripts/measure_onsets.py`: C/N0 spread, per-satellite pseudorange and Doppler differences) and are stored with the method and the evidence in `configs/onsets.yaml`. They lie 100.0–118.7 s into the files.

### Inertial and odometric data

TEXBAT has no IMU or odometer data. Both are synthesized (`corenav/sim/imu.py`) along the reference trajectory: the surveyed static antenna position (median SPP, `configs/flows.yaml`) or, for the dynamic recording, a reference trajectory built from the clean recording itself with TDCP steps and an RTS smoother (`scripts/make_reference_traj.py`). The error model is the Murata SCHA63T-K03 industrial MEMS IMU: the noise densities, bias instabilities and offsets in `configs/imu_grades.yaml` are taken from its datasheet (Doc. No. 8019, Rev. 1), and the simulator refuses to run with an unverified value. The bias correlation time (300 s) and the odometer noise (0.05 m/s), which the datasheet does not give, are set in the run scripts (`TEST_OVERRIDES`) as stated in the paper. The development log mentioned in some code comments is not part of this repository.

### Avoiding leakage

The flows are trained on the clean recordings up to 80 s (static) and 97 s (dynamic) into the file. Every scenario is evaluated only after these instants, and each cut precedes the earliest attack onset by at least W = 50 epochs, so no authentic segment seen in training is used for testing.

---

## Experimental setup

### Protocols

- **P1 – real attacks (TEXBAT).** CoReNav and all baselines run on the eight scenarios and on the two clean recordings, five seeds each (seeds drive the particle filter and the synthesized sensor noise).
- **P2 – adaptive attacks.** Six attack profiles are injected into the observables of both clean recordings at file time 150 s, three seeds each. The attacker shifts code, carrier and Doppler consistently (a carrier-aligned spoofer); the residuals are those of the real signals, so no data generated by the learned model enters the evaluation. In file names and in `corenav/sim/attacks.py` this protocol is called `p3` (an earlier numbering).

| # | Profile (`--attack`) | Description |
|---|---|---|
| 1 | `position_push` | consistent position push on all satellites, 1 m/s |
| 2 | `time_push` | consistent time push on all satellites, 1 m/s |
| 3 | `meaconing` | common delay of 300 m with the geometry of a re-broadcast antenna 300 m away |
| 4 | `subset` | position push on half of the satellites |
| 5 | `inertia_drift` | horizontal offset equal to the one-sigma envelope of the inertial solution since the onset |
| 6 | `defense_aware` | white-box attacker that maximizes the shift of the trusted filter while staying below its tests |

- **Ablation.** Variants on seed 0: without temporal context in the flows (`--flows-L0`), without re-filtering from k0 (`--no-refilter`), without latching (`--no-latch`), without attribution (`--no-attribution`), without the consistency test (`--no-consistency`), white residuals instead of flows (`--residuals white`), the per-epoch protection level and no certification (computed in aggregation).
- **Latency.** Wall-clock time of the online phase per epoch on one CPU core, for N_p = 50, 100, 200, 400 particles.

### Baselines

All baselines share the same observables, synthesized IMU/odometry and navigation filter Π (`corenav/baselines/classic.py`, `scripts/run_p1.py`):

| Name | Description |
|---|---|
| Unprot. | Π on all observables, no check |
| Gating | per-observable χ²₁ innovation gate |
| RAIM-FDE | Π on the satellites kept by snapshot pseudorange RAIM with fault detection and exclusion |
| RAIM-INS | innovation-based FDE in the inertially coupled filter |
| INS-FB | inertial fallback: the inertial prediction from k0 while the shift test is in alarm, Π otherwise |

### Main settings (defaults of `scripts/run_p1.py`)

| Component | Setting |
|---|---|
| Receiver | GNSS-SDR 0.0.21, GPS L1 C/A, 10 Hz observables (`configs/gnsssdr/texbat.conf.in`) |
| Observables | pseudorange, pseudorange rate, time-differenced carrier phase, C/N0; C/N0 floor 35 dB-Hz, carrier-lock floor 0.85 |
| Filter Π | tightly coupled error-state EKF (`configs/ekf.yaml`) |
| Flows | one conditional flow per observable type: affine layer + 3 rational-quadratic spline layers, 8 bins, MLPs with 64 hidden units, L = 5 lagged residuals (`configs/flows.yaml`) |
| Shift test | W = 50, κ0 = 1.5, τ0 = 10, τ = 50, τ_J = 35 (static) / 70 (dynamic), CUSUM clipping α_c = 10⁻³ on dynamic data |
| Recovery | N_p = 100 particles |
| Certification | P_IR = 10⁻³ per epoch, innovation-test false-alarm rate 10⁻³ (τ_T calibrated on attack-free data), alert limits 5, 10, 20 m |
| Response | switching cost γ = 1, safe-stop cost 100 m² |

### Metrics

Horizontal RMSE and 95th-percentile error after the onset (all epochs, including those where CoReNav abstains, which are scored with its uncertified solution); clock RMSE for time pushes; detection delay; misleading information (MI: error > PL with PL ≤ AL), hazardously misleading information (HMI: error > AL), availability and necessary abstentions; mean squared error, mission continuity and switching rate of the response selection; per-epoch latency.

---

## Reproducing the experiments

Run every step from the repository root with the `corenav` environment active. Steps 4–7 take a job list; add `--slurm` to submit one SLURM job per line (8 GB each; set `SBATCH_ARGS="-p <partition>"` if your cluster needs a partition), or leave it out to run the jobs one after another locally.

```bash
bash experiments/01_preprocess/run.sh          # download TEXBAT, GNSS-SDR, onsets, dynamic reference
bash experiments/02_train_flows/run.sh         # optional: trained flows are in models/flows/
bash experiments/03_calibrate_detector/run.sh  # optional: re-derive the detector thresholds
bash experiments/04_P1_texbat/run.sh --slurm   # 50 runs
bash experiments/05_P2_adaptive/run.sh --slurm # 36 runs
bash experiments/06_ablation/run.sh --slurm    # 87 runs
bash experiments/07_latency/run.sh             # 6 runs; run on an otherwise idle core
bash experiments/08_aggregate_and_figures/run.sh
```

A single run can also be started directly, for example

```bash
python scripts/run_p1.py ds4 --seed 0                                            # P1, one scenario
python scripts/run_p1.py cleanDynamic --seed 1 --attack defense_aware --onset-file-s 150   # P2, one profile
```

Each run writes `$CORENAV_OBS/<recording>/p1_<recording>[_p3_<profile>_r<rate>][<tag>]_s<seed>.parquet` with one row per epoch and method: position error (NED), clock states, and for CoReNav and INS-FB the quantities of the protection level (inertial and counterfactual covariances, innovation statistic and degrees of freedom), detection state (spoofed and trusted satellites, k0) and latency. The protection level, abstentions, integrity metrics and response selection are computed from these logs in step 8, so they can be re-evaluated for any P_IR, false-alarm rate or alert limit without re-running.

**Run time.** One run takes 5–15 min on one core (median about 10 min); the complete study (179 runs) took about 10 h with six concurrent SLURM jobs.

---

## Verify the paper's numbers without re-running

`results/` holds the aggregated outputs of the runs reported in the paper:

| File | Content | Paper |
|---|---|---|
| `p1_summary.csv` | per scenario and method: horizontal RMSE, p95, max (m) and clock RMSE (ns), mean and s.d. over seeds | Table II |
| `p1_errors.csv` | the same per seed | Table II |
| `timeseries_ds6.csv` | error and protection level vs. time on ds6 (seed 0) | Fig. 3 |
| `p3_summary.csv`, `p3_errors.csv` | 95th-percentile and RMSE horizontal error per profile and method; detection delay | Table III |
| `integrity_metrics.csv` | MI, HMI, availability, necessary abstentions at AL = 5, 10, 20 m (P1 and P2) | Table IV |
| `integrity_metrics_by_protocol.csv` | the same per protocol | Sec. VI-C |
| `integrity.csv` | error and protection level of every CoReNav epoch | Fig. 4 |
| `response_summary.csv`, `response_runs.csv` | response selection vs. fixed policies | Sec. VI-C |
| `ablation.csv` | ablation variants (seed 0) | Table V |
| `latency.csv` | per-epoch latency statistics | Sec. VI-D |
| `p1_calibration.txt`, `integrity_notes.txt` | calibration of τ_T and the settings used | Sec. V-C |

Key values (P1, horizontal RMSE in m, mean over five seeds):

| | ds1 | ds2 | ds3 | ds4 | ds5 | ds6 | ds7 | ds8 |
|---|---|---|---|---|---|---|---|---|
| INS-FB | 1.0 | 1.0 | 1.2 | 1.9 | 5.3 | 4.4 | 1.3 | 1.0 |
| CoReNav | 0.7 | 0.5 | 0.8 | 1.5 | 5.4 | 4.6 | 1.0 | 0.7 |

Integrity at AL = 10 m over P1 and P2: MI rate 1.0 × 10⁻², HMI rate 9.9 × 10⁻⁵, availability 85.4 %. The 28 hazardous epochs lie within 3.1 s of one run and exceed the alert limit by at most 3.5 cm; a rate this low is below what the data can verify. All misleading epochs come from the defense-aware attack on the dynamic recording, where the detector's reference epoch k0 falls after the onset (the case excluded by Proposition 3 of the paper); on TEXBAT alone no epoch is misleading.

### Re-aggregate from the run logs

`runs/<recording>/p1_*.parquet` are the per-epoch logs of the 179 runs (P1: 50, P2: 36, ablations: 87, latency: 6), in the format described under [Reproducing the experiments](#reproducing-the-experiments). Step 8 rebuilds every file in `results/` from them; writing to a separate folder lets you compare the output with the shipped files:

```bash
export CORENAV_OBS=runs CORENAV_RESULTS=/tmp/corenav_check && mkdir -p "$CORENAV_RESULTS"
python scripts/aggregate_p1.py --p-ir 1e-3 --p-fa 1e-3 --al 5 10 20
python scripts/aggregate_p3.py
python scripts/aggregate_integrity.py --p-ir 1e-3 --p-fa 1e-3 --al 5 10 20
python scripts/latency_summary.py
for f in results/*.csv; do cmp "$f" "/tmp/corenav_check/$(basename "$f")"; done   # no output: identical
```

To redraw the figures from the shipped results:

```bash
python figures/plot_results.py --al 10 --out figures/
```

---

## Which script produces which result

| Script | Purpose |
|---|---|
| `scripts/run_gnsssdr.sh` | GNSS-SDR processing of one recording |
| `scripts/measure_onsets.py` | attack onsets against the clean recordings |
| `scripts/make_reference_traj.py` | reference trajectory of cleanDynamic |
| `scripts/train_flows.py` | trains the flows and writes a calibration report (NLL, PIT/KS, coverage) on held-out clean data |
| `scripts/run_shift_real.py` | trusted filter + shift test alone; `--h0` records attack-free statistics |
| `scripts/run_p1.py` | **main experiment runner**: CoReNav and all baselines on one recording, optionally with an injected attack or an ablation |
| `scripts/aggregate_p1.py` | Table II, Fig. 3 input |
| `scripts/aggregate_p3.py` | Table III |
| `scripts/aggregate_integrity.py` | Table IV, Fig. 4 input, response selection, Table V |
| `scripts/latency_summary.py` | latency statistics |
| `figures/plot_results.py` | Figs. 3 and 4 |
| `scripts/validate_spp.py`, `scripts/check_ekf_consistency.py`, `scripts/run_real_static.py` | validation of the observation models (against GNSS-SDR's own solution) and of the filter's consistency (Monte Carlo NEES) |

---

## Tests

```bash
python -m pytest -q tests/
```

The tests cover the GPS models, the IMU simulator (exact inverse of the mechanization), the EKF, the flows (bijectivity, log-determinant, normalization, recovery of a known mechanism), the shift test (robust CUSUM, latching), and the certification and recovery results of the paper (Lemma 1, Proposition 3 and ζ_det).

---

## Notes and known limitations

These are also stated in the paper:

- The inertial and odometric data are synthesized with the same error models that the filter assumes, and six of the eight TEXBAT scenarios are static.
- All data are GPS L1 C/A; constellation switching is implemented but not exercised.
- The detector thresholds were set on the clean recordings, which are also the authentic streams of the scenarios (TEXBAT has no independent ones).
- The protection level is valid only if the detector's reference epoch k0 precedes the onset; the slow defense-aware attack on the dynamic recording violates this.
- The latency was measured with this Python implementation on one core of a server CPU (AMD EPYC 9334): 49 ms per epoch on average on ds6, 48 ms on ds4 and 113 ms under attack profile 4 on the dynamic recording, with 15 %, 25 % and 38 % of the epochs exceeding the 100 ms epoch interval (`results/latency.csv`).
- The evaluation is open loop.

---

## Citation and license

If you use this code, please cite the paper (see `CITATION.cff`). The code is released under the MIT License (`LICENSE`). TEXBAT is provided by the Radionavigation Laboratory of The University of Texas at Austin and is subject to its own terms.

Contact: Danish Vasan, Interdisciplinary Research Center for Intelligent Secure Systems, King Fahd University of Petroleum and Minerals.
