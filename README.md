# PEARL: Certified Post-Outage Alert Recovery via Mobile Checkpointing in 3D UOWSNs

Reference implementation, 3D directional optical network and AUV rendezvous simulator, offline two-hop reachability oracles, baseline implementations, and multi-ocean trace-driven evaluation suite for **PEARL** (*Prefix-certified Energy-Aware Recovery over Light*).

**Authors:** Yang Chi<sup>1,*</sup>, Chi Lin<sup>2</sup>, Haipeng Dai<sup>3</sup>, Yu Tian<sup>2</sup>, Xin Fan<sup>2</sup>, and Zhongxuan Luo<sup>2</sup>  
<sup>1</sup> School of Computer Science and Technology, Shandong Technology and Business University, Yantai, China  
<sup>2</sup> School of Software Technology & DUT-RU International School of Information Science and Engineering, Dalian University of Technology, Dalian, China  
<sup>3</sup> State Key Laboratory for Novel Software Technology, Nanjing University, Nanjing, China  
<sup>*</sup> Corresponding author: `chiyang@mail.dlut.edu.cn`

## Repository Structure

```text
PEARL-UOWSN/
├── auv_recovery/                 # Core 3D optical channel, rendezvous, PEARL protocol, and offline bounds
│   ├── optical.py                # Asymmetric directional LED/PD optical channel model
│   ├── optical_network.py        # Half-duplex slotted 3D optical network and atomic frame budgets
│   ├── rendezvous.py             # 3D variable-depth and fixed-depth AUV optical contact poses
│   ├── surplus_checkpoint.py     # PEARL online protocol (SurplusCheckpoint: coalescing + early Y+ + RF commit)
│   ├── frontier_evidence.py      # Four-state encoding, sparse/packed frame selection, and WakeCommit
│   ├── anchor_checkpoint.py      # Combinadic-radix single-frame upload encoding/decoding and replay certification
│   ├── frontier_deadline.py      # Cut-closed offline two-hop reachability bounds (R_fix, R_wit, R*)
│   ├── surplus_study.py          # Multi-cohort trace-driven evaluation harness and freeze verification
│   ├── surplus_oracle_check.py   # Exact offline reachability verification across holdout cohorts
│   └── guided_study.py           # Optional post-failure GuidedPickup control-overhead ablation
├── analysis/                     # Baseline comparisons, sensitivity studies, and figure-plotting scripts
│   ├── sota_baselines.py         # FER-AUV, UOWSN-AoI, AoII-CMDP, Lyapunov-DPP, and GAMD baselines
│   ├── ch6_metrics.py            # Full 54-cell (22,464-run) evaluation and block-bootstrap CIs
│   ├── ch6_sensitivity.py        # 3D vs. fixed-depth, m_coal, K, battery, and runtime benchmarks
│   ├── guided_miss_audit.py      # Post-failure miss anatomy on holdout stations 46028/46042
│   ├── asymmetric_reserve.py     # Optional Y-side asymmetric receive filter ablation
│   ├── asymmetric_study.py       # Evaluation on holdout stations 46053/46086
│   ├── plot_ch6_figures.py       # Generates Figs. 5-7 from frozen summary JSONs
│   └── plot_ch6_sensitivity.py   # Generates Fig. 8 from sensitivity benchmark JSON
├── tests/                        # Unit and protocol-invariant test suite (97 tests)
├── output/                       # Archived NOAA NDBC / laboratory channel inputs and frozen study outputs
├── requirements.txt              # Python dependencies
└── LICENSE                       # MIT License
```

## Quick Start

### 1. Environment Setup

Requires **Python 3.10+**, `numpy`, and `matplotlib`:

```bash
git clone https://github.com/uowsn-lab/PEARL-UOWSN.git
cd PEARL-UOWSN
pip install -r requirements.txt
```

### 2. Run Unit & Soundness Tests

```bash
python -m unittest discover -s tests
```

All **97 tests** verify directional optical asymmetry, half-duplex frame budgeting, 3D AUV rendezvous geometry, combinadic-radix unique decodability, zero-false-certification soundness, reserve safety, and offline reachability bounds.

### 3. Verify Frozen Protocol Spec & Multi-Cohort Evaluation

Verify the locked PEARL protocol configuration:

```bash
python -m auv_recovery.surplus_study lock
```

Inspect or recompute the full 54-condition (22,464-run) benchmark against all five representative baselines (`FER-AUV`, `UOWSN-AoI`, `AoII-CMDP`, `Lyapunov-DPP`, `GAMD`) and offline bounds (`R_fix`, `R*`):

```bash
python -m analysis.ch6_metrics
python -m analysis.ch6_sensitivity
```

Regenerate the evaluation figures (outputs to `paper/figures/` by default):

```bash
mkdir -p paper/figures
python -m analysis.plot_ch6_figures
python -m analysis.plot_ch6_sensitivity
```

## Key Verified Results

Across **6 NOAA NDBC ocean cohorts** x **3 topologies** (`Ring`, `Chain`, `Branch`) x **3 stress regimes** (`Nominal`, `Burst Outage`, `Combined Stress`) totaling **54 operating conditions (22,464 runs)**:

| Metric | PEARL | Strongest External Baseline (GAMD) | Offline Optimum (`R*`) |
| --- | :---: | :---: | :---: |
| False Certifications (all 22,464 runs) | **0** | 0 | 0 |
| Overall Positive Certification (`P_cert`) | **98.41%** | 95.72% | 99.01% |
| Worst-Cell Positive Certification | **95.31%** | 89.16% | 97.35% |
| Cells Reaching >= 95% | **54 / 54** | 39 / 54 | 54 / 54 |
| Independent Test Cohort (`Cal. 23*`, Combined, R/C & Branch) | **97.20% / 95.80%** | 89.51% / 89.16% | 98.60% / 97.55% |
| Rescued Ordinary Telemetry Grants vs. GAMD | **+7,790 (0 lost)** | -- | -- |

## Data Sources & Attribution

- **Sea-Water Temperature Streams:** Public-domain hourly buoy observations from the NOAA National Data Buoy Center (NDBC), archived under `output/*/sources/`.
- **Underwater Optical Channel Profiles:** Short-range underwater OFDM bit-error-rate reference tables mapped from Dratnal et al., *IEEE Commun. Lett.*, vol. 30, pp. 1375-1379, 2026.

## Citation

If you find this code or benchmark useful in your research, please cite:

```bibtex
@article{chi2026pearl,
  author  = {Yang Chi and Chi Lin and Haipeng Dai and Yu Tian and Xin Fan and Zhongxuan Luo},
  title   = {{PEARL}: Certified Post-Outage Alert Recovery via Mobile Checkpointing in {3D} {UOWSNs}},
  journal = {IEEE Transactions on Mobile Computing},
  year    = {2026},
  note    = {Submitted}
}
```

## License

This project is released under the [MIT License](LICENSE).
