<div align="center">

# From antenna to city: AI beam selection for 6G (FR3) in a digital twin of downtown Austin

**Full-wave antenna design (Ansys HFSS) → ray-traced city twin (NVIDIA Sionna RT) → AI beam management (3GPP Rel-18 style)**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Sionna RT](https://img.shields.io/badge/NVIDIA%20Sionna%20RT-2.2.1-76B900?logo=nvidia&logoColor=white)](https://nvlabs.github.io/sionna/)
[![Ansys HFSS](https://img.shields.io/badge/Ansys%20HFSS-2025%20R2-FFB71B)](https://www.ansys.com/products/electronics/ansys-hfss)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Blender](https://img.shields.io/badge/Blender-Cycles-F5792A?logo=blender&logoColor=white)](https://www.blender.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Simulation only](https://img.shields.io/badge/data-simulation%20only-lightgrey)](#limits)

<img src="docs/preview.gif" width="720" alt="Animated preview: AI beam selection over a photoreal downtown Austin">

<sub>Preview of the 60 s explainer video. <a href="07_video/p1_ai_beams_austin_real.mp4">Watch the full video (MP4)</a>.</sub>

<img src="06_figures/hero_antenna.png" width="900" alt="HFSS 5x5 patch array: model, full-wave steered beams, centre element match">

</div>

## TL;DR

I designed a 7.5 GHz phased-array antenna in **Ansys HFSS**, placed it on rooftops in a ray-traced **digital twin of downtown Austin**, and trained an **AI model that picks the best of 64 beams from 8 wide-beam measurements**.

| | Result |
|---|---|
| 🎯 **AI beam selection** (streets never seen in training, within the serving sector) | **96 %** best beam found with **6.4× fewer** narrow-beam measurements in that sector, **0.07 dB** average loss |
| 📡 **7.5 GHz (FR3) vs today's 3.6 GHz** | **70 %** vs 68 % of streets above 20 dB SINR, with **2×** the bandwidth |
| 🧪 **Real antenna vs textbook antenna** | same serving sector: best beam changes for **4.3 %** of users; keeping the textbook-optimal beam costs **> 1 dB for 3.3 %** of held-out users (99th pct **7.8 dB**) |
| 🛡️ **Radome effect (HFSS)** | only **−0.8 dB** of gain, but the matched scan range shrinks from **±45° to ±28°** |

> All results are **simulation**: full-wave EM for the antenna and ray tracing for the city. There is no hardware and there are no field measurements. Assumptions and limits are listed below.

---

## Why this matters

6G beam management is moving to AI: 3GPP Rel-18 studied predicting the best narrow beam from a few wide-beam measurements. Most studies assume a **textbook antenna**. This project closes the loop:

1. **Hardware.** What does a real patch array with a radome actually radiate?
2. **City.** How does that pattern play out on real streets with real buildings?
3. **AI.** Does a model trained on the textbook antenna still work on the real one, and how much real data fixes it?

## Pipeline

```mermaid
flowchart LR
    A["Ansys HFSS<br/>5x5 patch array + radome<br/>25-port full-wave"] -->|embedded element<br/>far field + S-matrix| B["Calibrated element pattern<br/>(realized gain, Sionna frame)"]
    C["City of Austin footprints<br/>+ OpenStreetMap"] --> D["Mitsuba scene<br/>68 buildings, 600 x 600 m"]
    B --> E["NVIDIA Sionna RT<br/>3 sites x 3 sectors, 8x8 arrays<br/>64 + 8 beam codebooks"]
    D --> E
    E --> F["Coverage maps<br/>3.6 vs 7.5 GHz"]
    E --> G["Beam dataset<br/>7,969 users"]
    G --> H["AI beam selection<br/>boosted trees / MLP<br/>split by street"]
    H --> I["Textbook vs real antenna<br/>fine-tuning study"]
    E --> J["Blender explainer clip"]
    H --> J
```

---

## Results

### 1 · The antenna (Ansys HFSS 2025 R2, scripted with PyAEDT)

The element is a probe-fed patch on Rogers RO4350B (1.524 mm), W 13.1 × L 9.3 mm, with the feed 2.1 mm off centre, chosen by an automated HFSS sweep. It is modelled in a 5×5 array at λ/2 pitch with 25 lumped ports, bare and with a 2.5 mm polycarbonate radome.

| Quantity (HFSS) | Bare | With radome |
|---|---|---|
| Single element S11 at 7.5 GHz | −39 dB, −10 dB band 7.33–7.68 GHz | – |
| Centre element of the 5×5, S11 at 7.5 GHz | −25.2 dB | −16.6 dB |
| −10 dB band | 7.35–7.70 GHz | 7.38–7.66 GHz |
| Embedded element peak / boresight realized gain | 5.8 / 4.2 dBi | 5.7 / 3.4 dBi |
| Embedded element half-power beamwidth (az / el) | 106° / 101° | 93° / 88° |
| Realized efficiency | 0.88 | 0.77 |
| 5×5 beam gain steered to 0 / 30 / 45 / 55° | 19.0 / 18.5 / 17.2 / 15.3 dBi | 18.8 / 17.7 / 14.8 / 12.8 dBi |
| Active S11 ≤ −10 dB when scanning in azimuth | up to ±45° | up to ±28° |
| Strongest coupling, centre to nearest neighbour | −15 dB (H-plane) vs −20 dB (E-plane) | |

<p align="center">
<img src="06_figures/figC_hfss_scan.png" width="440" alt="Active reflection vs scan angle">
<img src="06_figures/figB_hfss_patterns.png" width="900" alt="Embedded element vs 3GPP element, steered beams">
</p>

**Findings:**
- The embedded element is **not** the textbook cosine. Coupling to its neighbours creates a broadside dip and ±35° shoulders. The beam is wider (about 90–105° vs 65°) and the peak is lower (5.7 vs 8 dBi).
- **The radome is cheap on gain but not on matching:** −0.8 dB at boresight, but the matched scan range shrinks from ±45° to ±28°.

### 2 · The city: coverage on street cells (3 rooftop sites × 3 sectors, full load)

| Case | Median SINR | 5th pct SINR | Streets ≥ 20 dB | Median SNR | 5th pct SNR |
|---|---|---|---|---|---|
| 3.6 GHz, 38.901 8×4, 100 MHz | 26.2 dB | 11.7 dB | 67.8 % | 59.4 dB | 25.1 dB |
| 7.5 GHz, 38.901 8×8, 200 MHz | 27.6 dB | 13.1 dB | 72.6 % | 52.6 dB | 17.8 dB |
| **7.5 GHz, HFSS 8×8 + radome, 200 MHz** | **25.9 dB** | **13.0 dB** | **70.3 %** | **53.2 dB** | **21.2 dB** |

<p align="center"><img src="06_figures/fig2_coverage.png" width="900" alt="SINR maps of downtown Austin"></p>

Downtown is **interference-limited**, so the 8×8 array's gain makes up for the extra path loss at 7.5 GHz. The real element's wider beam gives **+3.4 dB at the cell edge** but lets in more interference, costing 1.7 dB of median SINR. The textbook model misses both effects.

### 3 · AI beam selection at 7.5 GHz (real antenna, held-out streets)

Train / test split is **by street segment**: 6,009 training users, 1,921 test users on 18 streets never seen in training.

| Method | Beams measured | Best beam found | Mean loss | 95th pct loss |
|---|---|---|---|---|
| Exhaustive sweep | 64 | 100 % | 0 dB | 0 dB |
| Hierarchical sweep (no AI) | 16.2 | 91.2 % | 0.20 dB | 1.51 dB |
| **AI: 8 wide beams → boosted trees, top-2** | **10** | **96.1 %** | **0.07 dB** | **0.0 dB** |
| AI: 8 wide beams → boosted trees, top-1 | 9 | 89.7 % | 0.23 dB | 0.97 dB |
| AI: 8 wide beams → MLP, top-2 | 10 | 91.7 % | 0.25 dB | 1.76 dB |
| Nearest-neighbour on position, top-2 | 2 | 87.4 % | 1.22 dB | 9.12 dB |
| AI: position → boosted trees, top-2 | 2 | 84.9 % | 1.42 dB | 12.3 dB |
| Random, top-2 | 2 | 2.7 % | 21 dB | 37 dB |

<p align="center"><img src="06_figures/fig3_beam_ai.png" width="800" alt="Beam selection accuracy vs overhead"></p>

**Scope of the overhead claim:** the serving sector is chosen first (here from exhaustive narrow-beam powers in the simulator), and the predictor is told which sector serves. The 10-vs-64 comparison is therefore *within an already identified sector*. It is not an end-to-end initial-access overhead.

Position-only methods look fine on average but **fail in the tail** (9–16 dB at the 95th percentile): users a few metres apart can have different best beams once a building edge blocks the direct path.

### 4 · Textbook antenna vs real antenna (MLP, 8 wide beams in, top-1)

| | Top-1 |
|---|---|
| Train 38.901 → test 38.901 | 79.1 % |
| **Train 38.901 → test HFSS + radome** | **77.8 %** |
| Train HFSS → test HFSS | 81.1 % |
| 38.901 model fine-tuned on 5 / 10 / 20 % of the HFSS data | 75.8 / 77.6 / 79.3 % |
| Trained from scratch on the same 5 / 10 / 20 % | 50.6 / 64.1 / 70.4 % |

<p align="center"><img src="06_figures/fig4_mismatch.png" width="800" alt="Textbook vs real antenna"></p>

**Antenna-induced label change, with the serving sector held fixed** (recomputed from the saved beam powers):

| | All 7,930 users | 1,921 held-out users |
|---|---|---|
| Serving sector changes if each antenna picks its own best sector | 7.9 % | 4.8 % |
| Best-beam index changes, as in the first version of this README (mixes in sector changes) | 11.8 % | 9.3 % |
| **Best beam changes, sector fixed** | **4.3 %** | **4.7 %** |
| Keeping the textbook-optimal beam costs > 1 dB on the HFSS antenna | 2.6 % | 3.3 % |
| Mean / 99th-percentile loss from keeping it | 0.15 / 6.8 dB | 0.19 / 7.8 dB |

**Findings:**
- **Deployment drop:** the *same* textbook-trained model loses **1.3 points** top-1 on the real antenna (79.1 → 77.8 %). The 3.3-point figure is the gap to a model trained on the real antenna (81.1 %).
- **Average vs tail:** the average effect is small, but the tail is not. A few % of users lose more than 1 dB, up to about 8 dB.
- Pretraining on the textbook antenna beats training from scratch by **9–25 points**.
- Naive fine-tuning only partly closes the gap. At 20 % real data it recovers about 45 % of the accuracy gap and 50 % of the mean-loss gap. At 5–10 % it has lower top-1 accuracy than no fine-tuning, though it improves mean loss. This is one split and one seed. Better transfer (layer freezing, a lower learning rate) is the next step.

---

## Getting started

**Requirements:** Python 3.12 and an NVIDIA GPU. Windows 11 was used. The antenna stage also needs Ansys
Electronics Desktop 2025 R2 with a licence. The city and AI stages use the committed HFSS exports, so they need no
Ansys licence.

```powershell
git clone https://github.com/fidel-makatia/fr3-antenna-to-city-beam-ai.git
cd fr3-antenna-to-city-beam-ai
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu124   # CUDA build of PyTorch
```

**City + AI only** (uses the committed HFSS element patterns; no Ansys licence needed):

```powershell
.\run_all.ps1              # about 20 min on an RTX 4070 Laptop GPU
.\run_all.ps1 -SkipScene   # reuse the built Austin scene
```

**Antenna (needs HFSS):** about 4 min of tuning plus about 80 min for the two 25-port solves on a 16-core laptop. Peak RAM is about 25 GB.

```powershell
python 01_antenna/hfss/run_hfss.py --stage tune
.\01_antenna\hfss\run_arrays.ps1                 # bare + radome 5x5 -> export/*.s25p, far fields
python 01_antenna/hfss/hfss_to_sionna.py         # calibrated element patterns -> Sionna CSVs
python 06_figures/hfss_figures.py                # figA-figE, hero_antenna
```

**Explainer clip (Blender 5.x + ffmpeg):**

```powershell
python 07_video/prep_video_data.py
python 07_video/prep_context.py      # USDA NAIP aerial imagery + OpenStreetMap skyline (visual context only)
& "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" -b -P 07_video/make_clip_real.py -- --pct 67 --samples 20 --fstep 2
python 07_video/composite_real.py    # captions + encode -> 07_video/p1_ai_beams_austin_real.mp4
```

The clip is honest by construction:
- every beam is a real codebook beam;
- every best-beam, AI-pick and loss value comes from the simulation, and `prep_video_data.py` reproduces `results.json`;
- the street shown is the held-out street where the best beam changes most (90 % hit rate there, including an 11.5 dB miss).

## Repository layout

```
config.yaml                every assumption (seed 7)
common/                    config, HFSS pattern loader (Sionna AntennaPattern), network + codebooks, plot style
01_antenna/                patch sizing, pattern checks, MATLAB array-factor cross-check
  hfss/                    PyAEDT scripts, HFSS exports (S-parameters, element pattern CSVs)
02_scene/                  Austin twin: footprints + OSM -> Mitsuba scene, renders
03_coverage/               Sionna radio maps, SINR statistics
04_dataset/                per-user beam powers (Set A 64 narrow, Set B 8 wide)
05_beam_ai/                models, street-wise split, mismatch / fine-tuning study
06_figures/                all figures (PNG)
07_video/                  Blender explainer clip
tests/                     free-space codebook direction / gain test
requirements.txt           pinned versions (Python 3.12, CUDA 12.4)
```

| Figure | Content |
|---|---|
| `hero_antenna` | HFSS model, full-wave steered beams, centre element match |
| `figA_hfss_s11` | Centre element S11 (passive) and active S11 at broadside, bare vs radome |
| `figB_hfss_patterns` | Embedded element vs 38.901 element; 5×5 beams steered to 0/20/40/60° |
| `figC_hfss_scan` | Active reflection vs scan angle (azimuth / elevation) |
| `figD_hfss_coupling` | Coupling map from the centre element |
| `figE_hfss_3d` | 3D realized-gain beams, broadside and steered |
| `fig0_scene_plan` | Austin twin plan: heights, data sources, streets, sites |
| `fig1_antenna` | Element cuts used in Sionna, 8×8 scanned to 0/30/60° |
| `fig2_coverage` | SINR maps, 3.6 vs 7.5 GHz, CDFs of all 3 cases |
| `fig3_beam_ai` | Best beam found and mean loss vs beams measured |
| `fig4_mismatch` | Textbook vs real antenna, fine-tuning with a little real data |

---

## Model and assumptions

<details>
<summary><b>HFSS</b></summary>

- Modal solution, adaptive mesh at 7.5 GHz (max ΔS 0.02, up to 14 passes), interpolating sweep 6.5–8.5 GHz.
- Radiation boundary 20 mm from the structure.
- Far fields per port on a 2° sphere at 1 W, with the other ports matched.
- Each pattern is scaled so the centre port's peak equals HFSS realized gain, then rotated into the Sionna antenna frame (boresight +x, z up).
- Materials: RO4350B (εr 3.66, tan δ 0.0037), polycarbonate radome (εr 2.9, tan δ 0.01), 2 mm air gap.
- The patch is linearly polarised, with the E-plane vertical when mounted.
</details>

<details>
<summary><b>City and radio</b></summary>

- **Area:** about 600 × 600 m around Congress Ave and 2nd St, including the Lady Bird Lake edge.
- **Buildings:** 68 polygons.
  - 42 from City of Austin *Building Footprints Year 2013* (`max_height`);
  - the rest from OpenStreetMap;
  - 19 without height data use 12 m.
- **Materials:** ITU concrete and medium-dry ground. The lake uses ITU wet ground as a proxy.
- **Ray tracing:** Sionna RT, up to 3 bounces, specular reflection plus diffraction, 4 m cells at 1.5 m height.
- **Sites:** 3 automatically chosen rooftops (antennas at 36, 58 and 48 m). Each sector panel sits on the roof edge it faces. Sectors at 30/150/270° with 8° downtilt.
- **Radio:**
  - 46 dBm per sector, NF 7 dB, UE isotropic at 1.5 m;
  - 3.6 GHz: 100 MHz, 4×8 array;
  - 7.5 GHz: 200 MHz, 8×8 array, λ/2 spacing.
- **Codebooks:**
  - Set A: 64 narrow beams (8 az × 8 el, uniform in sin, ±60° az, −40…+15° el);
  - Set B: 8 wide beams from the central 2×4 sub-array;
  - directions are verified by `tests/check_beam_sign.py`.
- **SINR:** full load. Serving signal = best (sector, beam). Interference = beam-averaged power of all other sectors.
</details>

<details>
<summary><b>Dataset and models</b></summary>

- 7,969 outdoor users along OSM street centre lines (±6 m), with the same users and ray-tracing seed for both antenna models.
- Split by street segment: 71 training / 18 test segments.
- MLP: 2 × 128 hidden units, AdamW, 150 epochs.
- HistGradientBoosting: 100 iterations.
- Fine-tuning: 60 epochs at 0.3× learning rate.
</details>

## Limits

- **Antenna:**
  - simulated, not measured;
  - the 8×8 in Sionna reuses the 5×5 centre-element pattern for every element, so edge effects are ignored;
  - single linear polarisation;
  - no feed network and no amplitude or phase errors.
- **City:**
  - no field measurements;
  - building heights are from 2013 imagery or OSM, with 19 guessed;
  - no trees, vehicles or façade detail, and no indoor users.
- **Layout:** 3 sites in about 600 m is dense, which gives high line of sight (77–80 %). A sparser layout would stress 7.5 GHz more.
- **Statistics:** one frequency per band, a single static snapshot, one seed and one split. Repeat with several seeds before quoting differences smaller than a few points.

## Tools and versions

Ansys Electronics Desktop 2025 R2 (via PyAEDT 1.11), Sionna RT 2.2.1, Mitsuba 3.9.1, Dr.Jit 1.5.0, PyTorch 2.6.0 + CUDA 12.4, scikit-learn 1.9.1, scikit-rf, Blender 5.2. Hardware: RTX 4070 Laptop GPU. The full list is in `versions.json`.

## Data and licences

- Code: MIT (see `LICENSE`).
- OpenStreetMap data © OpenStreetMap contributors, ODbL.
- City of Austin Open Data: Building Footprints Year 2013 (dataset `3qcc-8uhz`).
- Ansys, HFSS, NVIDIA, Sionna and Blender are trademarks of their owners. This is a personal project, not affiliated with or endorsed by them.
- Video only: USDA NAIP aerial imagery via the USGS National Map image service (public domain).
