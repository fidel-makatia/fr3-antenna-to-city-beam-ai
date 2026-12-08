# P1: from antenna to city. An FR3 phased array, an Austin digital twin, and AI beam selection

A personal simulation study. A 7.5 GHz (FR3, candidate 6G band) patch array is designed full-wave in **Ansys HFSS**, its embedded element pattern is dropped into a ray-traced digital twin of downtown Austin (**NVIDIA Sionna RT**), and compared with today's 3.6 GHz. A small AI model then picks the best of 64 beams from 8 wide-beam measurements.

All results are **simulation**: full-wave EM for the antenna and ray tracing over approximate building geometry. Nothing is measured.

---

## 1. The antenna (Ansys HFSS 2025 R2, driven from Python with PyAEDT)

**Design.**
- Probe-fed rectangular patch on Rogers RO4350B (εr 3.66, tan δ 0.0037), 1.524 mm thick.
- W 13.1 mm, L 9.3 mm, feed 2.1 mm off centre. These were chosen by an automated HFSS sweep of 3 lengths × 2 feed positions.
- The patch is linearly polarised, with the E-plane vertical when mounted.
- Array: 5×5 at λ/2 (20 mm) pitch, 25 lumped ports.
- Radome: a 2.5 mm polycarbonate shell (εr 2.9, tan δ 0.01) with a 2 mm air gap.
- All geometry is scripted in `01_antenna/hfss/run_hfss.py`.

| Quantity (HFSS) | Bare | With radome |
|---|---|---|
| Single element S11 at 7.5 GHz (tuning model) | −39 dB, −10 dB band 7.33–7.68 GHz | – |
| Centre element of the 5×5, S11 at 7.5 GHz (neighbours terminated) | −25.2 dB | −16.6 dB |
| Its −10 dB band | 7.35–7.70 GHz | 7.38–7.66 GHz (still covers the 200 MHz channel) |
| Embedded element peak realized gain | 5.8 dBi | 5.7 dBi |
| Embedded element gain at boresight | 4.2 dBi | 3.4 dBi (radome: −0.8 dB) |
| Embedded element half-power beamwidth (az / el) | 106° / 101° | 93° / 88° |
| Radiated fraction (realized efficiency) | 0.88 | 0.77 |
| 5×5 beam gain, steered to 0 / 30 / 45 / 55° az | 19.0 / 18.5 / 17.2 / 15.3 dBi | 18.8 / 17.7 / 14.8 / 12.8 dBi |
| Active S11 of the centre element stays ≤ −10 dB when scanning in azimuth | up to ±45° | up to ±28° |
| Strongest coupling, centre to nearest neighbour | −15 dB (H-plane) vs −20 dB (E-plane) | |

**What HFSS showed that the textbook model hides:**
- **The embedded element is not a smooth cosine.** Coupling to its neighbours puts a 1–2 dB dip at broadside and shoulders at about ±35°.
- **Its beam is wider than the 3GPP 38.901 element** (about 90–105° vs 65°) and its peak is lower (5.7 vs 8 dBi).
- **The radome is cheap on gain but not on matching.** Boresight gain drops by only 0.8 dB, but the scan range where the centre port stays matched shrinks from ±45° to ±28° in azimuth. In practice the radome sets how far you can steer.

Beams are formed from the 25 full-wave embedded element patterns with steering weights, so mutual coupling is included. Active reflection is computed from the 25-port S-matrix.

## 2. The city: coverage on street cells (3 rooftop sites × 3 sectors, full load)

The Sionna 8×8 array uses the HFSS embedded element pattern of the 5×5 centre element (with radome) at every position.

| Case | Median SINR | 5th pct SINR | Streets ≥ 20 dB SINR | Median SNR | 5th pct SNR |
|---|---|---|---|---|---|
| 3.6 GHz, 38.901 8×4, 100 MHz | 26.2 dB | 11.7 dB | 67.8 % | 59.4 dB | 25.1 dB |
| 7.5 GHz, 38.901 8×8, 200 MHz | 27.6 dB | 13.1 dB | 72.6 % | 52.6 dB | 17.8 dB |
| **7.5 GHz, HFSS 8×8 + radome, 200 MHz** | **25.9 dB** | **13.0 dB** | **70.3 %** | **53.2 dB** | **21.2 dB** |

**Reading:**
- Downtown is **interference-limited** with this dense layout. The 8×8 array's extra gain makes up for the higher path loss at 7.5 GHz, so SINR holds while the band carries twice the bandwidth.
- The real antenna changes the trade-off. Its wider element beam improves **cell-edge SNR by 3.4 dB** over the textbook element (21.2 vs 17.8 dB) because more of the street is inside the element beam. The same width spreads more interference, so **median SINR is 1.7 dB lower**.
- Against 3.6 GHz, the real 7.5 GHz array still puts more of the street above 20 dB SINR (70 vs 68 %) with twice the bandwidth. Raw SNR is still about 6 dB lower in the median.

## 3. AI beam selection at 7.5 GHz (real antenna)

Test users are on 18 street segments never seen in training (6,009 training users, 1,921 test users, 77 % line of sight).

| Method | Beams measured | Best beam found | Mean loss | 95th pct loss |
|---|---|---|---|---|
| Exhaustive sweep | 64 | 100 % | 0 dB | 0 dB |
| Hierarchical sweep (best wide beam → its narrow children, no AI) | 16.2 | 91.2 % | 0.20 dB | 1.51 dB |
| **AI: 8 wide beams → boosted trees, top-2 swept** | **10** | **96.1 %** | **0.07 dB** | **0.0 dB** |
| AI: 8 wide beams → boosted trees, top-1 | 9 | 89.7 % | 0.23 dB | 0.97 dB |
| AI: 8 wide beams → MLP, top-2 | 10 | 91.7 % | 0.25 dB | 1.76 dB |
| Nearest-neighbour beam map (position only), top-2 | 2 | 87.4 % | 1.22 dB | 9.12 dB |
| AI: position → boosted trees, top-2 | 2 | 84.9 % | 1.42 dB | 12.3 dB |
| Random, top-2 | 2 | 2.7 % | 21 dB | 37 dB |

**Reading:**
- Measuring 8 wide beams and letting the model pick 2 narrow ones uses **6.4× fewer beams** than a full sweep. It loses 0.07 dB on average, with no measurable 95th-percentile loss.
- Position-only methods look fine on average but have bad tails (9–16 dB at the 95th percentile). Users a few metres apart can have different best beams when a building edge blocks the direct path.

## 4. Textbook antenna vs real antenna (MLP, 8 wide beams in, top-1 accuracy)

| | Top-1 |
|---|---|
| Train 38.901 → test 38.901 | 79.1 % |
| **Train 38.901 → test HFSS + radome** | **77.8 %** |
| Train HFSS → test HFSS | 81.1 % |
| 38.901 model fine-tuned on 5 / 10 / 20 % of the HFSS data | 75.8 / 77.6 / 79.3 % |
| Trained from scratch on the same 5 / 10 / 20 % | 50.6 / 64.1 / 70.4 % |

**Reading:**
- Swapping in the real antenna changes the best-beam label for **12 % of users**.
- A model trained on the textbook antenna loses **3.3 points** against one trained on the real antenna (77.8 vs 81.1 %).
- Pretraining on the textbook antenna is clearly worth it. With 5–20 % real data it beats training from scratch by **9–25 points**.
- Naive fine-tuning does not close the gap. At 5–10 % it is slightly *worse* than not fine-tuning, and at 20 % it reaches 79.3 %, still below a model trained on the full real data. Better fine-tuning (freezing layers, a smaller learning rate) is the obvious next step.

---

## Figures (`06_figures/`, PNG + SVG)

| File | Content |
|---|---|
| `hero_antenna` | **One-image summary**: HFSS model, full-wave steered beams, centre element match |
| `figA_hfss_s11` | Centre element S11 (passive) and active S11 at broadside, bare vs radome |
| `figB_hfss_patterns` | Embedded element cuts vs 38.901, and 5×5 full-wave beams steered to 0/20/40/60° |
| `figC_hfss_scan` | Active reflection of the centre element vs scan angle (azimuth / elevation) |
| `figD_hfss_coupling` | Coupling map from the centre element |
| `figE_hfss_3d` | 3D realized-gain beams, broadside and steered |
| `fig0_scene_plan` | Austin twin plan: building heights and data source, streets, 3 sites × 3 sectors |
| `fig1_antenna` | Element cuts used in Sionna and the 8×8 array scanned to 0/30/60° |
| `fig2_coverage` | SINR maps, 3.6 GHz vs 7.5 GHz (HFSS array), plus CDFs of all 3 cases |
| `fig3_beam_ai` | Best beam found and mean loss vs beams measured, for all methods |
| `fig4_mismatch` | Textbook vs real antenna, and fine-tuning with a little real data |

HFSS model screenshots are in `01_antenna/hfss/export/*_model.png`. Scene renders are in `02_scene/austin/`.

**60 s explainer clip (Blender 5.2, EEVEE):** `07_video/p1_ai_beams_austin.mp4`. It shows the Austin flyover, the 8×8 panel, an exhaustive 64-beam sweep vs AI (8 wide beams → top-2 narrow), a walk along a held-out street, the SINR map and the results. Every beam direction is a real codebook beam, and every best-beam, AI-pick and loss value comes from the simulation (`07_video/prep_video_data.py` retrains the same model on the same split and reproduces `results.json`). The street shown is the held-out street over 100 m where the best beam changes most (AI top-2 hit 90 % there, including one 11.5 dB miss), not a cherry-picked one. Panels are enlarged for visibility.

```powershell
python 07_video/prep_video_data.py
& "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" -b -P 07_video/make_clip.py   # add "-- --preview" for stills
ffmpeg -framerate 30 -i 07_video/renders/frame_%04d.png -c:v libx264 -pix_fmt yuv420p -crf 18 07_video/p1_ai_beams_austin.mp4
```

---

## How to reproduce

```powershell
# one-time setup (Windows; Python 3.12; NVIDIA GPU with a recent driver; Ansys Electronics Desktop 2025 R2 + licence for the HFSS part)
py -3.12 -m venv $env:USERPROFILE\venvs\p1
& $env:USERPROFILE\venvs\p1\Scripts\python.exe -m pip install sionna-rt osmnx geopandas trimesh shapely mapbox_earcut pyyaml scikit-learn pandas matplotlib h5py scipy pyaedt scikit-rf
& $env:USERPROFILE\venvs\p1\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu124

# antenna (HFSS): about 4 min tuning + about 80 min for the two 25-port array solves on a 16-core laptop, peak about 25 GB RAM
python 01_antenna/hfss/run_hfss.py --stage tune
.\01_antenna\hfss\run_arrays.ps1                 # bare + radome 5x5, writes export/*.s25p and far fields
python 01_antenna/hfss/hfss_to_sionna.py         # calibrated element patterns -> Sionna CSVs
python 06_figures/hfss_figures.py                # figA-figE, hero_antenna

# city + AI
.\run_all.ps1              # everything: about 20 min on an RTX 4070 Laptop GPU
.\run_all.ps1 -SkipScene   # reuse the built Austin scene
```

| Step | Script | Output |
|---|---|---|
| Patch start dimensions | `01_antenna/patch_design.py` | `patch_start_dimensions.json` |
| HFSS tuning + 5×5 arrays | `01_antenna/hfss/run_hfss.py` | `export/tune.json`, `*.s25p`, `*_farfield.npz` |
| HFSS → Sionna | `01_antenna/hfss/hfss_to_sionna.py` | `element_pattern_7p5GHz_{radome,noradome}.csv` |
| HFSS figures | `06_figures/hfss_figures.py` | figA–figE, hero |
| Pattern checks | `01_antenna/check_pattern.py` | `pattern_report.json`, fig1 |
| Scene | `02_scene/build_scene.py` | Mitsuba XML + meshes, footprints, streets |
| Sites + renders | `02_scene/render_scene.py` | `03_coverage/sites.json`, fig0 |
| Codebook test | `tests/check_beam_sign.py` | PASS/FAIL (beam direction and gain in free space) |
| Coverage | `03_coverage/coverage.py` | `*.npz`, `coverage_stats.json` |
| Dataset | `04_dataset/make_dataset.py` | `beams_7p5GHz.npz`, `dataset_meta.json` |
| Beam AI | `05_beam_ai/train_eval.py` | `results.json` |
| Figures | `06_figures/make_figures.py` | fig2–fig4 |

Every assumption is in `config.yaml`. The seed is 7. Versions are logged to `versions.json` (current run: Ansys Electronics Desktop 2025 R2 via PyAEDT 1.11, Sionna RT 2.2.1, Mitsuba 3.9.1, Dr.Jit 1.5.0, PyTorch 2.6.0 + CUDA 12.4, scikit-learn 1.9.1, RTX 4070 Laptop GPU).

---

## Model and assumptions

**HFSS.**
- Modal solution, adaptive mesh at 7.5 GHz, max ΔS 0.02, up to 14 passes.
- Interpolating sweep 6.5–8.5 GHz.
- Radiation boundary 20 mm from the structure.
- Far fields per port on a 2° sphere, 1 W, others matched.
- Each pattern is scaled so the centre port's peak equals HFSS realized gain, then rotated into the Sionna antenna frame (boresight +x, z up).
- The convergence target was relaxed slightly (21 sweep points, 8 cores, one frequency task at a time) to fit in 32 GB of RAM.

**Area.** About 600 × 600 m centred near Congress Ave and 2nd St, including the Lady Bird Lake edge.

**Buildings.** 68 polygons after merging:
- 42 from **City of Austin "Building Footprints Year 2013"** (`max_height`);
- the rest from **OpenStreetMap**;
- **19 have no height data** and use 12 m (hatched in fig0).

**Materials.** ITU concrete (buildings), medium-dry ground. The lake uses ITU *wet ground* as a proxy.

**Ray tracing.** Sionna RT, up to 3 bounces, specular reflection plus diffraction, no refraction or diffuse scattering. 4 m cells at 1.5 m height.

**Sites.** 3 rooftops picked automatically near target points (antenna heights 36, 58 and 48 m), with each sector panel on the roof edge it faces. 3 sectors at 30/150/270°, 8° mechanical downtilt.

**Radio.** 46 dBm per sector. 3.6 GHz uses 100 MHz with a 4×8 array; 7.5 GHz uses 200 MHz with an 8×8 array, λ/2 spacing. NF 7 dB. The UE is isotropic at 1.5 m.

**Codebooks.**
- Set A: 64 narrow beams (8 az × 8 el), uniform in sin(angle), ±60° az, −40…+15° el.
- Set B: 8 wide beams from the central 2×4 sub-array.
- `tests/check_beam_sign.py` checks pointing direction and gain.

**SINR.** Full load. The serving signal is the best (sector, beam) pair. Interference is the beam-averaged power of all other sectors.

**Dataset.**
- 7,969 outdoor users along OSM street centre lines (±6 m).
- The same users and ray-tracing seed for both antenna models.
- The split is **by street segment** (71 training / 18 test segments).

**Models.**
- MLP: 2 × 128 hidden units, AdamW, 150 epochs.
- HistGradientBoosting: 100 iterations.
- Fine-tuning: 60 epochs at 0.3× learning rate.

## Limits (say these with any result)

- **Antenna:**
  - simulated, not measured;
  - the 8×8 in Sionna reuses the 5×5 centre-element pattern for every element, so edge-element differences are ignored;
  - the HFSS beams and active S11 are for the 5×5;
  - single linear polarisation;
  - no feed network, and no phase or amplitude errors.
- **City:**
  - no field measurements;
  - building heights are from 2013 imagery or OSM, with 19 guessed at 12 m;
  - no trees, vehicles or façade detail, and no indoor users.
- 3 sites in about 600 m is dense, which gives high line of sight (77–80 %) and high SINR. A sparser layout would stress 7.5 GHz much more.
- One frequency per band, a single static snapshot, one seed and one split. Repeat with several seeds before quoting differences smaller than a few points.
- The MLP was not tuned. The boosted trees beat it on this tabular input.

## Data and licences

- OpenStreetMap data © OpenStreetMap contributors, ODbL.
- City of Austin Open Data: Building Footprints Year 2013 (dataset `3qcc-8uhz`).
