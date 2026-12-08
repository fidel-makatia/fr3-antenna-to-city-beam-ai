# HFSS guide: 7.5 GHz patch element → far-field table for Sionna

The pipeline already runs on an **analytic placeholder** pattern (`make_placeholder_pattern.py`). Every figure made from it is watermarked. Follow these steps to replace it with your own HFSS result; nothing else in the code changes.

## 1. Starting geometry

Run `python 01_antenna/patch_design.py`. It writes `patch_start_dimensions.json`:

| | RO4350B 0.762 mm |
|---|---|
| Patch W × L (start) | ≈ 13.1 × 10.2 mm |
| λ₀ / element spacing (λ/2) | 40.0 / 20.0 mm |
| 8×8 aperture | ≈ 160 × 160 mm |

The feed (probe, aperture-coupled or dual-slant ±45°), the array environment and the radome all shift resonance, so tune in HFSS to |S11| < −10 dB across at least 7.2–7.8 GHz.

## 2. What to simulate

1. **Unit cell with Floquet port / master-slave boundaries.** Use it for the active reflection coefficient against scan angle (0–60° azimuth, 0–30° elevation). Flag any scan blindness.
2. **Embedded element pattern.** This is what Sionna needs. Excite one centre element of a finite array (at least 3×3, ideally the full 8×8) with all others terminated in 50 Ω. With a student licence, the unit cell with an infinite-array embedded pattern is acceptable; say so in the README.
3. **Radome.** Import the SolidWorks enclosure as STEP (for example 2.5 mm polycarbonate, εr ≈ 2.9, tan δ ≈ 0.01, about λ/2 from the patches). Run with and without it.

## 3. Coordinate system (important)

Sionna's antenna frame has **boresight on +x and z pointing up**. Create a *relative coordinate system* in HFSS, `CS_Sionna`:

- origin at the element centre;
- **X axis = the array normal (boresight)**;
- **Z axis = vertical in the installed panel** (the long side of the panel, pointing at the sky).

Set the far-field **infinite sphere** to use `CS_Sionna`:
- Theta 0 → 180°, step 1° or 2°.
- Phi −180 → 178° (or 0 → 358°), the same step. Don't duplicate the 360° point.

The export is then already in Sionna's frame. For a vertically polarised element, the boresight field should be mostly Eθ.

## 4. Export

Make a *Far Fields Report → Data Table* with columns `rETheta` and `rEPhi` as complex numbers (re/im), then *Export → .csv*. The loader accepts HFSS-style headers:

```
Phi[deg], Theta[deg], re(rETheta) [V], im(rETheta) [V], re(rEPhi) [V], im(rEPhi) [V]
```

Save it as `01_antenna/hfss/element_pattern_7p5GHz_radome.csv`. Optionally, also save the no-radome version as `..._noradome.csv`.

## 5. Gain normalisation (`config.yaml → antenna`)

- `normalisation: "efficiency"` (default): the pattern shape comes from HFSS, and the level is set by `efficiency`. Enter HFSS's **total efficiency** at 7.5 GHz (radiation efficiency × mismatch, with the radome). This is the safest option.
- `normalisation: "absolute"`: uses |rE| as exported for an accepted or incident power `input_power_w` (HFSS default 1 W). Gain = 2π|rE|²/(η₀P).

Then set `placeholder: false` and rerun the full pipeline (`run_all.ps1`).

## 6. Checks the pipeline does for you

`python 01_antenna/check_pattern.py` reports:
- peak gain and boresight gain as seen by Sionna (they must match the table);
- horizontal and vertical half-power beamwidths;
- front-to-back ratio;
- efficiency recomputed from the normalised table.

It also writes `06_figures/fig1_antenna.png`. The MATLAB cross-check is `matlab/array_factor_check.m`.

## 7. Figures to keep from HFSS itself

S11 against frequency, the active reflection coefficient against scan angle, a 3D gain plot, and the radome on/off cuts. Export them as PNG into `01_antenna/hfss/`. They go in the post carousel next to `fig1_antenna`.
