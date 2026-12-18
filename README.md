# PEX shot database

MATLAB fetches each shot from the TCV server; Python converts it to a uniform-in-time
HDF5 file `shot_<N>.h5` (one per shot). Data are never stored in this repo.

## Setup (server)
    git clone <repo> && cd <repo>
    pip install -e .          # numpy, scipy, h5py, matplotlib
    export PEX_DB_DIR=/to/the/database

## Build
In MATLAB (needs the dss/TCV paths on the MATLAB path):

    addpath(genpath('/home/tonell/matlab/git/dss')); addpath('matlab');
    build_pex_database([89437 89837], getenv('PEX_DB_DIR'));

Each shot's heavy struct is written to a temporary .mat, converted, then deleted.
Existing .h5 files are skipped unless `'Overwrite', true`.

### Time base: automatic L-mode / ELM-resolved
The builder decides itself (`'Mode', 'auto'`, the default): it looks for a regular train of ELMs
(20-600 Hz) in the divertor Jsat, divertor radiated power and dW_MHD/dt between 0.6 and 1.0 s.
Heating power is not used, so high-power L-modes are not mistaken for H-modes. The decision is stored
in the file (`elmy`, `elm_frequency`, `elm_detection`, `elm_times`) and printed during the build.

* L-mode (no ELMs): 40 frames, 0.6-1.6 s, 10 ms windows.
* ELMy H-mode: window 0.6-1.2 s (`'Window'` or `--t0/--t1` change it; seeded H-modes that evolve after 1.0 s need
  more). Three layers, see "ELM layers" below. Fast 0D signals (heating, valve, APG pressure gauges, photodiodes, IR
  total power) on a 0.2 ms grid `t` (3001 frames, `--dt-fast`); profiles and all other diagnostics on a 5 ms grid
  `t_slow` (121 frames). TS, CXRS, MANTIS and DSS are not interpolated: each real sample is held on the nearest frames,
  and `time_sample` (time of the sample a frame holds) and `measured` (1 on one frame per real sample, 0 on repeats) are
  stored in their groups. Bolometer, FIR, LIUQE, IR and the barometers (BAR) are means over each 5 ms bin.

`'Mode', 'default'` / `'elm'` force one of them; `'Regime', 'L'|'H'` forces the label (and the base
in auto mode). `shotdb.load(path)` shows slow data on the fast grid by default; `grid="native"` gives
each group on its own grid (`shot.time_of(path)`).

### ELM layers (ELM mode only)
1. **Profiles / 2D, 5 ms** (`t_slow`), with flags. Every group sampled at 2 ms or slower gets `elm_affected` (uint8, one per
   frame): 1 if an ELM overlaps the sample's integration interval between 0.5 ms before the ELM onset and 4 ms after it
   (`elm/pre`, `elm/post`). Held samples use `time_sample` and the integration window of the diagnostic (CXRS 8 ms, DSS 5 ms,
   TS 0, others the 5 ms frame, `ELM_WINDOWS` in the builder). `elm/slow/{time_since_elm, time_to_elm}` give the numbers behind the
   flags, so the cut can be changed afterwards. Bad CXRS data are not stored (see "CXRS" below).
   Langmuir probes: the sweep fits (`t_e`, `n_e`, ...; 10 ms native, inter-ELM data, no ELM resolution) are linearly interpolated on the
   5 ms grid, so `langmuir_probes/time` is `t_slow`. There is no `elm_average` for the probes.
2. **Fast 0D / integrated signals.** Heating, valve and APG pressure on `t` (0.2 ms); photodiodes `spectrometer_visible/photodiode/
   system_<N>/` (mean and maximum per bin); IR `camera_ir/<camera>/fast/{time, total_power, power_flux_perpendicular_max, distance_separatrix_midplane_at_peak, r_at_peak, z_at_peak}` (native 0.08-0.13 ms
   samples averaged in the 0.2 ms frames; the profiles are on the 5 ms grid); Langmuir probes
   `langmuir_probes/<target>_target/fast/{time, ion_saturation_current}`: the target total current [A] from the 1 ms
   ion saturation current density, interpolated on the 0.2 ms grid (gaps longer than 2 ms are NaN).
3. **ELM phases, `elm_analysis/{elm, inter_elm}`** (IR cameras, `camera_ir/<camera>/`, and Thomson scattering, `thomson_scattering/`; the other diagnostics follow). TS: the real samples (the `measured` frames, at their `time_sample`, taken as instantaneous) of every array of the group that has the time on its first axis (`n_e`, `t_e` with errors, `rho`, `distance_separatrix_midplane`, `separatrix_data`, `n_e_average_inside_lcfs`) that fall in the two windows, plus `time`, `time_since_onset`, `elm_index`, `frame` (index in the group's frames) and `window`; TS samples every 10 ms, so the 0.6 ms ELM window holds only a few samples per shot. IR: every native sample of `power_flux_perpendicular`, `power_flux_parallel` and `distance_separatrix_midplane` that falls in the ELM window (onset +0.1 ms ... +0.7 ms, the peak) or in the inter-ELM window (3 ms after the previous onset ... 0.5 ms before the next), for the ELMs of the stationary interval (and only inside it), with `time`, `time_since_onset` (inter-ELM also `time_to_next_onset`) and `elm_index` (index into `elm/time_onset`); no averaging, no bins. The windows are in `elm/windows` and in each group (`window`). The IR scalars are the `fast/` traces.
   **CXRS** (`charge_exchange/system_<N>/elm_analysis/inter_elm` only): the real samples whose whole integration window (8 ms) lies inside the CXRS inter-ELM window, 1 ms after the previous onset to 0.5 ms before the next (shorter recovery than the global 3 ms: the samples are sparse; set in `HELD_ANALYSIS`), i.e. no ELM touches them (the window is widened by half the integration window on each side); every sample an ELM touches is dropped. Same layout as the system, restricted to those samples (`t_i`, `n_i`, `zeff`, `poloidal_velocity` with errors, `rho`), plus `time`, `time_since_onset`, `time_to_next_onset`, `elm_index`, `frame`, `integration_window`. The old `elm_class` and `elm_average` of CXRS are gone.
   **DSS** (`spectrometer_visible/divertor_spectrometer/system_<N>/elm_analysis/{elm, inter_elm}`): the 5 ms samples (all real, contiguous) with their time since the onset, taken at the CENTRE of the integration window. The `time` stamp is treated as the END of the 5 ms integration (so the window is [time - 5 ms, time], centre time - 2.5 ms): in 90834 the emissivities are 1.5-3x the inter-ELM level for stamps 0-5 ms after an onset and drop at 5 ms, which a centred stamp would need a 2.5 ms physical delay to explain (to be confirmed with the DSS owners; `HELD_ANALYSIS["spectrometer_visible"]["stamp"]` in build_database.py switches it). `elm` = the integration window overlaps the ELM window (centre -2.4 ... +3.2 ms from the onset), `inter_elm` = the whole window lies 3 ms after the previous onset to 0.5 ms before the next (centre >= 5.5 ms); in between is dropped. Arrays as in the system (emissivities, `t_i`, `r`, `z`) restricted to those samples, plus `time`, `time_center`, `time_since_onset`, `time_to_next_onset` (inter_elm), `elm_index`, `frame`, `window` and `window_on_centre`.
   There are no `elm_average` groups any more: the fast 0D signals (photodiodes, APG gauges) are covered by their fast traces and `elm/time_onset`.
   Made at build time from the native data of a stationary interval (`elm/interval`: from 50 ms after the first ELM onset to the end of
   the window, or `--elm-interval=t0,t1`), in bins of the time since the ELM onset: `time_since_elm` (centres), `time_since_elm_edges`;
   fast signals from -2 to +12 ms (0.2 ms bins; 0.5 ms for the 1 ms probe samples), slow-sampled ones in 5 bins (-2, 0, 3, 6, 10, 15 ms).
   For all the ELMs of the interval (`all`): `n_elm` per bin and, per quantity,
   `mean`, `std` (over samples), `n` (samples). Samples contaminated by a neighbouring ELM are left out (a sample after an ELM needs the
   next onset more than 0.5 ms away; one before an ELM needs the previous one at least 4 ms earlier); mean and std are NaN in bins
   reached by fewer than 5 ELMs, so with an ELM period of 7-10 ms the late bins stay empty. The held slow samples have their own
   integration windows (CXRS 8 ms): their averages are in time since the ELM, not an ELM-resolved response.
   The ELM list is `elm/{time_peak, time_onset, amplitude, delta_w_mhd, in_interval}`: the peak is the maximum of the reference signal
   (photodiode D-alpha when there is one), the onset the point where it has risen 10% of the way from its lowest point just before the
   peak to the peak; `elm_times` at the root are the peaks as detected. Detection (`detect_elms`) is unchanged: it can miss large ELMs.
   The energy lost by each ELM is stored next to it: `elm/delta_w_mhd` [J] (mean W_MHD in the 1 ms before the onset minus its minimum in the 3 ms after it; NaN without W_MHD), defined in `elm/delta_w_mhd_description`.

### CXRS
`CXRS_get_profiles(shot, 'ALL', [], param)` (`param.k_plot = 0`) gives the four spectrometer systems; each is stored as
`charge_exchange/system_<N>/{time, r, z, rho, gamma, t_i, n_i, zeff, toroidal_velocity | poloidal_velocity}/{data, error}`
(channel, t). Systems 1-2 look along the toroidal direction (velocity: `toroidal_velocity`), systems 3-4 poloidally
(`poloidal_velocity`); `view` and `window` (8 ms integration, samples every 24 ms) are attributes. `n_i` is the density of the measured impurity
(C6+, see `line_name`, `ion_charge`). Bad data are NaN and a system without any good point is left out
(`systems_without_good_data`); the fitted `proffit` profiles mix the systems and are not stored. Checks (constants `CXRS_*` in the builder,
reported while building and stored in `system_<N>/quality`): finite values and errors, Ti > 0, n_i > 0, 1 <= Zeff <= 4 (and below
the ion charge), relative errors <= 100%; a frame is dropped if more than 20% of its finite points exceed the Zeff bound (a stuck
fit) or if fewer than 5 good points remain. The checks are per point and per frame, not per system: a system that fails in the
H-mode keeps its good L-mode frames.

### Equilibrium
`matlab/fetch_equilibrium.m` reads what `tcv_get_ids_equilibrium` reads; arrays have time as the last axis.

    equilibrium/time
    equilibrium/vacuum_toroidal_field/   r0, b0
    equilibrium/global_quantities/       ip, r_axis, z_axis, psi_axis, psi_boundary, q_95, ...
    equilibrium/boundary/                r_lcfs, z_lcfs, r_x_point, z_x_point, r_lower_x_point, z_lower_x_point, shape
    equilibrium/profiles_1d/             rho_pol, psi, q, pressure, j_tor, ...
    equilibrium/profiles_2d/             r, z, psi, rho, b_field_r, b_field_z, b_field_tor
    equilibrium/constraints/             <signal>_measured, _reconstructed, _weight

COCOS 17 (as IMAS DD4). psi is absolute: the separatrix is at `global_quantities/psi_boundary`, so use
`psi - shot.psi_boundary()` where 0 on the separatrix is wanted. Quantities that could not be read are absent.
Files built before this layout still open: `shotdb` falls back to their old names (`OLD_PATHS`).

### Spectrometers and photodiodes
`spectrometer_visible` holds two sub-groups, laid out alike (`system_<N>/{time, line_of_sight, spectral_line/<line>/...}`):

    spectrometer_visible/divertor_spectrometer/system_<N>/   DSS (emissivity, t_i); slow grid
    spectrometer_visible/photodiode/system_<N>/              filtered photodiodes (pd<N>); fast grid

Photodiodes (`pd_get_data`, 200 kHz) are bin-averaged onto the fast grid (0.2 ms in ELM mode; `photon_count_max` is the maximum of the native samples in each bin, the ELM spike). Each system has one
line `spectral_line/<name>/` with `photon_count` [photon/s] and attributes `species`, `wavelength` [nm]; `line_of_sight/description`
is a text label (e.g. "Top Down"), and `line_of_sight/{first_point, second_point}/{r, z}` [m] ((1,) arrays, port and wall ends in the poloidal plane, as for the DSS) are given for the installed channels with a known view: each is a line through the centre of the port of the view (the VIR port for the top-down channels 1, 11-18, which share one vertical line at R = 0.88 m; the bolometer UL, ML and DIV apertures for the lateral channels 2, 3, 4, 7 and 8), with the inclination read off the layout sketch (about 1 degree). They are to be taken as the approximate centre of each line of sight (the real views have a finite width and, for the top-down ones, a small toroidal spread). Channel 1 (`D_alpha`, top-down) is the best ELM monitor. Channels marked
'Not Installed' are not saved (listed in `channels_not_installed`). Files built before this layout hold the DSS
directly in `spectrometer_visible/system_<N>`; the readers handle both (`shotdb.dss_root`).

### CIII front (MANTIS)
`camera_visible/camera_1/spectral_line/CIII/parallel_ion_velocity` (if the MANTIS struct has it) is the parallel velocity of the ions that emit the
light, i.e. C2+ for the CIII camera, reconstructed with coherence imaging spectroscopy (CIS), on the same triangles
as the emissivity.
The database stores the reconstructed CIII emissivity (`camera_visible/camera_1/spectral_line/CIII/emissivity` on the triangle mesh `camera_visible/camera_1/grid`)
and the equilibrium (`equilibrium/profiles_2d/psi`, lower X-point `equilibrium/boundary/{r,z}_lower_x_point`), **not** the front position: its definition
involves analysis choices, so it is computed from the emissivity when needed.

    from pexdb import shotdb, ciii_front
    s = shotdb.load("shot_88306.h5")[0]
    r = ciii_front.ciii_front(s)             # r["outer"], r["inner"]: front [m from the target]; r["l"]: leg lengths
    r = ciii_front.ciii_front(s, dss=True)          # + front from the DSS CIII chords, r["dss"] (~ +5 s)
    r = ciii_front.ciii_front(s, uncertainty=True)  # + 16-84 % band over analysis variants (~ +40 s per shot)
    python -m pexdb.plotting.ciii_plots $PEX_DB_DIR/shot_88306.h5 --save figures/ciii   # profiles, emissivity frames, MANTIS vs DSS

The method (read the docstring of `pexdb/ciii_front.py`): emission profile along each divertor leg (separatrix
from the target to the X-point, continued above the X-point), reference = maximum of the leg shoulder (the zone
around the X-point is ignored), front = 50 % point on the target side of it; if the shoulder is gone the X-point
peak is the reference and the front can be at / above the X-point. Parameters are constants at the top of the
module. With `dss=True`, `r["dss"]` holds the outer-leg front from the divertor spectrometer (CIII triplet chords, only chords that do
not see the inner leg / X-point, so it cannot see a front above ~0.33 m from the target) and the same obtained by
integrating the MANTIS emissivity along the DSS lines of sight. Files built before `r_xpt` was stored get the X-point from `psi`; older files may also hold the legacy
`sFront*` / `l*` of the MANTIS routine, which are not used (they were wrong in several shots). Not yet validated
against an independent measurement.


### Langmuir probes (`langmuir_probes/`)
Same layout in L-mode and ELMy H-mode (H-mode: fit data interpolated on the 5 ms grid, arrays (probe, t); L-mode: see below): `time`, `embedded` (the probes that are not on a target; no current), `inner_target`
(probes 136-190) and `outer_target` (probes 1-42). Each has `probes`, `position/{r,z}` and the sweep-fit quantities
(probe, t). L-mode: the two target groups also have `ion_saturation_current` [A] (t,) = 2 pi integral of R j_i_saturation ds along the
probes (toroidal symmetry assumed) over the strike-point leg: from the nearest local extremum of rho below the strike point
(rho = 1) to the nearest above; NaN at times without exactly one strike point (computed on the native 10 ms samples). H-mode: no slow current;
the targets have only `fast/{time, ion_saturation_current}` on the 0.2 ms grid (same definition, from the 1 ms samples).
L-mode layout (`time` = the 40 frames, as every other group): no sample is averaged or dropped. Each 25 ms frame keeps all the native 10 ms
fits of its bin (K = 3 at most), so the quantities are `(K * n_probes, 40)` with the rows sample-major (row = k * n_probes + probe index).
`probes`, `sample` (k) and `position/{r,z}` give the probe, the sample number and the position of every row, and
`langmuir_probes/time_sample` (K, 40) the native time of each sample (NaN where a bin holds fewer than K, the rows are then NaN).
The target `ion_saturation_current` is `(K, 40)` with the same `time_sample`. The bins are bounded by the midpoints between the frames (and
by 0.6 and 1.6 s), so each native sample is in exactly one. Profiles are scatter plots of the rows; a plain time average needs a nanmean over k.
