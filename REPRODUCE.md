# Code release for the ICML submission: reproduction map

Paper: `icml/main.tex`, "Does Agreement with Clonal Fate Measure Inferred Cell Dynamics?".
Entry point: `reproduce.sh` in the release root.

```
bash reproduce.sh [ROOT]          # ROOT defaults to the folder holding the script
SKIP_STB_ARMS=1 bash reproduce.sh # skip a stage
RUN_PRESCIENT_REPRO=1 bash reproduce.sh  # optional stages: PRESCIENT_REPRO, COSPAR
```

Every stage writes `logs/<STAGE>.log`; results go to `out/`, figures are copied to `icml/figures/`.
The data sources, with checksums where they were recorded, are listed in the header of
`reproduce.sh`. Only the LARRY deposit and the CellTag-multi haematopoiesis clone table are
downloaded by the script (as `reproduce.sh` does); every other input is checked for presence and
the script prints where to get it.

The chained script has not been executed end to end. Each command in it is the call recorded in
`README.md`, in a server runner (`code/run_*.sh`), or the script's documented usage; where it was
not recorded, the stage is a commented TODO (list at the end). A failure is more likely a
chaining bug than an analysis bug.

## Paper element -> stage -> output

Stage names are those of `reproduce.sh`. Paths are relative to ROOT. Tables 1-3, 11 and 12 are
typeset by hand from the listed files; Tables 6 and 7 are written by `138_metrics_table.py`, Table 4 by `128_gain_table.py`, Table 5 by
`127_pearson_table.py` and Tables 8-10 by `125_further_tables.py`.

### Figures

| element | stage(s) | script(s) | output |
|---|---|---|---|
| Figure 1 (`fig:concept`), page one | TABLE_GAIN, FIG_CONCEPT | `113_fig_concept.py` | `out/fig_concept.pdf` (panel c from `out/calibrated_table.csv`; panels a, b schematic, fixed seed; the simulated band was removed 2026-12-01) |
| Figure 2 (`fig:gain`), the benchmark: every method on four data sets x five metrics, one heatmap | PUBLISHED_TEST, COSPAR, USB_PACE, PACE_PICK, CT_VELO_INSTALL, CT_VELO, VM_INSTALL, VM_PREP, VM_RUNS, SCDIFFEQ, SCORE, SIMULATION, TABLE_GAIN, FURTHER, BENCH_INSTALL, BENCH, PEARSON, METRICS, FIG2 | `147_ctm_ref.sh`, `147_ctm_splice_quant.sh`, `148_ctm_velocity.py` (velocity kernels on CellTag-multi), `149_velocity_prep.py`, `150_velocity_fate.py`, `151_velovi.py`-`156_dynamo.py`, `157_scdiffeq.py` (methods added 2026-12-05), `145_pba_heldout.py`, `146_fateid.py`, `101_weinreb_test_set.py`, `126_pearson.py`, `137_metrics.py`, `99b_fig_gain.py` | `out/fig_gain.pdf` (test-cell columns from `out/weinreb_test_metrics.csv`; lineage data sets from `out/metrics137.csv`, the further methods (with PBA, FateID and the held-out clonal estimate) in its `group` column; PRESCIENT's published Pearson r and AUROC hard-coded in `99b` (`PRESCIENT_PUB`, Yeo et al. 2021) and compared with the walk's settings range in `out/weinreb_test_scores.csv`; the simulated band from `out/mechanism_sim.csv` is printed to `out/fig_gain_band.txt`, not drawn) |
| Figure 3 (`fig:source`), where the score comes from | LARRY_EXPR_REF, LARRY_KERNELS, TABLE_GAIN, FIG_SOURCE | `03_evaluate.py`, `29_expression_kernel.py`, `115_fig_source.py` | `out/fig_source.pdf` (classifier rows from `out/ev_d2_summary.csv` and `ev_d2_bootstrap.csv`; walk from `out/feat_d2`, `out/feat_all`; methods from `out/calibrated_table.csv`) |
| Figure 4 (`fig:mechanism`), simulated positive control | SIMULATION, RESOLUTION, FIG3 | `98_mechanism_sim.py`, `102_resolution.py`, `103_fig_mechanism.py` | `out/fig_mechanism.pdf` (from `out/mechanism_sim.csv`, `resolution.csv`) |
| Figure 5 (`fig:below`), why the methods fall below the walk | LADDER, SIMULATION, RESOLUTION, FIELDS | `134_kernel_cost.py`, `98_mechanism_sim.py` (noise and decay grids), `144_fig_below.py` | `out/fig_below.pdf` (from `out/kernel_cost134.csv`, `ladder_fate.csv`, `mechanism_sim.csv`, `mechanism_sim_noise.csv`, `mechanism_sim_wrong.csv`, `resolution.csv`) |
| Figure 6 (`fig:heldout`, in Appendix F since 2026-12-06), held-out time point against fate | HELDOUT_LEARNED, USB_PACE, TABLE_GAIN, FIG_HELDOUT | `106_heldout_summary.py`, `114_fig_heldout_fate.py` | `out/fig_heldout_fate.pdf` (from `out/heldout/summary_110.csv` and `out/calibrated_table.csv`) |

### Tables

| element | stage(s) | output |
|---|---|---|
| Table 1 (`tab:setup`): LARRY 567 clones / 293 neutrophil-dominated | TABLE_GAIN | `out/calibrated_table.csv` (`n_clones`, `n_pos`, LARRY rows) |
| Table 1: CellTag-multi haem. 667 / 533; reprog. 304 / 112 | CTM_BUILD, CTR_BUILD, SCORE | `out/ctm_fate_scores.csv`, `out/ctr_fate_scores.csv` (`n_clones`, `n_pos_clones`); also printed in `logs/CTM_BUILD.log`, `logs/CTR_BUILD.log` |
| Table 1: methods and data sets | - | text |
| Table 2 (`tab:ladder`), clonal fate row (0.785, 0.776, 0.739, 0.810) | LADDER | `out/ladder_fate.csv`, column `auroc_clone`, rows `nm_cr_lad_velocity_dyn`, `nm_cr_lad_shuffled`, `nm_cr_lad_degradation`, `nm_cr_lad_connectivity` |
| Table 2, labelling haem. and RPE1 rows; cell-cycle row | LABELLING | `out/labelling_hsc.csv`, `out/labelling_rpe1.csv` (reference `production`, gene space; cell cycle: reference `cycle`) |
| Table 2, labelling organoid row | LABELLING | `out/labelling_organoid.csv` (reference `production`, gene space) |
| Table 11 (`tab:heldout`), USB and PACE rows | USB_PACE | `out/heldout/summary_110.csv` |
| Table 11 (`tab:heldout`), learned models and references | HELDOUT_LEARNED | `out/heldout/summary.csv` (`gap_closed_mean/min/max` x 100; reference rows `ot` = exact OT interpolation, `last` = last day alone); per-seed inputs `out/heldout/{larry,ctr}_*.csv` |
| Table 3 (`tab:fit`), flow matching | FLOW_MATCHING | `out/feat_{all,ctm,ctr}/snap_{otcfm,sbcfm}_g50k_log.json` and `logs/FLOW_MATCHING.log` (fit per seed, floor, no movement) |
| Table 3, scNODE, scIMF, PI-SDE, MIOFlow; no-mass counts in parentheses | STB_ARMS | `out/feat_{all,ctm,ctr}/stb_<method>_log.json` (`fit`, `fit_reference`); no-mass counts in `logs/STB_ARMS.log` |
| Table 3, USB and PACE | USB_PACE | `out/feat_{all,ctm,ctr}/snap_usb_run_log.json`, `snap_pace_run_log.json`, `snap_pace_ipsc_run_log.json` (`fit`, `fit_reference`); PACE row is the preset kept by PACE_PICK |
| Table 3 note: scIMF at 1,000 epochs (16.4) | TODO | variant arguments not recorded |
| Table 12 (`tab:labelling`), haem. and RPE1 rows | LABELLING | `out/labelling_hsc.csv`, `out/labelling_rpe1.csv` (best velocity, best field without dynamics, paired difference with bootstrap interval) |
| Table 12, organoid rows | LABELLING | `out/labelling_organoid.csv` (best velocity, best field without dynamics, paired difference) |
| Table 6 (`tab:metrics`), Appendix C; Table 7 (`tab:metricsds`), Appendix C | METRICS | `out/metrics_table.tex`, from `out/metrics137.csv` (`137_metrics.py`, `138_metrics_table.py`); pasted unchanged |
| Table 4 (`tab:gain`), Appendix C | TABLE_GAIN, COUNTS | `out/gain_table.tex`, from `out/calibrated_table.csv` (`128_gain_table.py`); pasted unchanged |
| Table 5 (`tab:pearson`), Appendix C | PEARSON (after BENCH) | `out/pearson_table.tex`, from `out/pearson_gain.csv` (`126_pearson.py`, `127_pearson_table.py`); pasted unchanged |
| Tables 8-10 (`tab:further`, `tab:contrasts`, `tab:multistage`), Appendix E | FURTHER, BENCH, METRICS | `out/families/further_tables.tex`, from `families_scores.csv`, `families_pairs.csv`, `multistage_metrics.csv`; Table 8's last block (PBA, FateID, held-out clonal estimate) from `out/metrics137.csv` (`125_further_tables.py` third argument) |

### In-text results

| where | result | stage | output |
|---|---|---|---|
| Abstract, Sec. 3.2, Contributions, Fig. 1 | 78 pairs, 26 methods: 57 below, 19 not separated, 2 above (Pyro-Velocity LARRY +0.035 [0.017, 0.057], cellDancer LARRY +0.020 [0.001, 0.041]); Pyro-Velocity below on haem. (-0.023), level on reprog.; cellDancer below on both | TABLE_GAIN | `out/calibrated_table.csv` (`separated`), `out/gain_table.tex` |
| Abstract, Sec. 3.1 | kernel r 0.33-0.42 on the 335 test cells; FateID/PBA/WOT 0.15-0.23 | PUBLISHED_TEST | `out/weinreb_test_scores.csv` |
| Abstract, Sec. 3.1 | PRESCIENT published 0.41 (0.407 +- 0.019), 0.399 +- 0.025 with weights, 0.196 +- 0.020 without | - | quoted from Yeo et al. 2021, not computed |
| Abstract, Contributions, Sec. 5 | true dynamics add 0.05-0.10 (0.048-0.097) at priming 0.2 | SIMULATION, FIG2 | `out/mechanism_sim.csv`; `out/fig_gain_band.txt` |
| Abstract, Sec. 7 | held-out time point separates four learned models (scNODE, OT-CFM, SB-CFM, USB) | HELDOUT_LEARNED, USB_PACE | `out/heldout/summary.csv`, `out/heldout/summary_110.csv` |
| Sec. 4, Sec. 5 | day-2 expression classifier AUROC 0.870; sorted population alone 0.625 | LARRY_EXPR_REF | `out/ev_d2_summary.csv` (total-count and population-only rows; carried over from the preprint analysis) |
| Sec. 2 | kernel at 18 graph settings, reference n30 p30 with density normalisation | LARRY_KERNELS, CT_KERNELS | `out/feat_all/cr_conn_n*_p*_d*.npy`; `out/feat_{ctm,ctr}/cr_conn_all_n*_p*_d*.npy` |
| Sec. 2, App. C | 2,000 paired bootstrap resamples, MDD = 0.714 x interval width | - | `97_fate_score.py`, `99_calibrated_table.py` (code) |
| Sec. 3.1, App. A | FateID 0.225, WOT 0.150, upper bound 0.485; 335 cells / 298 clones matched by barcode; shares equal the published targets | PUBLISHED_TEST | `logs/PUBLISHED_TEST.log`, `out/weinreb_test_scores.csv` |
| Sec. 3.1 | kernel 0.371 at the reference (settings 0.329-0.417); Pyro-Velocity r 0.444, +0.073 [0.017, 0.141], also above on the recalibrated Brier score (+0.010) and total variation (+0.022), AUROC +0.022 [-0.005, 0.049]; cellDancer above on the recalibrated Brier score and total variation only; every other method below or not separated on all five metrics | PUBLISHED_TEST | `out/weinreb_test_scores.csv`, `out/weinreb_test_metrics.csv` |
| Sec. 3.1, App. A | faithful PRESCIENT runs 0.16 (full data, KEGG, five seeds) | PRESCIENT_REPRO (optional) | `out/prescient_check/full_kegg_s*/result_full_kegg_seed*.json` |
| Sec. 3.2 | kernel settings move it 0.010-0.021; MDD 0.013-0.077 | RESOLUTION | `out/resolution.csv` (also `kernel_min/max` in `calibrated_table.csv`) |
| Sec. 7, Sec. 8, App. B | held-out day of LARRY: scNODE best (35%), fate gain -0.147; PI-SDE best learned model on fate (-0.068), below independent pairing (-10%); App. B fit: USB 3.72 / 3.90, scNODE 3.88 / 3.75 | STB_ARMS, USB_PACE, HELDOUT_LEARNED, TABLE_GAIN | `out/feat_all/stb_scNODE_log.json`, `stb_PISDE_log.json`; `out/calibrated_table.csv` |
| Sec. 3.2, App. C | second kernel setting adds at most 0.003; five of 78 pairs add information before correction: Pyro-Velocity LARRY +0.037 [0.014, 0.062] (p 0.002, Holm 0.14), scNODE haem. +0.031 [0.008, 0.057], cellDancer reprog. +0.013 [0.004, 0.022], dynamical velocity kernel reprog. +0.013 [0.001, 0.025], VeloVAE reprog. +0.012 [0.001, 0.024]; none after Holm over the 78 pairs; 15 of 78 worse than the walk alone | INCREMENT | `out/incremental.csv` (`p`; Holm over its 78 rows that are not sanity rows) |
| Sec. 4 | kernel AUROC 0.81 on LARRY | TABLE_GAIN | `out/calibrated_table.csv` (`kernel_auroc` 0.808) |
| Sec. 4 | haem. early-cell graph 0.830 vs all cells 0.824 | CT_KERNELS, SCORE | `out/ctm_fate_scores.csv` rows `cr_conn_early_n30_p30_d1`, `cr_conn_all_n30_p30_d1` |
| Sec. 4 | LARRY day-2-only graph lowers the kernel to 0.76-0.78 | LARRY_KERNELS | `out/refint_d2*` (`67_reference_intervals.py` over `out/feat_d2/cr_conn_*` from `29 --d2-only`) |
| Sec. 6 | ladder 0.785 / 0.776 / 0.739 / 0.810 | LADDER | `out/ladder_fate.csv` |
| Sec. 5, App. H | kernel AUROC 0.49, 0.67, 0.83, 0.98 by priming; gain at most 0.02 at 0.98 | SIMULATION | `out/mechanism_sim.csv` |
| Sec. 3.2, Sec. 5 | every pair resolves 0.097 (band 0.048-0.097), 42 of 78 resolve 0.048; MDD 0.013-0.077 | RESOLUTION | `out/resolution.csv`, `logs/RESOLUTION.log` |
| Sec. 6 | random error erodes the gain towards zero; shuffled velocity at or above the kernel | SIMULATION | `out/mechanism_sim_noise.csv` |
| Sec. 6 | an added decay term only shrinks the gain; delta = -0.5 gives -0.02 to -0.05 | SIMULATION | `out/mechanism_sim_wrong.csv` |
| Sec. 7 | labelling: six of six comparisons separate | LABELLING | `out/labelling_{hsc,rpe1,organoid}.csv` |
| Sec. 7 | cell cycle 0.439 vs neighbour average 0.263 | LABELLING | `out/labelling_rpe1.csv` (reference `cycle`) |
| Sec. 7 | scNODE, OT-CFM, SB-CFM, USB close 29-35% on LARRY; exact OT 29%; PI-SDE 14% on reprog.; PACE below independent pairing | HELDOUT_LEARNED, USB_PACE | `out/heldout/summary.csv`, `out/heldout/summary_110.csv` |
| App. F | Waddington-OT's interpolation closes 59-81% (LARRY), 9-12% (reprog.) | HELDOUT | `out/ot_interpolation.csv`, `out/ot_interpolation_ctr.csv`; share = (R - I) / (R - P) from Waddington-OT's validation summary (names R, I, P), per seed; no script in `code/` writes the range (`93_ladder.py` applies the formula to LARRY only and reads preprint outputs) |
| App. A | StationaryOT reprog. tolerance reached 3.0e-5 vs 5.6e-5 | OT_ARMS | `out/feat_ctr/snap_statot_log.json` |
| App. A, App. G | full labelling reference has cosine 0.48 with its own decay term (organoid); organoid gene space 0.092 vs 0.114 | LABELLING | `out/labelling_organoid.csv` (rows with reference `labelling`) |
| App. A (i) | our first PRESCIENT run with the published read-out: r 0.06 | PRESCIENT_REPRO | `out/prescient_check/resim_none.npz`, `logs/PRESCIENT_REPRO.log` |
| App. A (ii) | published LARRY settings, no weights: 0.054 +- 0.010 | PRESCIENT_REPRO | `out/prescient_check/repro_none_s*/result_none_seed*.json` |
| App. A (iii) | full data 0.082 +- 0.019 / 0.159 +- 0.017; KEGG on our object 0.174 +- 0.016; main-task gains -0.06 to -0.16; 40% reach neither fate | PRESCIENT_REPRO | `out/prescient_check/full_{none,kegg}_s*/result_full_*_seed*.json`, `repro_kegg_s*/result_kegg_seed*.json`, `logs/PRESCIENT_REPRO.log`; mean +- SD over seeds computed from the per-seed files (no aggregation script) |
| App. A, version items | torch 2.8 / CUDA 12.8 environment; MIOFlow 1c6ceb4; PI-SDE on GPU | STB_INSTALL | `code/install_sctimebench.sh`, `code/install_mioflow_old.sh`; `ext/env_stb_freeze.txt` |
| App. C | recalibrated Brier (109): 3 of 78 pairs better than the kernel (Pyro-Velocity and cellDancer LARRY -0.024 / -0.022, VeloVAE haem. -0.003), 41 worse, 34 not separated | BRIER | `out/brier.csv` (`better_cal`; rows `kernel, other setting` are sanity rows) |
| App. D | six terminal-state definitions: walk 0.78-0.82, velocity kernel below under every definition | TERMINAL_SIM | `out/terminal_states_alt.csv` |
| App. D | trifurcation: true dynamics add +0.06 to +0.12; growth changes gains by <= 0.001; shuffled +0.01 to +0.02 | TERMINAL_SIM | `out/mechanism_multi.csv`, `out/mechanism_multi_noise.csv` |
| App. D | clones whose present state leaves fate open (thirds of the classifier margin) | HARD_CELLS | `out/hard_cells_{larry,ctm,ctr}.csv` |
| App. D | the walk plus a little direction: split-validated gains, real-time kernel +0.016 [0.002, 0.030] at w = 0.2 on all clones (25% of splits above zero) | MIX | `out/mix111_scores.csv`, `out/mix111_ctm_scores.csv` |
| Sec. 3.2, App. D | read-out: none of 27 learned-model pairs above the walk on fully reached clones | READOUT | `out/readout_check.csv` |
| Sec. 7, App. G | full labelling reference: five of six comparisons separate; organoid gene space does not | LABELLING | `out/labelling_{hsc,rpe1,organoid}.csv`, rows with reference `labelling` |
| Abstract, Contributions, Sec. 3.2, App. D | six fates on LARRY (771 clones): walk 0.893 (0.879-0.903); ten learned models -0.13 to -0.22; Pyro-Velocity -0.002, cellDancer +0.008 [-0.002, 0.021]; StationaryOT +0.012 [0.003, 0.024], p 0.001, Holm 0.0125 over 25, above 12 of 18 settings; megakaryocytes +0.060 [0.010, 0.126], five velocity kernels there +0.057 to +0.070; four fates with >= 30 clones +0.003 | MULTIFATE | `out/multifate117_larry.csv`, `out/multifate117_larry_perfate.csv`, `logs/MULTIFATE.log` |
| Sec. 3.2 | Holm correction over the 78 gains: 41 below, 36 not separated, 1 above (Pyro-Velocity LARRY, adjusted p 0.041); per-pair 95%: 57 / 19 / 2 | MULTIPLICITY | `out/multiplicity118.csv` (`p`, `p_holm`, `separated_holm`); the script first reproduces every interval of `out/calibrated_table.csv` |
| Contributions, Sec. 5, Sec. 6, App. D | learned-model pipeline on simulated snapshots: bifurcation OT-CFM -0.04 to -0.07 below the walk, classifier level with it; loop walk 0.46-0.50, OT-CFM +0.12 / +0.19; on LARRY nine of ten learned models 0.10-0.23 below the walk | LEARNED_CONTROL, TABLE_GAIN | `out/learned_control119.csv` (one row per geometry, priming, delta, seed); `out/calibrated_table.csv` |
| Sec. 3.2, App. E | four further methods (CytoTRACE kernel, Palantir, VIA, StaVia): 12 pairs, 10 below, 2 not separated, 0 above | FURTHER | `out/families/families_scores.csv` (`separated`, rows with `new` True) |
| Sec. 3, Sec. 3.1, Sec. 3.2, App. C, App. E, Table 8 | PBA, FateID (run here) and the held-out clonal estimate: AUROC on LARRY / haem. / reprog. PBA -0.008 / -0.228 / -0.021, FateID -0.094 / -0.089 / -0.067, held-out +0.066 / +0.027 / +0.022 (n.s.); PBA LARRY Pearson +0.088 [0.048, 0.136], recalibrated Brier +0.006, accuracy +0.025, total variation +0.017, each beyond every walk setting; test cells: held-out r 0.512 (published 0.485), PBA level on all five metrics (r 0.362; published 0.162), FateID below (r 0.118; published 0.225) | BENCH, PEARSON, METRICS, PUBLISHED_TEST | `out/metrics137.csv`, `out/pearson_gain.csv`, `out/weinreb_test_metrics.csv`, `out/metrics_band139.csv` (walk band) |
| App. E | PBA's source rate on LARRY: 0.0005 / 0.005 / 0.05 / 0.5 give Pearson gain -0.084 / -0.027 / +0.088 / +0.003 and AUROC gain -0.002 / -0.008 / -0.008 / -0.068; PBA own-population probability on LARRY 0.005-0.999 | BENCH (`145_pba_heldout.py --source --tag`, `145b_pba_scale.py`) | `out/pba_scale.csv`; `out/feat_all/snap_pba_log.json` |
| App. E | MultistageOT's metrics: walk raw accuracy 0.463 (14 of 25 methods above it), recalibrated 0.677, cellDancer above (+0.034 [0.012, 0.056]), velocity + connectivity at the edge (+0.025 [0.000, 0.049]), learned models 0.08-0.22 below; recalibrated total variation lower than the walk for Waddington-OT, the two scVelo kernels, the CytoTRACE kernel, Pyro-Velocity and cellDancer by 0.014-0.043 | MULTIFATE, METRICS | `out/families/multistage_metrics.csv` (124), table by 125 in `out/families/further_tables.tex`; majority class 0.380 in `logs/FURTHER.log` |
| Sec. 4, Sec. 5, App. E | no-motion read-out 0.524 / 0.745 / 0.857; reprogramming higher than all 15 methods | FURTHER, TABLE_GAIN | `out/families/families_scores.csv` (`snap_nomotion`); `out/calibrated_table.csv` |
| Sec. 4, App. E | CytoTRACE kernel minus its shuffled ordering: LARRY -0.023, reprog. -0.019 | FURTHER | `out/families/families_pairs.csv` |
| Sec. 5, App. E | sampling-day ordering +0.020 [0.006, 0.036] (LARRY), above the band 0.794-0.816; +0.007 [0.003, 0.011] over six fates; diffusion pseudotime -0.033, CytoTRACE -0.025 | FURTHER | `out/families/families_scores.csv` (`cr_ct_day`, `walk_min`, `walk_max`, `cr_pseudo`); `out/families/multifate_new.csv` |
| Sec. 6, App. E | shuffled days: OT-CFM / SB-CFM 0.520 / 0.536 vs 0.697 / 0.686 (LARRY); reprog. real minus shuffled -0.049 / -0.045; fit LARRY day 4 6.39-6.48 | FURTHER | `out/families/families_pairs.csv`; fit in `logs/FURTHER.log` |
| App. E | CytoTRACE Spearman with day 0.22 / 0.24 / 0.30; Palantir and VIA coherence on haem. 0.05-0.78 / 0.41-0.90; six fates with 30 predictors (rerun 2026-12-06), StationaryOT Holm p 0.015, sampling-day ordering +0.007 [0.003, 0.011] | FURTHER | `out/feat_{all,ctm,ctr}/cytotrace_log.json`; `out/feat_ctm/palantir_via_log_*.json`; `out/families/multifate_new.csv` |
| Sec. 2, Sec. 3.2, App. C | Pearson r: one of 78 pairs above the walk (Pyro-Velocity LARRY +0.038 [0.006, 0.080], Holm 0.63), 52 below, 25 not separated, 40 below after Holm; MDD 0.019-0.241; cellDancer LARRY -0.261; CytoTRACE kernel LARRY +0.055 [0.026, 0.087] by Pearson vs -0.025 [-0.045, -0.006] by AUROC; walk predictions on LARRY median 0.60, IQR 0.58-0.66; Spearman: Pyro-Velocity and cellDancer above the walk on LARRY (0.595, 0.596 vs 0.551), none on haem. (0.440), two on reprog. (VIA, pseudotime kernel) | PEARSON, FURTHER | `out/pearson_gain.csv` (`separated`, `p_holm`, `mdd`, `rho`, `walk_rho`), quartiles in `out/pearson_gain.log`; AUROC gain in `out/families/families_scores.csv` |
| App. C, App. D | definitions of the walk, the fields without dynamics and the simulated changes to the velocity | - | `96_conn_kernel.py`, `02c_cellrank.py` (absorption), CellRank 2.0.7 `ConnectivityKernel`; `92_ladder_kernel.py`; `98_mechanism_sim.py` (code) |
| Sec. 7, App. F | share of the gap closed, (W_ind - W) / (W_ind - W_floor), W exact 2-Wasserstein in a 30-PC PCA of the first and last days, up to 2,000 cells | - | `106_heldout_common.py`, `106_heldout_refs.py`, `106_heldout_summary.py` (code) |
| Sec. 6, App. D, Contributions | a field without dynamics lowers the score: zero-mean noise 0.752-0.790 over five permutations (gain -0.020 to -0.058), shuffled unspliced 0.764-0.786; uniform weights +0.003 [-0.002, 0.009]; noise -0.001 to -0.008 at 0.25x and -0.078 to -0.106 at 2x CellRank's softmax scale; the decay term sends early cells elsewhere (neutrophil+monocyte mass 0.23 vs 0.54) | FIELDS | `out/below_walk132.csv`, `out/kernel_cost134.csv`; printed by `136_mechanism_numbers.py` into `out/mechanism_numbers.txt` |
| Sec. 6, App. D | simulation: reversed true velocity -0.013 / -0.044 (delta 0, priming 0.1 / 0.2); decay alone, pull to centre and noise within 0.01 of the walk; noise -0.001 at CellRank's scale, -0.030 at 4x; largest transition 0.16 (simulation) vs 0.19 (LARRY) | FIELDS | `out/sim_no_forward133.csv`, `out/sim_softmax135.csv`; `out/mechanism_numbers.txt` |
| App. D | the decay term's shared part -0.093 (mass 0.02); noise averaged over permutations -0.024 [-0.039, -0.009]; noise at 0.25 / 0.5 / 1 / 2x the softmax scale -0.005 / -0.021 / -0.049 / -0.089 (means over three permutations) | FIELDS | `out/below_walk132.csv`, `out/ladder_axis130.csv`, `out/kernel_cost134.csv`; `out/mechanism_numbers.txt` |
| App. A | USB read-out corrected 2026-12-01: descendants with no annotated neighbour do not vote (19% of endpoints on LARRY, 29% on haem.); gain -0.206 -> -0.105 (LARRY), -0.119 -> -0.106 (haem.) | USB_PACE, TABLE_GAIN | `out/feat_{all,ctm}/snap_usb_run_log.json` (`rule`, `unlabelled_endpoint_share`); `out/calibrated_table.csv` |
| Sec. 8 | walk 0.808 / 0.824 / 0.841, band up to 0.021; detectable gain about 0.02 for predictions close to the walk, 0.05-0.08 otherwise; megakaryocytes +0.060; real-time mix +0.016 | TABLE_GAIN, RESOLUTION, MULTIFATE, MIX | `out/calibrated_table.csv` (`mdd`), `out/resolution.csv`, `out/multifate117_larry_perfate.csv`, `out/mix111_scores.csv` |
| App. B | settings compared by fit: OT-CFM / SB-CFM g50k best (3.99 / 4.22); PACE preset per data set; USB growth 10 (LARRY), 15 (haem., reprog.) | COUNTS | `out/fit_choice.txt` (`131_fit_choice.py`) |
| App. H | task sizes, terminal states, read-outs, simulations, day-2 classifier, couplings, CellRank kernels | COUNTS and the method stages | `out/task_counts.txt` (`129_task_counts.py`); method logs as in the rows above |
| Abstract, Contributions, Sec. 3, Sec. 3.2, App. C | five metrics on the 78 pairs (below / n.s. / above; above after Holm): AUROC 57/19/2 (1), Pearson r 52/25/1 (0), recalibrated Brier 41/34/3 (2), accuracy 22/52/4 (2), total variation 54/16/8 (2); the Holm survivors are Pyro-Velocity and cellDancer on LARRY (Brier score, accuracy, total variation; Pyro-Velocity also AUROC); no learned model above on any metric (main versions) | METRICS | `out/metrics137.csv`, `out/metrics_table.tex`, `logs/METRICS.log` |
| Sec. 3.2, App. C | the nine pairs above the walk on a calibration-dependent metric exceed all 18 walk settings: Pyro-Velocity and cellDancer LARRY by at least 0.020 (Brier +0.024 / +0.022, accuracy +0.053 / +0.081, total variation +0.042 / +0.048); the other seven: real-time kernel LARRY accuracy +0.048 [0.007, 0.086] and total variation +0.010, veloVI LARRY accuracy +0.046, total variation +0.009 to +0.013 (dynamical and velocity + connectivity kernels LARRY, Waddington-OT haem., StationaryOT reprog.), VeloVAE haem. Brier +0.003 and total variation +0.004; a second walk setting differs by 0.005-0.008 in total variation; raw walk accuracy 0.53 (LARRY), raw Brier 0.262 (haem.) | METRICS | `out/metrics_band139.csv`, `out/metrics137.csv` |
| Sec. 3.2, App. C | squared error against the fate share (78 pairs, below / n.s. / above): 42/33/3 after the dominant-fate recalibration (Pyro-Velocity +0.022 and cellDancer +0.020 on LARRY, both after Holm; VeloVAE haem. +0.002), 46/29/3 after one fitted to the share; the other five pairs above on total variation at most +0.006, all intervals covering 0; total variation after the share recalibration 57/14/7, three above after Holm; LARRY mean abs(p - 0.5): CellRank kernels 0.18-0.19, Pyro-Velocity 0.20, cellDancer 0.22, walk 0.15; Pyro-Velocity / cellDancer squared error on pure clones +0.020 / +0.019, on mixed clones -0.006 / -0.012 | METRICS | `out/share140.csv` (`140_share_score.py`; `gain_pure`, `gain_mixed`, `sharpness`) |
| App. E | six fates after recalibration: total variation lower than the walk for Waddington-OT, the two scVelo kernels, the CytoTRACE kernel, Pyro-Velocity and cellDancer (0.014-0.043); squared error closer for the two scVelo kernels, the CytoTRACE kernel and cellDancer (0.014-0.027), Waddington-OT (+0.015) and Pyro-Velocity (+0.006) not separated | METRICS | `out/families/multistage_sq141.csv` (`141_multistage_sq.py`) |
| Sec. 3.2, Sec. 6, App. D (Table 8) | Pyro-Velocity seeds 42 / 0 / 1 / 2: AUROC 0.843 / 0.836 / 0.838 / 0.835, gains +0.027 to +0.035, each above all 18 settings (seed 42 reproduces the main run); controls: its velocities on the shared moments 0.818 (+0.010 [-0.023, 0.042]; -0.025 [-0.045, -0.007] against the main run), shuffled velocities on its state 0.821 (+0.014 [0.000, 0.028]; -0.022 [-0.040, -0.006]), scVelo steady state on its state 0.807 (-0.001; -0.036); cellDancer shuffled 0.777 (-0.030 [-0.053, -0.007]; -0.051 [-0.071, -0.030]); cellDancer's expression state equals the moments (ratio 1 to 1e-7) | PYRO_CHECK | `out/pyro_check.csv` (`158_pyro_check.py`, `run_158.sh`, `run_158_cd.sh`), `logs/vm/158_*.log` |
| App. A, App. B (Table 3) | scDiffEq fit: LARRY 5.42 / 5.91 (2,344 of 4,638 early cells reach no terminal state), haem. 8.28 (94), reprog. 7.03 / 6.42; reprog. resumed from its last checkpoint with --chunk 2000 (fit check 7.031 / 6.422 against 7.028 / 6.418 at the end of training) | SCDIFFEQ | `out/feat_{all,ctm,ctr}/snap_scdiffeq_run_log.json`, `logs/vm/157_scdiffeq_*.log` (the failed run in `157_scdiffeq_ctr.gpu_oom.log`) |
| App. C | scoring tool (kernel, band, gain, MDD, increment) | TOOL_CHECK | `tool/tests/test_core.py`; reproduces the LARRY StationaryOT gain -0.011 (-0.023 to 0.002) and increment 0.001 |
| App. H | CellTag-multi splicing counts (re-quantified from SRA): all 37,380 haem. and 27,960 reprog. cells matched; per-cell totals against the GEO matrices: reprog. median ratio 1.00 and log r above 0.9999 in every library, haem. day 2.5 1.01 (log r 1.000), day 5 0.83 (log r 0.996; the GEO day-5 matrices also count intronic reads); unspliced share 0.18 / 0.17; 31,053 of 31,056 genes | CT_VELO | `out/ctm_velo/solo/<GSM>_log.txt` (per library), `out/feat_ctm/velocity_layers_log.json`, `out/feat_ctr/velocity_layers_log.json`, `logs/ctm_velo_hsc.log`, `logs/ctm_velo_reprog.log` |

The seven further velocity methods and scDiffEq (stages VM_INSTALL, VM_PREP, VM_RUNS, SCDIFFEQ; added 2026-12-05) run after CT_VELO and before SCORE, and the checks of the two pairs above the walk (PYRO_CHECK, 2026-12-06) after TABLE_GAIN; their environments and the shared velocity objects live on a scratch disk (`VENV_ROOT`, `VF_SCRATCH`, RAM-disk defaults) and are rebuilt by those stages. For the paper's run `VENV_ROOT` was `ext/vm_envs` on the data disk (7.3 GB), since a server reboot on 2026-12-05 wiped the RAM disk; the shared objects (2.3, 1.6 and 1.0 GB) stayed in `/dev/shm/vf_velo`. cellDancer runs one data set at a time with 16 workers (`CD_JOBS`; three runs at 48 workers exhausted 755 GB); scDiffEq on reprogramming simulates 2,000 start cells per call (`--chunk`, set in `run_157.sh`). CoSpar (stage COSPAR), USB and PACE (stage USB_PACE) are scored in the paper and run before PACE_PICK and SCORE, in the
order of `code/run_fold3.sh`.

Test run (2026-11-26): the light stages (PACE_PICK, SCORE, PUBLISHED_TEST, FIG1, TABLE_GAIN, FIG2,
RESOLUTION, FIG3, INCREMENT, BRIER, FIG_CONCEPT, TOOL_CHECK, FIGURES_COPY) ran end to end in an isolated
root on copies of the method outputs; `calibrated_table.csv`, `weinreb_test_scores.csv`,
`resolution.csv`, `incremental.csv`, `brier.csv` and both CellTag-multi score tables were identical to the
live ones (largest difference 1.6e-8). Method-training stages were not rerun.

## Software versions

| environment | used by | versions (as recorded) |
|---|---|---|
| `env` (analysis) | 02-03, 29, 51, 66, 67, 70, 92, 97-104, 105_diag, 106_summary, 107_score, tool | python 3.11.16, numpy 2.4.6, scipy 1.16.3, pandas 2.3.3, scikit-learn 1.9.1, anndata 0.12.19, scanpy 1.11.5, scvelo 0.3.4, velovi 0.3.1, scvi-tools 1.4.2, cellrank 2.0.7, matplotlib 3.11.2, torch 2.11.0 (+cu130), loompy, igraph, pygam (unpinned). Build commands in `README.md` ("Reproducing") |
| `env_ot` | 41, 43, 90, 94, 105 (except diag), 106_refs/cfm | python 3.11.16; StationaryOT (statot) 0.0.14 (imported through a CellRank-1 shim in `41`); wot 1.0.8.post2; moscot 0.5.2 with jax 0.10.2 (CPU); PRESCIENT (installed, version not recorded; `105` follows repository gifford-lab/prescient commit 50971c7); numpy 2.4.6, scipy 1.17.1, POT 0.9.7.post1, anndata 0.12.19, scanpy 1.11.5; torchcfm 1.0.7 (94). No build script in `code/` |
| `ext/env_stb` | 100, 106_stb | venv on env_ot's python 3.11; scNODE's pinned requirements (torch 2.8, CUDA 12.8), POT, torchsde, trampoline, boltons, Squidiff, scTimeBench (editable; commit not recorded); MIOFlow replaced by commit 1c6ceb49841b17d178d4795439182b57250b467d (phate, graphtools, torchdiffeq, seaborn added). `install_sctimebench.sh` writes the full `pip freeze` to `ext/env_stb_freeze.txt` |
| `env_dyn` | 91, 91b | dynamo 1.5.3, scvelo 0.3.4. No build script in `code/` |
| `ext/env_cospar` | 107_state | cospar 0.6.0 with numpy 1.26.4, scipy 1.13.1, numba 0.60, scikit-learn 1.5.2, umap 0.5.7, scanpy 1.10.4 (freeze in `ext/env_cospar_freeze.txt`) |
| `ext/env_usb` | 110_usb | USB clone at commit 0cad29b (github.com/Sirin6/USB; no licence: used for research, not redistributed); torch with RTX 5090 kernels; set up by hand |
| `ext/env_pace` | 110_pace | PACE clone at commit 5f5a10e (github.com/AI4Science-WestlakeU/PACE, MIT); its requirements plus attrs and torchcde; set up by hand |
| `$VENV_ROOT/env_pyro` | 154 | venv on `env` (`--system-site-packages`); pyrovelocity 0.4.5, scvi-tools 1.1.6, jax/jaxlib 0.4.35, flax 0.10.2, numpyro 0.16.1, chex 0.1.87, optax 0.2.4, orbax-checkpoint 0.10.2, altair 5.4.1, and env's numpy 2 (scvi-tools 1.1.6 pulls numpy<2 into the venv, which the script then removes; one pip call with numpy>=2 does not resolve). Built by `install_velocity_methods.sh`, as are the rows below |
| `$VENV_ROOT/env_unitvelo` | 152 | venv on `env`; unitvelo 0.2.5.2, tensorflow 2.22.0, tf_keras 2.22 (run with `TF_USE_LEGACY_KERAS=1`, on CPU) |
| `$VENV_ROOT/env_velovae` | 153 | venv on `env`; velovae 0.1.2 |
| `$VENV_ROOT/env_dynamo` | 156 | venv on `env`; dynamo-release 1.5.3, h5py |
| `$VENV_ROOT/env_scdiffeq` | 157 | venv on `env`; scdiffeq 1.1.5, POT 0.9.5 |
| `$VENV_ROOT/env_celldancer` | 155 | conda python 3.9; celldancer 1.1.7 installed without dependencies, then torch 1.10.0, pytorch-lightning 1.5.2, numpy 1.20.3, pandas 1.3.4, anndata 0.8.0 and the other 2021 pins listed in the script |

## Hardware and wall time (where recorded)

- GPU: one CUDA device for veloVI (`02_features.py`); NVIDIA RTX 5090 for the scTimeBench
  methods (hence the single torch 2.8 / CUDA 12.8 environment); GPU also for PRESCIENT, flow
  matching and the 106 held-out runs.
- LARRY feature stage about 50 min (the dynamical fit on 49,302 cells is 13 min on 16 cores);
  evaluation stage (`03_evaluate.py` and the preprint evaluations) about 2 h on 28 cores; peak
  memory about 75 GB (`reproduce.sh`, `README.md`).
- StationaryOT on reprogramming: the first run at tolerance 1e-9 ran 3.5 h and ended at 1.08 times
  the tolerance without saving; rerun at 2e-9 (`run_ctr_statot2.sh`).
- CellTag-multi splicing layer (CT_VELO): 430 GB of SRA reads over 30 runs, read into a RAM disk
  (one run's decoded reads take up to about 220 GB, plus the index and the next run's download, so
  `/dev/shm` needs about 300 GB free); about 25 min per large run alone, 10-15 min per run pipelined, under 9 h for all 30 on
  128 cores and 755 GB RAM; the velocity kernels (148) about 8 min per data set on 16 cores.
- Further velocity methods and scDiffEq (VM_INSTALL to SCDIFFEQ, 2026-12-05/06, one RTX 5090 per GPU run):
  environments about 2 min to install, shared objects about 3 min; per data set (LARRY / haem. / reprog.)
  veloVI 11 / 17 / 9 min and Pyro-Velocity 17 / 12 / 8 min on GPU, dynamo 4-6 min, VeloVAE 2.4 / 3.7 / 2.9 h
  on GPU, UniTVelo 4.2 / 3.0 / 2.2 h on CPU (16 threads), cellDancer 2.9 / 1.0 / 0.5 h at 16 workers
  (peak about 10 GB per worker on LARRY), scDiffEq training 4.1 / 3.5 / 4.2 h on GPU (2,500 epochs) and
  its simulations minutes (reprog. resumed from its checkpoint, so its `seconds` field counts only the
  resumed part).
- Disk: about 3 GB for the LARRY deposit, 4.0 GB for `GSE216521_RAW.tar`, 2.07 GB for the
  GSM4185642 normalised counts (optional stage).
- No wall time was recorded for the other stages.

## TODO stages and reconstructed commands

Written as commented TODOs in `reproduce.sh` (arguments not recoverable from docstrings or
`README.md`):
- `100_sctimebench_fate.py` scIMF 1,000-epoch variant (Table 3 note): `--set`/`--tag` not recorded.
- Input preparation not scripted in `code/`: `data/labelling/{hsc_small,hsc_published_velocity,
  rpe1_small,organoid_small}.h5ad` (from dynamo's sample data); `data/kegg/*.csv` (KEGG REST mmu04110, mmu04210).

Commands written from the scripts' documented usage and defaults, because the exact call was not
recorded: `41_ot_fate.py --method statot|wot|moscot` (script defaults) on all three data sets;
`43_prescient_fate.py` on all three; `94_flow_matching_fate.py --tag _g50k --scale global --steps
50000` on the CellTag-multi data (the tag is the one `99_calibrated_table.py` reads); `96_conn_kernel.py`
modes; `29_expression_kernel.py` on `feat_all`; `90_ot_interpolation.py` on reprogramming; the
noise and wrong-direction grids of `98_mechanism_sim.py` (taken from the reported tables); the output
directories of 43, 105 and 107. Environment builds for `env_ot` and `env_dyn` are not scripted.

