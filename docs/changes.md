# What's New

## 26.3.0 (December 22, 2026)

### 🛠 Breaking Changes

* Stop on the first crash by default by @tsalo in https://github.com/PennLINC/qsiprep/pull/1239

### 🎉 Exciting New Features

* Add MNI152NLin2009cAsym to default output spaces by @tsalo in https://github.com/PennLINC/qsiprep/pull/1217
* Cut the working-directory size of the resampling and QC stages by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1215
* Add --force t2w-based-dwiref to place DRBUDDI-corrected groups by their T2w by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1232
* Reuse sMRIPrep anatomical derivatives with --derivatives by @tsalo in https://github.com/PennLINC/qsiprep/pull/1229
* Add --dwiref-definition session by @tsalo in https://github.com/PennLINC/qsiprep/pull/1240

### 🐛 Bug Fixes

* Keep merged-series figures in the HTML report by @tsalo in https://github.com/PennLINC/qsiprep/pull/1210
* Fix dseg ventricle typo by @psadil in https://github.com/PennLINC/qsiprep/pull/1214
* Restrict the DWI brain mask to the acquired field of view by @tsalo in https://github.com/PennLINC/qsiprep/pull/1233
* Orient the gradient deviation map with the transforms that resampled the data by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1235
* Discourage Patch2Self until DIPY releases its fix by @tsalo in https://github.com/PennLINC/qsiprep/pull/1222
* Write one space-ACPC_desc-preproc_T2w with --anat-modality T2w by @tsalo in https://github.com/PennLINC/qsiprep/pull/1238
* Plot the acquired b-vectors in the sampling-scheme report by @tsalo in https://github.com/PennLINC/qsiprep/pull/1236

### Other Changes

* Stop reusing stale test images in CircleCI by @tsalo in https://github.com/PennLINC/qsiprep/pull/1219
* Resample DIFFPREP output once, through its transforms by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1223
* Use the svht_denoise v0.1.20261202 release by @tsalo in https://github.com/PennLINC/qsiprep/pull/1226
* Merge T2w images before registering them to the T1w, and resample each into ACPC once by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1228
* Record the ruff version qsiprep pins in AGENTS.md by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1224
* Prepare every b=0 registration input the same way by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1237
* Validate the input dataset with the schema-based BIDS validator by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1231

**Full Changelog**: https://github.com/PennLINC/qsiprep/compare/26.2.0...26.3.0


## 26.2.0 (November 12, 2026)

### 🛠 Breaking Changes

* Add new `--output-spaces` parameter by @tsalo in https://github.com/PennLINC/qsiprep/pull/1127
* Write preprocessed DWI in anat and dwiref spaces, with per-output native resolutions by @tsalo in https://github.com/PennLINC/qsiprep/pull/1205
* Disable GRE-seeded DRBUDDI and unpile by @tsalo in https://github.com/PennLINC/qsiprep/pull/1208

### 🎉 Exciting New Features

* Warn users about newer releases and flagged versions by @tsalo in https://github.com/PennLINC/qsiprep/pull/1188
* Add denoiser-map, Jacobian and b=0 tSNR summaries to desc-image_qc.tsv; test eddy-current confounds by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1203

### 🐛 Bug Fixes

* Handle --ignore fov consistently by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1189
* Prevent dwidenoise2 segfaults (non-shelled data, zeroed background); stop on crashed or NaN output by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1165
* Build Jacobian weights in parallel; make conda-meta readable for non-root runs by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1197

### Other Changes

* Faster, smaller DWI derivatives: 3D Jacobian map, 4D sinks in workers, ISA-L gzip by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1190
* Fix the help text crash and test that --help renders by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1191
* Run compose_transforms on omp_nthreads threads by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1192
* Fix the --help test after --output-spaces landed by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1194
* Write the preprocessed DWI and anatomicals as float32 by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1195
* Bake the adult TemplateFlow templates into the Docker image by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1193
* Update contributing guidelines and PR template by @tsalo in https://github.com/PennLINC/qsiprep/pull/1198
* Write the denoisers' noise and rank maps as derivatives by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1196
* Skip PR template checks on Dependabot PRs and validate fork lockfiles read-only by @tsalo in https://github.com/PennLINC/qsiprep/pull/1201
* Make the iterative averaging for templates more robust by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1202
* Stop the lockfile workflow from committing version-only churn by @tsalo in https://github.com/PennLINC/qsiprep/pull/1204
* Split lockfile automation so PR code never runs with a write token by @tsalo in https://github.com/PennLINC/qsiprep/pull/1207

**Full Changelog**: https://github.com/PennLINC/qsiprep/compare/26.1.1...26.2.0


## 26.1.1 (October 15, 2026)

### 🐛 Bug Fixes
* Correct the methods boilerplate by @tsalo in https://github.com/PennLINC/qsiprep/pull/1187

**Full Changelog**: https://github.com/PennLINC/qsiprep/compare/26.1.0...26.1.1


## 26.1.0 (October 14, 2026)

26.1.0 is the official release after 26.1.0rc1. Many command-line
options were renamed or removed since 26.0.0, and `--distortion-group-merge` now defaults to
`concat`: read {doc}`upgrading` before reusing a 26.0 command line.
Three options that 26.1.0rc1 accepted are gone: `--dwidenoise2-config` is now
`--denoise-config`, `--sdc-anat-reference auto` was removed (name the reference explicitly), and
`--force jacobian` was removed along with the TORTOISE T2Wreg correction it applied to.

### 🎉 Exciting New Features

* SynB0 + TOPUP corrects DWI series that no fieldmap reaches, with every head motion
  method, when `--sdc-anat-reference synb0` asks for it; after DIFFPREP and SHORELine, TOPUP
  runs on the motion-corrected b=0 and a synthetic b=0 generated from it, in FSL's LAS+
  orientation. Fieldmap-less correction stays off by default, as in every earlier release.
  `--sdc-fieldmapless-method {topup,syn,unpile}` picks the method and `--sdc-anat-reference
  {synb0,invt1w,t2w,none}` its image (SyN can now register to the synthetic b=0);
  `--use-syn-sdc` and `auto` are gone, and a T2w no longer selects a correction by itself.
  A second SynB0 pass runs by default with every head motion method, generating the
  synthetic b=0 again from the b=0 the first field unwarped and running TOPUP again (before
  `eddy`, from the best-scoring b=0 TOPUP received); `--force one-pass-sdc` skips it, and
  the second GRE registration pass with it.

* [unpile](https://unpile.readthedocs.io), an experimental fieldmap-less correction against
  an anatomical image, with every head motion method: `--sdc-fieldmapless-method unpile`
  fits the susceptibility field by matching the motion-corrected b=0 to the subject's T2w
  (`--sdc-anat-reference t2w`, with a rigid refinement of the T2w position fitted jointly,
  on a grid at two thirds of the EPI voxel) or to the synthetic b=0 (`synb0`, two passes
  like SynB0 + TOPUP) with a model of the EPI readout, and the field is applied at the final
  resampling, Jacobian-modulated. A GRE fieldmap that also lists the series is the prior of
  the fit and is refined rather than replaced.

* With `--gradient-file`, `desc-image_qc.tsv` gains the in-brain median, 95th percentile and
  maximum of the applied gradient nonlinearity displacement (`gradwarp_displacement_mm_*`) and
  of the rotation of the diffusion encoding from the gradient deviation map
  (`graddev_rotation_deg_*`).

* `desc-image_qc.tsv` gains image-quality measures from
  [cs_dmri](https://cs-dmri.readthedocs.io) beside DSI Studio's, for both the raw and the
  preprocessed data: `ndc`, `ndc_masked`, `dwi_contrast_ratio`, `dwi_contrast_ratio_masked`,
  `n_outlier_slices`, `fixel_coherence`, `fixel_chain_length`, `gradient_table_ratio`,
  `n_dwi_volumes` and `n_b0_volumes`. A `gradient_table_ratio` above 1 flags a gradient
  table that a permutation or flip of its axes would make more consistent. The masked
  measures use a SynthStrip mask of the mean b=0 image for the raw data and the preprocessed
  brain mask afterwards. DSI Studio's columns are unchanged. The raw-data QC also no longer
  runs twice for series without reverse phase-encoding data.

* Truth-scored integration tests on simulated data: the `trxscan_*` CI jobs generate
  fixtures with [TRXScan](https://github.com/PennLINC/TRXScan) (`qsiprep/tests/trxscan_fixtures.py`)
  and score qsiprep's outputs against the simulator's ground truth
  (`qsiprep/tests/truth_scoring.py`): susceptibility displacement, corrected images,
  coregistration against a recorded subject movement, gradient deviation, and eddy's motion
  parameters.

* FSL BET is gone. Every brain extraction that used it — the fieldmap-magnitude mask of the
  GRE and phase-difference workflows, and the SynthStrip and SynthSeg stand-ins under
  `--sloppy` — now runs `niimath -skullstrip` (AFNI's surface method, no model): 1.5 s and
  90 MB on a 1 mm T2w, Dice 0.96 against SynthStrip, where BET left 18 % of the brain margin
  outside its mask on T2w. Needs a niimath built with `SKULLSTRIP=1` (component image 26.10.1).

* The nonlinear normalization starts from identity, since its input is already ACPC-aligned,
  instead of the full-resolution antsAI search niworkflows runs inside `RobustMNINormalization`
  (~47 s, same transform to 0.2 deg). The ACPC registration keeps the antsAI search, which a
  strongly tilted head needs, except under `--sloppy`, where it starts from a `niimath
  -allineate` affine (1-2 s). Under `--sloppy` the anatomical resamplings also use Linear
  (NearestNeighbor for labels) interpolation.

* Under `--sloppy` the DWI resamplings (the final output grid, the gradwarp and SDC inputs,
  SHORELine's model images) use Linear instead of NearestNeighbor interpolation. Linear costs
  the same, and nearest-neighbor resampling of the final b=0 cost it 0.13 to 0.15 of its
  correlation with the truth in the TRXScan tests, understating every correction's gain.

* The integration matrix is the truth-scored TRXScan runs only. The sixteen end-to-end
  runs on Box-hosted data (tinytensor, DSDTI, DSCSDSI, forrest_gump, maternal_brain_project,
  twoses, csdsi) only checked that files were written; the two reverse-PE ones took 45-50
  minutes each. DIFFPREP gained a truth-scored run of its own (`trxscan_diffprep`), unpile
  against the T2w has one (`trxscan_unpile`), and unpile refining a GRE fieldmap has one
  (`trxscan_gre_unpile`), which also scores the fieldmap-to-EPI registration. The
  fieldmap-less fixture now simulates the non-brain head (TRXScan 0.3.0), so the T2w has the
  scalp and eyes to match against.

### 🐛 Bug Fixes

* `--anat-modality T2w` with a T2w-based distortion correction crashed at workflow build
  (the T2w derivatives were wired from a node that only exists next to a T1w).

* The GRE fieldmap-to-EPI registration (`fmap2ref`) now registers whole-head images with the
  b0 and fieldmap brain masks as metric masks, without histogram matching, and rigidly
  (the production settings used an Affine stage that absorbed the EPI distortion as a 6-12 %
  scale plus a 4-5 degree tilt). On a TRXScan phasediff fixture with a realistic magnitude
  (scalp, receive bias, Gibbs ringing) the registration error against the simulated
  fieldmap offset drops from 4.9 to 0.2 degrees, the field correlation with the truth rises
  from 0.925 to 0.955, and eddy's spurious motion on a static object from 0.33 to 0.002 mm.
  Under `--sloppy` the registration is a translation stage followed by a rigid one, both on a
  regular sampling grid. A single rigid stage on randomly sampled points landed several
  degrees off, and occasionally more than 30, in a few percent of repeated runs, because
  multithreaded ANTs does not repeat a random sample even with a fixed seed. The same
  settings serve the `--sloppy` T2w-to-b=0 registration of unpile and DRBUDDI.

* DRBUDDI's T2w was placed where TORTOISE's own rigid registration to the distorted b=0 put
  it, and that registration started from the `antsAI` rotation search alone, which can land
  several degrees off. The T2w is now registered rigidly to the b=0 with `antsRegistration`
  before it is handed to DRBUDDI, so TORTOISE's own rigid starts from that pose.

* `--sloppy` TORTOISE runs used stage schedules whose smoothing sigmas and pyramid factors
  are in voxels of TORTOISE's ~1 mm grid, so on the coarser sloppy grid they smoothed the
  field 2.5 times too much and recovered about half of it. The sloppy DRBUDDI schedule is
  now TORTOISE's default rescaled to the sloppy grid with fewer iterations.

* Oblique anatomical images are resampled onto an axis-aligned grid instead of having their
  header obliquity discarded, which had moved the anatomy in world space by the obliquity angle
  (21 mm at the brain center for a 5 degree tilt) and misplaced everything evaluated in scanner
  coordinates, gradient nonlinearity correction included.
* `from-ACPC_to-distortiongroup` and `from-ACPC_to-dwiref` transforms now hold the actual
  inverse of the coregistration; they used to be copies of the forward matrix.
* The integration tests read `CIRCLE_CPUS`, the variable CI actually sets.
* After DRBUDDI, the b0-to-T1w coregistration starts from DRBUDDI's undistorted b=0 rather
  than from ``structural_used.nii``, the T2w resampled through DRBUDDI's own rigid
  registration of it: on a TRXScan fixture with a known truth that rigid moved a T2w handed
  over 0.8 degrees off the b=0 frame to 5.3 degrees off, and the DWI landed 5.3 deg / 3.8 mm
  off in ACPC space; from the undistorted b=0 the error is 0.4 deg / 0.4 mm.
* `--distortion-group-merge` with `--hmc-method shoreline` (3dSHORE, more than one iteration)
  no longer crashes at the merged output's `hmcOptimization` datasink
  (`DerivativesDataSink requires a value for input 'in_file'`): the merge workflow now stacks
  the member units' SHORELine iteration summaries (an `input_name` column names the unit) and
  writes that table, which the per-unit path never wrote under a merge.

### Pull requests since 26.1.0rc1

#### 🎉 Exciting New Features

* Two-pass GRE registration, unpile as an experimental fieldmap-less correction, SynB0 second pass on every head motion method by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1182
* Add cs_dmri image-quality measures to desc-image_qc.tsv by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1183
* Add svht option for unringing and denoising by @tsalo in https://github.com/PennLINC/qsiprep/pull/1178
* Bring --dwiref-definition more in line with fMRIPrep's --bold-coreg-level by @tsalo in https://github.com/PennLINC/qsiprep/pull/1176

#### 🐛 Bug Fixes

* Address issues found via ground-truth testing by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1179
* Fix transform and merge QC bugs by @tsalo in https://github.com/PennLINC/qsiprep/pull/1174
* Update dwidenoise2 version with zero-variance voxel bugfix by @tsalo in https://github.com/PennLINC/qsiprep/pull/1167

#### Other Changes

* Denoise each raw DWI series once, at the subject level by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1169
* Use trxscan data for ground truth CI testing by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1173
* Update instructions for ground truth testing by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1180
* Bump qsiplan 0.4.2: curation disables inference by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1171
* Remove unreachable init_pepolar_unwarp_wf by @tsalo in https://github.com/PennLINC/qsiprep/pull/1155
* Revert cbrt change in dwidenoise2 by @tsalo in https://github.com/PennLINC/qsiprep/pull/1168
* Revert changes to dwidenoise2 by @tsalo in https://github.com/PennLINC/qsiprep/pull/1170

**Full Changelog**: https://github.com/PennLINC/qsiprep/compare/26.0.0...26.1.0

## 26.1.0rc1 (September 29, 2026)

### 🛠 Breaking Changes

* Redo the scan grouping so it uses modern BIDS and is easier to understand by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1092
* Rename `--session-id` to `--session-label` by @tsalo in https://github.com/PennLINC/qsiprep/pull/1136
* Remove `--longitudinal` parameter by @tsalo in https://github.com/PennLINC/qsiprep/pull/1126
* Remove `--prefer-dedicated-fmaps` parameter by @tsalo in https://github.com/PennLINC/qsiprep/pull/1125
* Remove `--b0-motion-correct-to` parameter by @tsalo in https://github.com/PennLINC/qsiprep/pull/1124
* Remove `--dwi-only`, `--dwi-no-biascorr`, and `--fs-license-file` by @tsalo in https://github.com/PennLINC/qsiprep/pull/1145
* Rename `--dwi-denoise-window` to `--dwidenoise-window` by @tsalo in https://github.com/PennLINC/qsiprep/pull/1149
* Remove `--denoise-after-combining` by @tsalo in https://github.com/PennLINC/qsiprep/pull/1146
* Rename CLI parameters by @tsalo in https://github.com/PennLINC/qsiprep/pull/1144
* Remove `--anat-only` flag by @tsalo in https://github.com/PennLINC/qsiprep/pull/1151
* Remove `first-alphabetically` option from `--subject-anatomical-reference` by @tsalo in https://github.com/PennLINC/qsiprep/pull/1157
* Replace dwidenoise2 parameter parsing with config file by @tsalo in https://github.com/PennLINC/qsiprep/pull/1156

### 🎉 Exciting New Features

* Add TORTOISE DIFFPREP as a head-motion-correction backend by @tsalo in https://github.com/PennLINC/qsiprep/pull/1066
* Add dwidenoise2 denoising option by @tsalo in https://github.com/PennLINC/qsiprep/pull/1071
* Add `--report-output-level` CLI argument by @tsalo in https://github.com/PennLINC/qsiprep/pull/1087
* Add new gradient plot to htmls by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1104
* Make MRtrix development version available with `--mrtrix-version` by @tsalo in https://github.com/PennLINC/qsiprep/pull/1110
* Support gradient unwarping with TORTOISE by @tsalo in https://github.com/PennLINC/qsiprep/pull/1106
* Allow users to specify 3D or 1D (through-plane) gradient distortion correction by @tsalo in https://github.com/PennLINC/qsiprep/pull/1135
* Add white matter boundary to coregistration figure by @tsalo in https://github.com/PennLINC/qsiprep/pull/1115
* Add SDC displacement maps and figures to derivatives by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1154
* Apply Jacobian weighting to all spatial distortion corrections by @tsalo in https://github.com/PennLINC/qsiprep/pull/1147
* Use GRE fieldmaps inside eddy and to initialize DRBUDDI and T2Wreg by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1159
* Add --force no-csf-synthstrip for the template registration mask by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1162

### 🐛 Bug Fixes

* Replace zero-magnitude b-vectors with [1 0 0] by @tsalo in https://github.com/PennLINC/qsiprep/pull/1059
* Monkeypatch create_cfm to use LPS lesion mask by @tsalo in https://github.com/PennLINC/qsiprep/pull/1058
* Add flexible check for available CUDA version by @tsalo in https://github.com/PennLINC/qsiprep/pull/1057
* Retain magnitude data for complex-valued dwidenoise reportlet by @tsalo in https://github.com/PennLINC/qsiprep/pull/1055
* Set minimum dwi_denoise_window to 3 by @tsalo in https://github.com/PennLINC/qsiprep/pull/1064
* Address inheritance failures by @tsalo in https://github.com/PennLINC/qsiprep/pull/1080
* Use template shape and resolution in anatomical reportlet by @tsalo in https://github.com/PennLINC/qsiprep/pull/1098
* Make sure motion parameters are reported in the same convention for tortoise and eddy by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1084
* Use same cropped FOV for before and after images in reportlets by @tsalo in https://github.com/PennLINC/qsiprep/pull/1100
* Update TORTOISE for Gibbs bugfixes by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1101
* Enforce fixed FOV in figures with context manager by @tsalo in https://github.com/PennLINC/qsiprep/pull/1119
* Remove `--fmap-bspline` parameter by @tsalo in https://github.com/PennLINC/qsiprep/pull/1131
* Remove unused `--fmap-no-demean` parameter by @tsalo in https://github.com/PennLINC/qsiprep/pull/1130
* Stop DWI summary reportlet duplication by @tsalo in https://github.com/PennLINC/qsiprep/pull/1113
* Raise an exception if no files are found for sessions in `--session-id` by @tsalo in https://github.com/PennLINC/qsiprep/pull/1121
* Fix eddy cuda finding by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1158

### Other Changes

* Streamline CircleCI by @tsalo in https://github.com/PennLINC/qsiprep/pull/1049
* Fix CircleCI by @tsalo in https://github.com/PennLINC/qsiprep/pull/1056
* Consistently use acres like other BIDS Apps by @tsalo in https://github.com/PennLINC/qsiprep/pull/1060
* Document --ignore fieldmaps by @tsalo in https://github.com/PennLINC/qsiprep/pull/1065
* Rename figures to follow fMRIPrep's convention by @tsalo in https://github.com/PennLINC/qsiprep/pull/1062
* Configure shared libraries for DSIStudio commands at runtime by @tsalo in https://github.com/PennLINC/qsiprep/pull/1073
* Sync CI setup across LINC BIDS Apps by @tsalo in https://github.com/PennLINC/qsiprep/pull/1075
* Anat biascorr masks by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1078
* Raise deprecation warnings for deprecated parameters by @tsalo in https://github.com/PennLINC/qsiprep/pull/1083
* Replace hyperlink-based references by @tsalo in https://github.com/PennLINC/qsiprep/pull/1088
* Update Python to 3.11 and DIPY to 1.12 by @tsalo in https://github.com/PennLINC/qsiprep/pull/1077
* Rename "diffprep" HMC model options to "tortoise" by @tsalo in https://github.com/PennLINC/qsiprep/pull/1085
* Clean up intramodal template workflows and add boilerplate text by @tsalo in https://github.com/PennLINC/qsiprep/pull/1095
* Fix diffprep boilerplate text by @tsalo in https://github.com/PennLINC/qsiprep/pull/1102
* Control threading in Gibbs by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1103
* Introduce the "workflow compiler" by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1105
* Use TORTOISE's best b=0 picker by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1107
* Add synb0 and reorganize sdc cli options by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1111
* Read the part-phase companions from qsiplan by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1116
* Use ants Affine Initializer (antsAI) for coregistration by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1118
* Replace FUGUE and PRELUDE with niimath by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1139
* Clean up arguments for HMC by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1140
* Handle git annex files correctly when imported from qsiplan by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1112
* Reorganize CLI arguments by @tsalo in https://github.com/PennLINC/qsiprep/pull/1142
* Set NIFTI_INTENT_VECTOR on the synthetic ITK displacement field fixture by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1153
* Fix unit test by @tsalo in https://github.com/PennLINC/qsiprep/pull/1161
* Use numpydoc convention for all docstrings by @tsalo in https://github.com/PennLINC/qsiprep/pull/1160
* FIX: Keep the T2w at its own resolution for DRBUDDI; SynB0 TOPUP on odd dimensions by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1164
* Overhaul docs for 26.1.0 by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1163

**Full Changelog**: https://github.com/PennLINC/qsiprep/compare/26.0.0...26.1.0rc1


## 26.0.0 (April 20, 2026)

### 🐛 Bug Fixes

* Add step to validate eddy config file by @tsalo in https://github.com/PennLINC/qsiprep/pull/1030

### Other Changes

* Add AGENTS.md and cursor rules by @singlesp in https://github.com/PennLINC/qsiprep/pull/1027
* Add failing tests for BIDS-URI IntendedFors and B0Fields by @tsalo in https://github.com/PennLINC/qsiprep/pull/1032
* Fix Python version in CircleCI config by @tsalo in https://github.com/PennLINC/qsiprep/pull/1031
* Add output-resolution argument to sample commands by @arovai in https://github.com/PennLINC/qsiprep/pull/1033
* Address small issues in documentation by @tsalo in https://github.com/PennLINC/qsiprep/pull/1035
* Adopt NiPreps-style packaging by @tsalo in https://github.com/PennLINC/qsiprep/pull/1028
* Rename master branch to main by @tsalo in https://github.com/PennLINC/qsiprep/pull/1042
* Remove undefined `FSFAST_HOME` variable by @tsalo in https://github.com/PennLINC/qsiprep/pull/1043
* Pin pybids version to fix upath protocol compatibility issue by @arovai in https://github.com/PennLINC/qsiprep/pull/1026
* Run pixi lock by @tsalo in https://github.com/PennLINC/qsiprep/pull/1044

### New Contributors

* @singlesp made their first contribution in https://github.com/PennLINC/qsiprep/pull/1027

**Full Changelog**: https://github.com/PennLINC/qsiprep/compare/1.1.1...26.0.0


## 1.1.1 (January 15, 2026)

A small fix to 1.1.0 for synthseg.

* Add CI test for synthstrip by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1020


## 1.1.0 (January 15, 2026)

This release updates the base OS in QSIPrep's Docker image, updating GLIBC.
The CUDA runtime is updated from 11.1.1 to 12.2.2.
The compiled dependencies were rebuilt on the new OS at the exact same versions as 1.0.2
except for:

* FSL updated from 6.0.7.9 to 6.0.7.15 by @psadil in pennlinc/qsiprep_build#18
* FreeSurfer updated from 7.3.1 to 7.4.1 by @MegaByte in pennlinc/qsiprep_build#19
* scipy, numpy, dipy, AMICO updated by @36000 in pennlinc/sqiprep_build#20

### 🎉 Exciting New Features

* Update base image to ubuntu 22.04, CUDA 12.2.2 by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/1019
* Crop images before plotting by @tsalo in https://github.com/PennLINC/qsiprep/pull/997

### 🐛 Bug Fixes

* Fix DeprecatedAction by @tsalo in https://github.com/PennLINC/qsiprep/pull/999
* Fix bug in b0 harmonization when there is only one b0 volume in a file by @tsalo in https://github.com/PennLINC/qsiprep/pull/1002

### Other Changes

* Correctly cite SynthSeg in boilerplate by @tsalo in https://github.com/PennLINC/qsiprep/pull/998
* Update bibtex file by @araikes in https://github.com/PennLINC/qsiprep/pull/1009
* ENH: Add recommended DatasetType field in dataset_description by @psadil in https://github.com/PennLINC/qsiprep/pull/1014
* Add information on BIDS curation to Usage page by @tsalo in https://github.com/PennLINC/qsiprep/pull/1001
* Add first-alphabetically anatomical reference and deprecate first-lex by @tsalo in https://github.com/PennLINC/qsiprep/pull/1013


## 1.0.2 (November 11, 2025)

This is a patch release to fix a few bugs.
The most important bug is in how the extent window was being calculated for the dwidenoise denoising method.
Before this release, the window size was being calculated incorrectly,
which resulted in the denoising window being too small.
The main effect of this was that, for short runs (<25 volumes), the extent window was being set to 1,
which resulted in a later crash in the merge_dwis step.

### 🐛 Bug Fixes

* Fix handling of `--ignore` parameter by @tsalo in https://github.com/PennLINC/qsiprep/pull/953
* Work around NaNs in merge_dwis by @tsalo in https://github.com/PennLINC/qsiprep/pull/968
* Correct calculation of dwi_denoise_window by @MegaByte in https://github.com/PennLINC/qsiprep/pull/984
* Raise warning if DWI files should be organized as field maps by @tsalo in https://github.com/PennLINC/qsiprep/pull/995

### Other Changes

* Add tips on B1 bias correction on normed data by @tsalo in https://github.com/PennLINC/qsiprep/pull/934
* Bump dipy version by @tsalo in https://github.com/PennLINC/qsiprep/pull/936
* Remove unused source_file parameter from CombineMotions by @tsalo in https://github.com/PennLINC/qsiprep/pull/943
* Test dMRI and field map file grouping by @tsalo in https://github.com/PennLINC/qsiprep/pull/927
* Remove unused parameters from `group_dwi_scans` by @tsalo in https://github.com/PennLINC/qsiprep/pull/966
* Add tabular summary stats of fieldmap in hz by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/961
* Replace numpy.complex with complex by @tsalo in https://github.com/PennLINC/qsiprep/pull/992
* Swap zenodo.json with CITATION.cff in welcomebot by @tsalo in https://github.com/PennLINC/qsiprep/pull/993

### New Contributors

* @MegaByte made their first contribution in https://github.com/PennLINC/qsiprep/pull/984

**Full Changelog**: https://github.com/PennLINC/qsiprep/compare/1.0.1...1.0.2


## 1.0.1 (April 5, 2025)

### 🛠 Breaking Changes

* Group DWI scans by MultipartID when available by @tsalo in https://github.com/PennLINC/qsiprep/pull/918

### 🐛 Bug Fixes

* Fix DWI entities (including supporting run entity) by @tsalo in https://github.com/PennLINC/qsiprep/pull/925

### Other Changes

* Improve documentation for running QSIPrep with TemplateFlow on non-internet nodes by @pierre-nedelec in https://github.com/PennLINC/qsiprep/pull/907
* Log steps of concatenation grouping by @tsalo in https://github.com/PennLINC/qsiprep/pull/922

**Full Changelog**: https://github.com/PennLINC/qsiprep/compare/1.0.0...1.0.1


## 1.0.0 (April 5, 2025)

### 🛠 Breaking Changes

* Replace pennbbl with pennlinc in package by @tsalo in https://github.com/PennLINC/qsiprep/pull/869
* Move common metadata to top of JSON by @tsalo in https://github.com/PennLINC/qsiprep/pull/875
* Calculate patch radius from number of volumes in DWI run by @tsalo in https://github.com/PennLINC/qsiprep/pull/892
* Set output directory for derivative datasinks by @tsalo in https://github.com/PennLINC/qsiprep/pull/914

### 🐛 Bug Fixes

* [FIX] synthstrip extra arg by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/881
* Pin nireports version and allow GIFs by @tsalo in https://github.com/PennLINC/qsiprep/pull/883
* Fix session processing for datasets with mixed modalities by @tsalo in https://github.com/PennLINC/qsiprep/pull/901
* Use DIPY version of patch2self by @tsalo in https://github.com/PennLINC/qsiprep/pull/902
* Fix epi bval loading. by @smeisler in https://github.com/PennLINC/qsiprep/pull/913
* Fix use of `session_id` in `collect_data` by @tsalo in https://github.com/PennLINC/qsiprep/pull/909

### Other Changes

* Restructure documentation and document how to run tests locally by @tsalo in https://github.com/PennLINC/qsiprep/pull/879
* Prepare for 1.0.0rc1 release by @tsalo in https://github.com/PennLINC/qsiprep/pull/878
* Add instructions for installing with pip by @tsalo in https://github.com/PennLINC/qsiprep/pull/885
* Switch to ruff by @tsalo in https://github.com/PennLINC/qsiprep/pull/877
* Change CI pytests to be more accurate by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/887
* Remove surface functions and interfaces by @tsalo in https://github.com/PennLINC/qsiprep/pull/890
* Link to NiPreps contributing guidelines by @LuciMoore in https://github.com/PennLINC/qsiprep/pull/896
* Update CITATION.cff by @LuciMoore in https://github.com/PennLINC/qsiprep/pull/900
* ENH: Update eddy_params.json by @cookpa in https://github.com/PennLINC/qsiprep/pull/903
* Fix style issues by @tsalo in https://github.com/PennLINC/qsiprep/pull/910

### New Contributors

* @LuciMoore made their first contribution in https://github.com/PennLINC/qsiprep/pull/896

**Full Changelog**: https://github.com/PennLINC/qsiprep/compare/0.24.0...1.0.0


## 1.0.0rc1 (November 19, 2024)

This is a prerelease for the version that will be used by the HBCD project for their first data release.
Starting with this release, QSIPrep is now being deployed to `pennlinc/qsiprep`
on DockerHub instead of `pennbbl/qsiprep`.

We plan to not introduce any backwards-incompatible changes for a while.

### 🛠 Breaking Changes

* Replace pennbbl with pennlinc in package by @tsalo in https://github.com/PennLINC/qsiprep/pull/869
* Move common metadata to top of JSON by @tsalo in https://github.com/PennLINC/qsiprep/pull/875

### 🐛 Bug Fixes

* [FIX] synthstrip extra arg by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/881
* Pin nireports version and allow GIFs by @tsalo in https://github.com/PennLINC/qsiprep/pull/883

### Other Changes

* Restructure documentation and document how to run tests locally by @tsalo in https://github.com/PennLINC/qsiprep/pull/879

**Full Changelog**: https://github.com/PennLINC/qsiprep/compare/0.24.0...1.0.0rc1


## 0.24.0 (November 14, 2024)

This is a major, backwards-incompatible release.
It is also the last release using the `pennbbl` organization on DockerHub.

We recommend that users jump straight to 1.0.0rc1 rather than using 0.24.0.

### 🛠 Breaking Changes

* Rename `--anat-space-definition` to `--subject-anatomical-reference` by @tsalo in https://github.com/PennLINC/qsiprep/pull/855
* Remove underscore versions of all parameters by @tsalo in https://github.com/PennLINC/qsiprep/pull/861
* Change T1wACPC to ACPC and T1wNative to anat by @tsalo in https://github.com/PennLINC/qsiprep/pull/859
* Change _cnr to stat-cnr_dwimap by @tsalo in https://github.com/PennLINC/qsiprep/pull/867
* Rename confounds file to `desc-confounds_timeseries` by @tsalo in https://github.com/PennLINC/qsiprep/pull/874

### 🎉 Exciting New Features

* Infer the appropriate MNIInfant cohort based on the participant's age by @tsalo in https://github.com/PennLINC/qsiprep/pull/856
* Make grouping account for acquisition entity by @tsalo in https://github.com/PennLINC/qsiprep/pull/862

### 🐛 Bug Fixes

* [FIX] Change to Linear for upsampling by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/820
* Add MNIInfant to template enum by @tsalo in https://github.com/PennLINC/qsiprep/pull/824
* Add ability to ignore phase data by @tsalo in https://github.com/PennLINC/qsiprep/pull/849
* Use correct base name with `--distortion-group-merge average` by @tsalo in https://github.com/PennLINC/qsiprep/pull/863

### Other Changes

* [CI] Swap synthstrip for bet when sloppy mode is chosen by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/817
* [FIX] Constrain threading for intramodal template by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/825
* [FIX] use correct arguments for merging distortion groups by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/831
* rf(py314): Replace deprecated pkgutil.find_loader by @effigies in https://github.com/PennLINC/qsiprep/pull/828
* [ENH] Enable session selection by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/832
* [FIX] Add denoising reportlets back to html by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/841
* [ENH] Add derivatives metadata by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/844
* Use "Apptainer" instead of "Singularity" by @arokem in https://github.com/PennLINC/qsiprep/pull/846
* Document the transforms produced by QSIPrep by @tsalo in https://github.com/PennLINC/qsiprep/pull/866
* Add warning for pennbbl Docker image by @tsalo in https://github.com/PennLINC/qsiprep/pull/870
* Add QSIPrep paper to boilerplate by @tsalo in https://github.com/PennLINC/qsiprep/pull/873
* Remove `aggr_ses_reports` field by @tsalo in https://github.com/PennLINC/qsiprep/pull/872

### New Contributors

* @effigies made their first contribution in https://github.com/PennLINC/qsiprep/pull/828

**Full Changelog**: https://github.com/PennLINC/qsiprep/compare/0.23.0...0.24.0


## 0.23.0 (August 29, 2024)

* [FIX] CUDA threads for Eddy (#788) by @araikes
* [FIX] Update bundle list for hbcd_scalar_maps (#795) by @mattcieslak
* [ENH] Update DSI Studio to Hao (#782) by @mattcieslak
* Fix bad phase connection when using --denoise-after-combining (#781) by @tsalo
* [RF] Remove the recon workflows from QSIPrep (#802) by @mattcieslak
* Drop mentions of the qsiprep-docker wrapper (#807) by @tsalo
* Collect templates from TemplateFlow instead of package data (#809) by @tsalo
* Use nireports for HTML reports (#808) by @tsalo
* [CI] Update CI to be more efficient (#814) by @mattcieslak
* [CI] add back pypi (#816) by @mattcieslak

**Full Changelog**: https://github.com/PennLINC/qsiprep/compare/0.22.0...0.23.0


## 0.22.0 (July 19, 2024)

Continuing the update to current NiPreps best practices, an update to PyAFQ and a few bugfixes.

* [ENH] Compress recon derivatives (#787)
* [FIX] Make hsvs workflow work (#784)
* [FIX] Use new bundle names (#783)
* [RF] Drop functions to read sidecar JSONs (#760)
* [FIX] FUGUE bug (#769)
* [ENH] Save SIFT2 mu parameter (#774)
* [FIX] Fix the mif2fib workflow (#778)
* [FIX] CI test file checking
* [CI] Update expected AFQ outputs again
* [CI] add optional bundles (#771)
* [ENH] Update dependencies in docker image (#768)
* [ENH] Upgrade pyAFQ to 1.3.2 (#764)
* [RF] Run integration tests with pytest (#763)
* [FIX] API documentation (#748)
* [ENH] Update to NiPreps-style config file (#745)


## 0.21.4 (May 4, 2024)

The effort to update to current NiPreps standards has begun, plus another bugfix in the TOPUP workflow.

### Other Changes
* Remove copy of Niworkflows in favor of dependency by @tsalo in https://github.com/PennLINC/qsiprep/pull/709
* [FIX] stop bizarre argsort behavior in best b=0 by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/744


## 0.21.3 (May 2, 2024)

This update addresses an important coregistration bug (#740), makes CPU Eddy much more usable and fixes a bug in the PyAFQ workflow.

### Other Changes

* [FIX] PyAFQ was not being written to derivatives by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/738
* [FIX] use b0 ref from eddy-processed data by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/739
* [MAINT] remove pypi by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/742
* [ENH] add parallel argument for topup by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/741
* [ENH] Allow multithreading in eddy by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/743


## 0.21.1 (Apr 25, 2024)

There are important software updates in this release, along with a lot of infrastructure improvements.

### Important Changes

* FSL version 6.0.7.8 is now in qsiprep. This contains 2 [serious bugfixes](https://fsl.fmrib.ox.ac.uk/fsl/docs/#/development/history/changelog-6.0.7.8.md). One has to do with susceptibility-by-volume correction and the other resulted in incorrect CNR values being calculated.
* DSI Studio has been updated to fix a bug in [Neighboring DWI Correlation](https://github.com/frankyeh/DSI-Studio/issues/84).
* You can use `"mporder"` in your eddy config json file and the slice timings will automatically be created and passed to eddy (even if you're concatenating runs)
* Recon workflows can now include a "bundle mapping" and "scalar mapping", where scalars created in individual workflows can be mapped to a template or summarized inside autotrack bundles. This does not do tract profiles or surface mapping - yet. See `qsiprep/data/pipelines/hbcd_scalar_maps.json` for an example.
* The recon derivatives are written approximately according to BEP-016

### New Features

* [ENH] Add workflow to resample recon scalars to template space by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/688
* Support complex-valued dwidenoising by @tsalo in https://github.com/PennLINC/qsiprep/pull/679
* [ENH] Add ReconScalars node to recon workflows by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/683
* Pin current version of pyAFQ (1.3.1) by @arokem in https://github.com/PennLINC/qsiprep/pull/729
* [ENH] Add TORTOISE Estimator recon workflows by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/674
* [ENH] Make Eddy's slice2vol much easier to use by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/710

### Other Changes

* Apply stylistic changes to `workflows/base.py` by @tsalo in https://github.com/PennLINC/qsiprep/pull/678
* Pin Nilearn version by @tsalo in https://github.com/PennLINC/qsiprep/pull/687
* Add a series of infrastructure files from ASLPrep/XCP-D by @tsalo in https://github.com/PennLINC/qsiprep/pull/684
* Run isort and remove unused imports by @tsalo in https://github.com/PennLINC/qsiprep/pull/690
* Apply stylistic changes to `workflows/utils.py` by @tsalo in https://github.com/PennLINC/qsiprep/pull/680
* Remove unused classes flagged by vulture by @tsalo in https://github.com/PennLINC/qsiprep/pull/693
* [RF] Use Black to reformat package by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/701

### Bugfixes

* [FIX] Prevent undecodable terminal output in calc_connectivity by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/711
* [FIX] save recon anat files by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/702
* [FIX] revert citeproc for old pandoc by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/736
* [FIX] recon workflows when --anat-modality T2w was used  by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/734
* [FIX] remove old nodes from csdsi_3dshore.json by @kjamison in https://github.com/PennLINC/qsiprep/pull/733
* [ENH] Update TORTOISE for lower cuda memory use by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/730


## 0.20.0 (Jan 12, 2024)

Please note there is no corresponding release on PyPI for this version

### New features

* [ENH] allow topup+drbuddi for hbcd by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/667
* Adds a 2-stage distortion correction option `--pepolar-method TOPUP+DRBUDDI`, which will run TOPUP -> Eddy -> DRBUDDI
* [ENH] Use UKB processed data as input for recon workflows by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/651
* This adds the --recon-input-pipeline, which lets you run recon workflows on UKB data
* [ENH] Update to python 3.10 by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/670
* Hopefully this will address the hang-after-crashing problem in the recent releases

### Bugfixes/Docs

* DOC: Add SMeisler and JHLegarreta to contributors list by @jhlegarreta in https://github.com/PennLINC/qsiprep/pull/642
* Fixes typos on FreeSurfer requirements for ss3t hsvs recon by @pcamach2 in https://github.com/PennLINC/qsiprep/pull/414
* Fix RTD build by @tsalo in https://github.com/PennLINC/qsiprep/pull/652
* ENH: conform bvals to shells separated by b0_threshold by @cookpa in https://github.com/PennLINC/qsiprep/pull/660
* [FIX] remove unneeded "method" from tracking by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/641
* FIX: allow finding of lesion rois by @psadil in https://github.com/PennLINC/qsiprep/pull/659
* MISC: Remove outdated dsi_studio tracking parameters by @cookpa in https://github.com/PennLINC/qsiprep/pull/668
* [DOC] Add documentation for dsi_studio_autotrack reconstruction workflow by @valeriejill in https://github.com/PennLINC/qsiprep/pull/669
* [ENH] Update BIDS validator to 1.8.4 by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/671


## 0.19.0 (August 10, 2023)

Addresses stability issues in the 0.18 releases. Huge improvements to AutoTrack recon workflow
CPU use and improvements in memory use for synthseg and synthstrip

* [ENH] limit the synths to 1 thread (#608)
* [DOC] fix typo in docs (#606)
* [ENH] Stabilize autotrack performance (#604)
* [CI] Add test for tensor-based head motion correction (#605)
* [FIX] fixes steinhardt computation (#603)


## 0.18.1 (June 26, 2023)

Bugfixes since 0.18.0

Bugfix:
* [FIX] add btable to merge when averaging outputs (#594)


## 0.18.0 (June 9, 2023)

No technical changes to the pipeline here, but citations and methods boilerplate have been updated to
reflect the changes in 0.18.0alpha0.


## 0.18.0alpha0 (May 26, 2023)

First release moving towards 1.0! Please open bug reports if anything suspicious comes up. This release
changes the anatomical workflow significantly, synthstrip and synthseg are used. The recon workflow
"dsi_studio_autotrack" has also been added.

### What's Changed

* Bump sentry-sdk from 0.13.1 to 1.14.0 by @dependabot in https://github.com/PennLINC/qsiprep/pull/539
* [ENH] Update FreeSurfer to 7.3.1, dmri-amico to 1.5.4 by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/537
* WIP: ENH: Make pyAFQ tests faster, add export all by @36000 in https://github.com/PennLINC/qsiprep/pull/534
* [ENH] move biascorrect so it runs on resampled data by default by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/527
* [Fix] Fix threading on DRBUDDI interface by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/540
* [ENH] add CNR to the imageqc.csv by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/541
* [FIX] pin pandas version to < 2.0.0 by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/543
* ENH: Replace avscale with non-fsl tools by @jbh1091 in https://github.com/PennLINC/qsiprep/pull/542
* ENH: Replace fsl applymask by @jbh1091 in https://github.com/PennLINC/qsiprep/pull/544
* Replace fsl split by @jbh1091 in https://github.com/PennLINC/qsiprep/pull/548
* [FIX] Update distortion_group_merge.py by @smeisler in https://github.com/PennLINC/qsiprep/pull/555
* [ENH] Redo anatomical workflow by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/553
* [FIX] remove pre bids-filter acq type argument by @octomike in https://github.com/PennLINC/qsiprep/pull/557
* FIX: Replace deprecated `np.int` instances by @smeisler in https://github.com/PennLINC/qsiprep/pull/558
* [WIP] ENH: 482 remove fsl dependency by @jbh1091 in https://github.com/PennLINC/qsiprep/pull/498
* [ENH] Update TORTOISE for improved T2w registration by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/564
* [FIX] T2w anat-modality issues by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/565
* [FIX] update boost in tortoise by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/569
* [FIX] connections on multi-anat workflow by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/572
* [ENH] Update DSI Studio to the latest commit by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/573
* [ENH] Add DSI Studio AutoTrack recon workflow by @mattcieslak in https://github.com/PennLINC/qsiprep/pull/576

### New Contributors
* @dependabot made their first contribution in https://github.com/PennLINC/qsiprep/pull/539
* @jbh1091 made their first contribution in https://github.com/PennLINC/qsiprep/pull/542
* @smeisler made their first contribution in https://github.com/PennLINC/qsiprep/pull/555

**Full Changelog**: https://github.com/PennLINC/qsiprep/compare/0.17.0...0.18.0alpha0


## 0.16.1 (October 10, 2022)

Adds a critical fix for ABCD-style acquisitions (described in #449). This change forces
TOPUP to use the raw, unprocessed b=0 images from the DWI series and the epi fieldmaps to
estimate distortion. Previously, the most-denoised version of each image was used in
TOPUP. To disable this change and return to the previous behavior, use the
`--denoised-image-sdc` flag.

Note, **this is a change in the default behavior of QSIPrep!!**

### Upgrades

* Update ITK to 5.3, update ANTs #449
* Add `--denoised-image-sdc` #465

### Bug fixes

* Use safe_load instead of load for yaml #443
* Add fugue and prelude back to the qsiprep image #463


## 0.16.0RC2 (June 1, 2022)

* Adds multithreading to connectome2tck #429


## 0.16.0RC2 (June 1, 2022)

Fixes a naming error in the schaefer 400 atlas #428


## 0.16.0RC1 (May 30, 2022)

Major additions to the reconstruction workflows! Most notably PyAFQ is available
as a reconstruction workflow. The default atlases included in QSIPrep have been
updated to include subcortical regions if they weren't already present in the
original atlas.

* Add PyAFQ reconstruction workflows #398 Credit: @36000
* Make sure all recon workflows respect omp_nthreads #368
* Add DKI derivatives #371
* Properly transform 4D CNR images from Eddy #393
* Update amico to version 22.4.1 #394
* Fix concatenation bug #403 credit: @cookpa
* Prevent divide by zero error #405 credit: @cookpa
* Critical Fix, use correct transform to get atlases into T1w space #417
* Add resampled atlases back into derivatives #418
* Add connectome2tck exemplar streamlines for mrtrix connectivity workflows #420
* Update the atlases to include subcortical regions #426 [details here](https://github.com/PennLINC/qsiprep-atlas/blob/main/QSIRecon%20atlases.ipynb)


## 0.15.2 (March 3, 2022) DEPRECATED

**WARNING** There is an bug in the connectome pipelines that makes the connectivity
matrices unreliable. Do not use this version for connectome estimation.

Due to persistent difficulties with crashing ODF plots in the reconstruction workflows,
there is now a `--skip-odf-reports` option that will disable the ODF and peak plots
in the html reports. This should only be used once you've run some test workflows
with the reports still enabled, so you know that your ODFs are correctly oriented.

* Make ODF Plots optional (#364)
* Bugfix: ABCD gradient data for extrapolation (#363)
* Adds `dipy_dki` reconstruction workflow (#366)


## 0.15.1 (February 28, 2022) DEPRECATED

**WARNING** There is an bug in the connectome pipelines that makes the connectivity
matrices unreliable. Do not use this version for connectome estimation.

A lot of changes in QSIPrep. The big-picture changes are

 1. The build system was redone so a multistage build is used in a
    different repository (https://github.com/PennLINC/qsiprep_build).
    The container should be about half as big as the last release.
 2. The way anatomical masks are handled in reconstruction workflows
    has been changed so that FreeSurfer data can be incorporated.
 3. FAST-based anatomically-constrained tractography is now deprecated in
    QSIPrep. If you're going to use anatomical constraints, they should be
    very accurate. The hybrid surface-volume segmentation (HSVS) is
    *amazing* and should be considered the default way to use the
    MRtrix3/3Tissue workflows. The
    [documentation](https://qsiprep.readthedocs.io/en/latest/reconstruction.html)
    describes the new built-in workflow names.
 4. The reconstruction workflows have been totally refactored. This won't
    affect the outputs of the reconstruction workflows, but will affect
    anyone who is using intermediate files from the working directory.
    The working directories no longer have those unfortunate `..`'s in
    their names.
 5. FSL is updated to 6.0.5.1!

Since these are a lot of changes, please be vigilant and check your results!
The QSIPrep preprocessing workflows have not changed with this release, but
the dependencies have been upgraded for almost everything.

* Update FSL to 6.0.5.1 (#334)
* Move ODF plotting to a cli tool so xvfb is handled more robustly (#357)
* Better FreeSurfer license documentation (#355)
* Edited libQt5Core.so.5 so it's loadable in singularity on CentOS (#336)
* Fixed typo in patch2self (#338)
* Inaccurate bids-validator errors were removed (#340)
* Bug in `--recon-input` fixed #286
* Correct streamline count is reported in the mrtrix connectivity matrices (#330)
* Add option to ingress freesurfer data (#287)
* Add Nature Methods citation to dataset_description.json
* Refactor build system (#341)
* SHORELine bugfixes (#301)
* Bugfix: handle cases where there is only one b=0 (#279)


## 0.14.3 (September 16, 2021)

Change in behavior in Patch2Self:

* Updates Patch2Self with optimal parameters (use OLS instead of ridge)


## 0.14.2 (July 11, 2021)

Bugfixes and documentation

* Updates documentation for containers (#270)
* Fixes a bug when reading fieldmap metadata from datalad inputs (#271)
* Change incorrect option in the documentation (#272)


## 0.14.0 (July 2, 2021)

Adds a new reconstruction workflow for the NODDI model.

* Adds NODDI reconstruction workflow (#257). Thanks @cookpa!
* Fixes issue with unequal aspect ratios in q-space plots (#266)


## 0.13.1 (June 14, 2021)

* Adds a flag for a BIDS filter file #256
* Fixes a bug where --dwi-only is selected along with --intramodal-template


## 0.13.0 (May 5, 2021)

Many bugfixes

* Fix bug that produced flipped scalar images (#251)
* Added a default working directory to prevent uninterpretable error message (#250)
* Fix a bug in the `dipy_3dshore` reconstruction workflow (#249)
* Remove hardlinking from DSI Studio interfaces (#214)
* Add an option to use a BIDS database directory (#247)
* Fix bug in interactive reports for HCP-style acquisitions (#238)
* Update defaults for `Patch2Self` (#230, #239)
* Remove cmake installer from docker image after compiling ANTS (#229)


## 0.13.0RC1 (January 19, 2021)

This version introduces major changes to the TOPUP/eddy workflow. Feedback would be greatly
appreciated!

* Added new algorithm for selecting b=0 images for distortion correction (#202)
* Added the Patch2Self denoising method (#203, credit to @ShreyasFadnavis)
* Documentation has been expanded significantly (#212)
* Boilerplate for DWI preprocessing is greatly expanded (#200)


## 0.12.2 (November 7, 2020)

Adds options for processing infant dMRI data. Also enables running without a T1w
image.

* Adds ``--dwi-only`` and ``--infant`` options to QSIPrep. (#177)


## 0.11.0 (August 12, 2020)

NEW: Workflow defaults have changed. T1w-based spatial normalization is done by
default (disabled by ``--skip-t1-based-spatial-normalization``) and dwi scans
are merged before motion correction by default (disabled by ``--separate-all-dwis``).

* Deprecate some commandline arguments, change defaults (#168)
* Fix typo in workflow names (#162)
* Fix bug from 0.10.0 where ODFs were not appearing in plots (#160)


## 0.10.0 (August 4, 2020)

* Adds support for oblique acquisitions (#156)


## 0.9.0beta1 (June 17, 2020)

* Adds support for HCP lifespan sequences
* Introduces --distortion-group-merge option for combining paired scans


## 0.8.0 (February 12, 2020)

* Removes oblique angles from T1w headers to fix N4 bug (#103)


## 0.7.2 (February 4, 2020)

* Fixed a bug in b=0 masking when images have high signal intensity in ventricles (#99)


## 0.7.1 (January 29, 2020)

* Image QC summary data is produced for each output (#95)
* Update DSI Studio (#88)
* Update ANTs (#80)
* Include workflows for ss3t (#82)
* Add some boilerplate to the FSL workflow (#38)
* Reduce the number of calls to N4 (#74, #89)
* Add CUDA capability in the containers (#75)
* Add mrdegibbs and accompanying reports (#58)
* Fix reports graphics (#64)
* Rework the DWI grouping algorithm (#92)


## 0.6.7 (January 9 2020)

This release adds some rather big updates to QSIPrep.
* FSL is updated to version 6.0.3
* CUDA v9.1 support is added to the image (works with GPUS in Docker and Singularity)
* A new robust b=0 masking algorithm is introduced.


## 0.6.5 (Nov 21, 2019)

* Improved handling of Freesurfer path (#50)
* Better logic in commandline argument checking (#50, #62)
* More robust brain masking for b=0 reference images (#73)
* Bugfix for reverse phase encoding direction dwi series (#68)
* Bugfix for warping eddy's CNR output (#72)


## 0.6.4, 0.6.4-1 (Nov 11, 2019)

* IMPORTANT: commandline call changed to use official BIDS App
* eddy will use multiple cores if available
* Fixed bug in sentry interaction


## 0.6.2, 0.6.3RC1, 0.6.3RC2 (October 27, 2019)

* Bugfix: masking was not working on eddy.
* Bugfix: static versioning was not working in the container.
* New graphics in the documentation.
* Use BSpline Interpolation if --output-resolution is higher than the input resolution.


## 0.6.0RC1, 0.6.2 (October 13, 2019)

An issue was discovered in how voxel orientation interacts with TOPUP/eddy and outside
fieldmaps. Unless everything is in LAS+ prior to going into TOPUP/eddy, the warps are
incorrectly applied at the end of eddy. This resulted in fieldmap unwarping reports that
looked good but a final output that is bizarrely warped. Additionally, GRE fieldmaps would
result in outputs being under-unwarped. To fix all of these, TOPUP (if PEPOLAR fieldmaps are
being used) and eddy occur in LAS+, then their outputs are converted to LPS+ for GRE fieldmaps,
SyN. The rest of the pipeline happens in LPS+, like the SHORELine version.

* Update installation method to match fMRIPrep
* Add CI tests for reconstruction workflows
* Make the ``--sloppy`` option affect the reconstruction workflows
* Fixes bug in 3dSHORE reconstruction (incorrect scaling)
* CRITICAL bug fix: convert everything to LAS+ if eddy is going to be used
* Added built-in reconstruction workflows
* Added Brainnetome, AICHA and the remaining Schaefer atlases


## 0.5.1, 0.5.1a, 0.5.2 (September 10, 2019)

* Address issues in Nipype causing random crashes


## 0.5.0 (August 11, 2019)

* Use antsMultiVariateTemplateConstruction2.sh to make a b=0 template across scan groups
* Control the number of template iterations and deformation model with
``--intramodal_template_iters`` and ``--intramodal_template_transform``.


## 0.4.6 (July 23, 2019)

* More documentation updates
* MSD calculated for MAPMRI


## 0.4.5 (July 22, 2019)

* Scalar outputs from MAPMRI


## 0.4.4 (July 19, 2019)

* Default eddy configuration changed to not use CUDA by default.
* Valerie added content to documentation


## 0.4.3 (July 18, 2019)

FSL tools are used to match SHORELine motion parameters to those from eddy.

* Fieldcoefs are calculated from PEPOLAR and GRE fieldmaps and sent to TOPUP
* Motion estimates from SHORELine match eddy


## 0.4.0 (June 7, 2019)

Add workflows for eddy and TOPUP.

* Adds eddy tests on CircleCI.
