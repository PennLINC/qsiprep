.. include:: links.rst

.. _outputs:

#######
Outputs
#######

*QSIPrep* writes four kinds of output to ``<output_dir>``:

1. **Visual reports**, one HTML file per subject (or per session), with a
   figure for each step of the pipeline.
2. **Preprocessed data**: the corrected, resampled DWI series with their
   gradient tables, brain masks, and the anatomical derivatives.
3. **Data for later steps**: the transforms between spaces, confounds, and
   the fieldmap and modulation maps that were applied.
4. **Quality control tables**: one row per output image summarizing head
   motion and image quality.

Files follow the `BIDS Derivatives`_ naming rules. Volumetric outputs are in
``ACPC`` space by default (see :ref:`output_spaces_ref`) and carry
``space-ACPC`` in their names. Outputs on a DWI grid also carry the
``res-<label>`` of the resolution they were resampled to (for example
``res-2mm`` or ``res-nativemin``), even when only one was requested, so each
resolution has its own files; only ``res-native`` outputs go without it.
Anatomical derivatives carry no ``res-`` unless a TemplateFlow resolution was
requested: they are at the anatomical's own voxel size. Below, ``<res>`` stands
for that ``res-<label>`` entity.


*****************
Layout and naming
*****************

::

  <output_dir>/
    dataset_description.json
    sub-<label>.html                      # or sub-<label>_ses-<label>.html
    sub-<label>/
      [ses-<label>/]
        anat/
        dwi/
        figures/                          # the report's figures
        log/<run uuid>/                   # qsiprep.toml, CITATION.md, ...

The DWI output basename comes from the grouping (see :ref:`grouping`). By
default the series of a session form one output, whose name keeps the
entities the series share and drops the ones that differ; ``run-01`` and
``run-02`` of ``acq-multishell`` become ``sub-1_ses-1_acq-multishell``. With
``--separate-all-dwis`` each output keeps its input's name. The ``desc``
entity in a source name is not carried over.


.. _visual_reports:

**************
Visual reports
**************

One report is written per subject, or per session with
``--subject-anatomical-reference sessionwise``. ``--report-output-level``
moves them into the subject or session directories.

The report opens with how *QSIPrep* grouped the subject's scans: which
scans estimate each fieldmap, which fieldmap corrects which scan, and what
ends up in each output, with every inferred decision marked as inferred. This
is the same view `qsiplan`_ prints before a run. The anatomical section shows
the conformed input, brain extraction, segmentation and template
normalization. Each DWI output then has a section with the denoising and
unringing residuals, the distortion correction before and after and the
field that was applied, the b=0 reference and its AC-PC reorientation, the
coregistration to the anatomical, the bias field correction, the q-space
sampling scheme before and after correction, and the carpet plot described
below. A
methods section at the end contains the boilerplate text for the run.

Check the sampling scheme viewer in particular. It shows the q-space
samples as acquired and after preprocessing, with the b-vectors rotated by
the head motion correction, and confirms that the rotation did not disrupt
the scheme. The one below is from a multi-shell acquisition; drag to rotate
it and scroll to zoom.

.. raw:: html
    :file: _static/sampling_scheme.html

Carpet plots
============

The fMRI carpet plot of the time series does not make sense for DWI data.
Instead the report plots, for each raw slice, how well the head motion
model's prediction agrees with that slice.

.. figure:: _static/carpetplot_diffprep.svg

    For DIFFPREP and SHORELine, the cross-correlation between each slice and
    the model-predicted signal: higher scores are yellow, lower scores blue.
    The bar on the left shows how many brain voxels each slice contains, and
    the traces above give the whole-brain fit and framewise displacement per
    volume.

.. figure:: _static/carpetplot_eddy.svg

    For ``eddy``, the number of outlier slices: more outliers are yellow,
    fewer are blue. The traces above give the b-value and framewise
    displacement of each volume.


****************
Preprocessed DWI
****************

Per output and DWI space, in ``dwi/``. The files are listed for ``acpc``; an
``anat`` output writes the same files with ``space-anat``, and a ``dwiref``
output with ``space-distortiongroup``, ``space-session`` or ``space-subject``,
the level ``--dwiref-definition`` resolved to, beside that level's
``space-<level>_dwiref`` reference image::

  # The preprocessed DWI series, its gradient tables, and its brain mask
  <source_entities>_space-ACPC_<res>_desc-preproc_dwi.nii.gz
  <source_entities>_space-ACPC_<res>_desc-preproc_dwi.json
  <source_entities>_space-ACPC_<res>_desc-preproc_dwi.bval       # FSL format
  <source_entities>_space-ACPC_<res>_desc-preproc_dwi.bvec
  <source_entities>_space-ACPC_<res>_desc-preproc_dwi.b          # MRtrix3 format
  <source_entities>_space-ACPC_<res>_desc-preproc_dwi.b_table.txt  # DSI Studio format
  <source_entities>_space-ACPC_<res>_desc-brain_mask.nii.gz

  # The b=0 reference of the preprocessed series
  <source_entities>_space-ACPC_<res>_desc-preproc_dwiref.nii.gz

  # Per-volume confounds and QC (below)
  <source_entities>_desc-confounds_timeseries.tsv
  <source_entities>_space-ACPC_<res>_desc-image_qc.tsv
  <source_entities>_space-ACPC_<res>_desc-slice_qc.json

  # Contrast-to-noise ratio of the head motion model, per shell
  <source_entities>_space-ACPC_<res>_model-<label>_stat-cnr_dwimap.nii.gz

  # Temporal SNR across the b=0 volumes of the preprocessed series
  <source_entities>_space-ACPC_<res>_stat-tsnr_dwimap.nii.gz

The ``.bval``/``.bvec`` pair is read correctly by FSL, DSI Studio and DIPY
but not by MRtrix3, which mis-reads FSL-style vectors; use the ``.b`` file
there (``mrconvert -grad *_dwi.b``). The brain mask is generous on purpose,
but it never extends past the acquired field of view: voxels where the mean
b=0 image has no signal are removed from it.

The sidecar ``desc-preproc_dwi.json`` records how the output was made: the
source series and their grouping, the fieldmap and method that corrected
each, the head motion method, and the keys described in the sections below.

Fieldmap and modulation maps
============================

Present when the corresponding correction ran::

  # The susceptibility distortion correction, as a displacement map
  <source_entities>_space-ACPC_<res>_desc-sdc_displacement.nii.gz
  <source_entities>_space-ACPC_<res>_desc-sdc_displacement.json
  # TOPUP followed by DRBUDDI only: DRBUDDI's refinement of the TOPUP field
  <source_entities>_space-ACPC_<res>_desc-sdcrefinement_displacement.nii.gz

  # The Jacobian weights QSIPrep applied (see below)
  <source_entities>_space-ACPC_<res>_desc-jacobian_dwimap.nii.gz
  <source_entities>_space-ACPC_<res>_desc-jacobian_dwimap.json

  # The voxelwise gradient deviation, with --gradient-file
  <source_entities>_space-ACPC_<res>_graddev.nii.gz
  <source_entities>_space-ACPC_<res>_graddev.json

The displacement map shows the susceptibility correction on the output grid
so it can be inspected and compared across methods and runs. At each voxel
of the corrected image the vector points to where that tissue was in the
distorted data, in ITK (LPS+) mm coordinates, in the layout 3D Slicer and
ITK-SNAP display. It describes the first DWI series of the output; a reverse
phase-encoded partner is distorted the other way. The sidecar's
``EstimationMethod`` names the tool and ``TransformFile`` the transforms that
carried the correction into ``ACPC`` space. It is written only when
distortion correction ran and the output was not assembled by
``--distortion-group-merge``.

.. warning::
    The displacement maps are for inspection only. They are not valid
    transforms and must not be used for resampling.

.. figure:: _static/sdc_displacement.svg

    The report plots the displacement map as arrows over the corrected b=0,
    colored by displacement in mm. Here DRBUDDI moved tissue by up to a
    centimeter near the sinuses and the brain stem, along the
    anterior-posterior phase encoding axis.

The Jacobian map holds the intensity modulation *QSIPrep* itself applied,
which is not all of it: ``eddy`` modulates its own corrections internally
and leaves no map. The sidecar gives ``SignalRedistributionMethod``
(``Jacobian`` or ``LSR``), ``JacobianWeightIndex`` (which volume of the map
applies to each DWI volume), ``AppliedCorrections`` and
``UnmodulatedCorrections``. When the modulation differs between volumes, as
with eddy-current correction, the map is its mean over volumes, a single 3D
image; ``JacobianWeightCombination`` is then ``mean`` and
``JacobianWeightVolumeDeviation`` gives how far each volume's own weight lies
from that mean (as a fraction, 99th percentile over voxels).
``--write-jacobian-4d`` writes one map per volume instead. Dividing the
preprocessed series by the indexed weight reverses the multiplication at the
point where it was applied, not the whole preprocessing, because bias
correction runs after it. See :ref:`jacobian_methods` for which component
modulates what. Its in-brain summary is in ``desc-image_qc.tsv``
(:ref:`qc_data`).

The gradient deviation map holds, as nine volumes in row-major order, the
3x3 matrix ``L`` such that the gradient actually applied at a voxel is
``L @ g`` for the nominal vector ``g``. It changes both direction and
b-value, and downstream tools that accept a gradient deviation file (for
example DSI Studio) can use it directly. It is placed and rotated with the
transforms that resampled the data, so it is in the frame of the rotated
b-vectors; the sidecar's ``GradientDeviationOrientation`` says so. It is not
written for outputs assembled by ``--distortion-group-merge``. Its in-brain
summary is in ``desc-image_qc.tsv`` (:ref:`qc_data`).

.. _denoising_maps:

Denoiser outputs
================

Present unless ``--denoise-method none``, each with a ``.json`` sidecar::

  # The noise level: stat-std, or stat-rms for patch2self
  <source_entities>[_res-<label>]_stat-<statistic>_desc-noise_dwimap.nii.gz

  # The signal rank: dwidenoise2, svht, and dwidenoise with --mrtrix-version dev
  <source_entities>[_res-<label>]_desc-rank_dwimap.nii.gz

  # The signal-rank density: dwidenoise2 with a multi-row schedule
  <source_entities>[_res-<label>]_desc-rankdensity_dwimap.nii.gz

Each map is written twice. The native map, one per input DWI series, is named
after that series and has no ``space-`` or ``res-``: each series is denoised
before the series of an output are concatenated, so a series shared by several
outputs has a single native map. It is a 3D image aligned with the raw series,
reoriented to the output orientation but not corrected for motion or
distortion. The ``space-ACPC`` map, one per output and ``acpc`` resolution, is
named after the output and carries ``space-ACPC`` and ``res-<label>``. It is
3D for an output made of one series and 4D otherwise, with one volume per
member series.

.. list-table:: Which maps each ``--denoise-method`` writes
   :header-rows: 1

   * - Method
     - ``desc-noise``
     - ``desc-rank``
     - ``desc-rankdensity``
   * - ``dwidenoise``
     - ``stat-std``
     - with ``--mrtrix-version dev``
     - no
   * - ``dwidenoise2``
     - ``stat-std``
     - yes
     - with a multi-row schedule
   * - ``svht``
     - ``stat-std``
     - yes
     - no
   * - ``patch2self``
     - ``stat-rms``
     - no
     - no

The noise map holds the noise standard deviation the denoiser estimated, in
the intensity units of the series (``Units`` ``arbitrary``). ``patch2self``
estimates none, so its map is the root mean square over volumes of the
residual it removed, which also contains fit error. On complex data
``dwidenoise`` and ``dwidenoise2`` estimate the total noise of the real and
imaginary channels; the native map keeps it, and the ``space-ACPC`` map is
divided by the square root of 2, so it holds the noise of one channel.

The rank map holds the number of principal components kept as signal at each
voxel (``Units`` ``count``). ``dwidenoise`` and ``svht`` give the rank of the
patch centered on the voxel. ``dwidenoise2`` gives the rank of its output after
combining overlapping patches, a weighted mean that need not be a whole
number.

The rank density map holds the signal rank per mm of kernel radius
(``Units`` ``1/mm``) that ``dwidenoise2`` derived from the penultimate
iteration of its schedule and used to size the kernel of its final pass. A
schedule of one row (``"legacy"``, or one given in ``--denoise-config``), a
``"fixed_rank"`` or ``"vst_method"`` ``"none"`` runs a single pass, which
estimates no density, so no map is written.

``dwidenoise2`` writes its noise and rank density maps on the coarser grid of
its schedule, so they can differ in voxel size from the series. It marks each
patch whose principal component analysis failed with NaN in its noise map,
and the native map keeps these values.

Every sidecar names the denoiser: ``DenoisingMethod``, ``Software`` (its
``Name``, ``Tool`` and ``Version``), ``UsedPhase``, and
``DenoisingParameters``, the parameters *QSIPrep* set (the denoiser's defaults
apply to the rest), along with ``Description`` and ``Units``.

The ``space-ACPC`` maps carry each member series' map onto the output grid of
each ``acpc`` resolution with the transform of that series' first b=0 volume.
Before that, each non-finite voxel of a native map takes the median of its
finite neighbors, which keeps the interpolation from treating it as zero. The
noise map is also scaled as that volume's signal was scaled at that
resolution: by the b=0 harmonization, the Jacobian or LSR weight, and division
by the bias field. Because these factors multiply the signal, a noise standard
deviation takes them unchanged. The rank and rank density maps are not
intensities, so they are only resampled, and linear interpolation makes them
fractional between voxels. The sidecar gives, for each volume of the
preprocessed series, the map volume that describes it (``NoiseMapIndex``,
``RankMapIndex`` or ``RankDensityMapIndex``), and for each member series its
source, reference volume, native map, number of filled native voxels
(``FilledNativeVoxels``), and denoising parameters
(``NoiseMapSeries``, ``RankMapSeries`` or ``RankDensityMapSeries``); the noise
map's entries add the harmonization scale and channel scaling.

The noise map describes the noise of the source data, not exactly that of the
preprocessed series: interpolation lowers the noise of each voxel and
correlates it with its neighbors. Further simplifications are listed in the
sidecar's ``Approximations``. ``eddy`` resamples the data itself and exports
no per-volume transform, and so does DIFFPREP under the ``extra_args`` listed
in :ref:`hmc_tortoise`, so for them the head motion of the reference b=0
volume is not applied to the maps; a susceptibility field
``eddy`` applied itself (TOPUP, or a GRE fieldmap) is rebuilt from the field,
as for the ``desc-sdc`` displacement map, and its Jacobian applied to the noise
map when ``eddy`` modulated the data. ``eddy``'s least-squares restoration
(``--resamp=lsr``) combines volumes of opposite phase encoding, which is not
modeled. With ``--distortion-group-merge average`` no ``space-ACPC`` maps are
written, because every averaged volume mixes two series. The in-brain
summaries of the ``space-ACPC`` maps are in ``desc-image_qc.tsv``
(:ref:`qc_data`).


**********************
Anatomical derivatives
**********************

In ``anat/``, nearly the same files as fMRIPrep writes, except that they are
in LPS+ orientation and AC-PC aligned::

  <source_entities>_space-ACPC_desc-preproc_T1w.nii.gz    # N4-corrected reference
  <source_entities>_space-ACPC_desc-brain_mask.nii.gz     # SynthStrip
  <source_entities>_space-ACPC_dseg.nii.gz                # SynthSeg tissue classes
  <source_entities>_space-ACPC_desc-aseg_dseg.nii.gz      # SynthSeg regions
  <source_entities>_space-ACPC_desc-unfatsat_T2w.nii.gz   # when a T2w is present

They are on the field of view of the template that anchors AC-PC alignment,
at the anatomical's own voxel size. With ``--anat-modality T2w`` the reference
is ``desc-preproc_T2w``. The preprocessed reference, brain mask and ``dseg``
are also written in every template space listed in ``--output-spaces``, as
``space-<template>``, with ``cohort-<label>`` for templates with cohorts. A
template listed with a TemplateFlow resolution is written on that grid, with
``res-<label>``; one listed without is written on the template's field of view
at the anatomical's own voxel size, with no ``res-``.

When ``anat`` or ``dwiref`` is among the output spaces, the reference, brain
mask and ``dseg`` are also written once in the anatomical frame, before AC-PC
alignment, at the anatomical's own resolution and with no ``space-`` entity, as
fMRIPrep writes its native-space anatomicals::

  <source_entities>_desc-preproc_T1w.nii.gz
  <source_entities>_desc-brain_mask.nii.gz
  <source_entities>_dseg.nii.gz


.. _transforms:

**********
Transforms
**********

Anatomical, in ``anat/``::

  sub-<label>_from-anat_to-ACPC_mode-image_xfm.mat
  sub-<label>_from-ACPC_to-anat_mode-image_xfm.mat
  sub-<label>_from-ACPC_to-<template>_mode-image_xfm.h5   # per standard space
  sub-<label>_from-<template>_to-ACPC_mode-image_xfm.h5
  sub-<label>[_ses-<label>]_from-orig_to-anat_mode-image_xfm.txt   # per input image

DWI, in ``dwi/``. The coregistration target is named after
``--dwiref-definition``, following fMRIPrep 26.0's convention: the level is
the ``space`` of the reference image, and ``desc-coreg`` marks the
transforms. With ``distortion-group`` (the default) each group's reference
is registered to the anatomical directly::

  <source_entities>_space-distortiongroup_dwiref.nii.gz
  <source_entities>_from-distortiongroup_to-ACPC_mode-image_desc-coreg_xfm.mat
  <source_entities>_from-ACPC_to-distortiongroup_mode-image_desc-coreg_xfm.mat

With ``subject``, one mid-point reference is built from every group's
reference and registered once::

  sub-<label>_space-subject_dwiref.nii.gz
  sub-<label>_space-ACPC_desc-subject_dwiref.nii.gz
  sub-<label>_from-subject_to-ACPC_mode-image_desc-coreg_xfm.mat
  sub-<label>_from-ACPC_to-subject_mode-image_desc-coreg_xfm.mat
  sub-<label>_desc-templateQC_dwiref.tsv

With ``session``, the same files are written once per session, each built from
that session's groups and named after it. Data without sessions get the
``subject`` files instead::

  sub-<label>_ses-<label>_space-session_dwiref.nii.gz
  sub-<label>_ses-<label>_space-ACPC_desc-session_dwiref.nii.gz
  sub-<label>_ses-<label>_from-session_to-ACPC_mode-image_desc-coreg_xfm.mat
  sub-<label>_ses-<label>_from-ACPC_to-session_mode-image_desc-coreg_xfm.mat
  sub-<label>_ses-<label>_desc-templateQC_dwiref.tsv

A reference built from two or more groups is the average of b=0 images that were
corrected for intensity nonuniformity with N4. The reference of a subject or
session with one group, and one built with ``--force t2w-based-dwiref``, come from
b=0 images without that correction, so their intensities are not comparable with
the others.

The per-group ``from-distortiongroup_to-<level>`` transform is written only
when ``--dwiref-construction-transform`` is ``Rigid`` or ``Affine``. The
nonlinear template builds produce an affine and a warp per group, which do
not fit a single-file transform, so with the default ``BSplineSyN`` no
transform out of ``space-distortiongroup`` is written.

A subject or session with a single distortion group builds no template: its
group's reference is written as ``space-<level>_dwiref``, its
``from-distortiongroup_to-<level>`` transform is an identity (written
whatever ``--dwiref-construction-transform`` is), and there is no
``desc-templateQC`` table, and no report of the group's b=0 aligned to the
reference, which would show the image against itself.

Head motion, eddy-current and susceptibility corrections are applied by
``eddy`` inside its own resampling and do not come out as reusable
transforms. DIFFPREP's per-volume transforms are in its own 24-parameter form,
reported in the confounds. *QSIPrep* writes neither as a transform.


.. _dwi_confounds:

*********
Confounds
*********

``<source_entities>_desc-confounds_timeseries.tsv`` has one row per volume of
the output::

  framewise_displacement	trans_x	trans_y	trans_z	rot_x	rot_y	rot_z	hmc_r2	hmc_xcorr	original_file	grad_x	grad_y	grad_z	bval

  n/a    -0.705	-0.002	0.133	0.119	0.350	0.711	0.941	0.943	sub-abcd_dwi.nii.gz	0.000	0.000	0.000	0.000
  16.343	-0.711	-0.075	0.220	0.067	0.405	0.495	0.945	0.946	sub-abcd_dwi.nii.gz	0.000	0.000	0.000	0.000
  35.173	-0.672	-0.415	0.725	0.004	0.468	1.055	0.756	0.766	sub-abcd_dwi.nii.gz	-0.356	0.656	0.665	3000.000

The motion parameters are the head motion method's estimates in RAS+
(translations in mm, rotations in radians), and framewise displacement is
computed from them. ``hmc_r2`` and ``hmc_xcorr`` are the whole-brain fit between
the model-predicted target and the corrected volume, from the model-based
methods (SHORELine and DIFFPREP). ``eddy``
and DIFFPREP add their per-volume eddy-current field coefficients as
``eddy_ec_*`` and ``diffprep_ec_*`` columns. The last columns are
bookkeeping: which input file, gradient direction and b-value each volume
came from, which helps track down corrupted volumes or a motion model that
fails on particular gradient strengths. With ``--denoise-method dwidenoise2``,
``DWIDenoise2_nonfinite_voxels`` counts the voxels of each volume where
``dwidenoise2`` wrote a non-finite value next to the region it excluded and
the undenoised value was kept (see :ref:`denoise_config`); a value above zero
marks a series whose edge voxels were not all denoised.
``DWIDenoise2_noise_map_nan_voxels`` repeats, in every volume of a series, the
number of voxels ``dwidenoise2`` marked with NaN in that series' noise map. The accompanying JSON
sidecar describes each column.


.. _qc_data:

********************
Quality control data
********************

``<source_entities>_space-ACPC_<res>_desc-image_qc.tsv`` has one row per output
image and is meant for comparing subjects before deciding whom to include in
a group analysis. Columns prefixed ``raw_`` are computed on the data before
preprocessing, and ``t1_`` columns on the preprocessed data. Each stage has
DSI Studio's quality measures :footcite:p:`yeh2019` and the following measures
from `cs_dmri <https://cs-dmri.readthedocs.io>`_:

``ndc``, ``ndc_masked``
    Neighboring DWI correlation over all voxels and inside the brain mask:
    the correlation of each diffusion-weighted volume with its nearest
    neighbor in q-space, averaged over all of them. Unlike DSI Studio's
    ``neighbor_corr``, it does not depend on the order of the volumes.
``dwi_contrast_ratio``, ``dwi_contrast_ratio_masked``
    The mean correlation of each diffusion-weighted volume with its nearest
    q-space neighbor over its mean correlation with the volume whose
    q-vector is closest to perpendicular to its own.
``n_outlier_slices``
    The number of slices whose in-plane smoothed intensity departs from the
    average of the two adjacent slices of the same volume by more than 2.5
    times the difference between those two slices.
``fixel_coherence``
    The FA-weighted fraction of anisotropic voxels whose principal diffusion
    direction lies within 15° of that of the neighboring voxel it points to.
``fixel_chain_length``
    The FA-weighted mean length, in mm, of the chains formed by linking each
    principal diffusion direction to its best continuation in the neighboring
    voxels. Noise, misregistration and a wrong gradient table shorten chains.
``gradient_table_ratio``
    The longest fiber-chain length obtained with any of the 24 axis
    permutations and flips of the gradient table, over that obtained with the
    table as used. It is 1 when the table as used is the most consistent with
    the anatomy; larger values suggest a permuted or flipped gradient table.
``n_dwi_volumes``, ``n_b0_volumes``
    The numbers of diffusion-weighted and b=0 volumes.

The brain mask is a SynthStrip mask of the mean b=0 image, restricted to
voxels with b=0 signal, for the raw data and the preprocessed DWI brain mask
afterwards. Full definitions are in the
cs_dmri documentation.

The motion summaries are ``mean_fd`` and ``max_fd``, ``max_translation`` and
``max_rotation``, and their frame-to-frame maxima ``max_rel_translation``
and ``max_rel_rotation``. ``t1_dice_distance`` is the Dice distance between
the DWI brain mask and the anatomical brain mask.

Three columns record how far the head moved between a fieldmap and the DWI. For a GRE
fieldmap the movement comes from its registration to the b=0 reference. For reverse
phase-encoded images (an ``epi`` fieldmap or a DWI series), the first b=0 of each is
registered to the first b=0 of the DWI for this purpose only, with FLIRT when
``--hmc-method eddy`` is used and with DIPY otherwise. Both are good to a few degrees;
DIPY can misjudge turns of more than about 30 degrees. The columns are present when
one of these corrected the distortion and both sides have a b=0, and report the largest
values when there are several fieldmaps or the output combines several distortion groups:

``fieldmap_rotation_deg``
    The rotation of the head, in degrees.
``fieldmap_displacement_mm``
    The displacement of the head, averaged over the brain, in mm.
``fieldmap_large_motion``
    ``True`` when the rotation exceeds 5 degrees or the displacement 10 mm. *QSIPrep*
    then also writes a warning to its log and to the HTML report. Either the head
    moved, and the field was measured with the head in another position, or the
    registration of the fieldmap failed; the distortion correction may be inaccurate
    in both cases. Check the distortion correction figures in the report.

Small values do not mean that the head moved. The reverse phase-encoded images are compared
before distortion correction, so their opposite distortions and the error of the registration
add to the reading: 21 pairs of scans acquired without a known movement read up to 3 degrees
and 3 mm. GRE fieldmaps are measured differently, so do not compare small values between the
two kinds of fieldmap.

``b0_tsnr_median``, ``_mean``, ``_standard_deviation``, ``_p05`` and ``_p95``
summarize the ``stat-tsnr`` map in the ``ACPC`` brain mask: each voxel's mean
over its standard deviation across the b=0 volumes of the preprocessed series.
Voxels without an estimate (no variance across the b=0 volumes) are left out,
and a series with fewer than two b=0 volumes gets no columns. When an output
combines several series, the differences between their b=0 volumes, such as
residual distortion between opposite phase encodings, lower it as noise and
motion do.

With ``--gradient-file``, the median, 95th percentile and maximum inside the
brain (suffixes ``_median``, ``_p95`` and ``_maximum``) of two more measures
are added:

``gradwarp_displacement_mm``
    The length of the gradient nonlinearity displacement *QSIPrep* applied,
    in the brain mask of the corrected b=0 image. With ``DIS2D`` data or
    ``--force gradwarp1D`` only the through-plane component is applied, so
    only it is counted; ``DIS3D`` data get no spatial correction and no
    columns.
``graddev_rotation_deg``
    The rotation angle of the gradient deviation matrix, in the ``ACPC``
    brain mask: the rotation left after the matrix's scaling and shear are
    removed, which is how far the diffusion encoding is turned at that voxel.

When a denoiser wrote ``space-ACPC`` noise, rank or rank density maps
(:ref:`denoising_maps`), their median, mean, standard deviation, 5th and 95th
percentiles in the ``ACPC`` brain mask are added (suffixes ``_median``,
``_mean``, ``_standard_deviation``, ``_p05`` and ``_p95``):

``noise_sigma``, or ``noise_residual_rms`` with ``patch2self``
    The noise map, in the intensity units of the preprocessed series. Its
    scale depends on the scanner and on bias field correction, so compare it
    across subjects from the same scanner and protocol.
``rank``, ``rank_density``
    The signal rank and signal-rank density maps.

Each member series' map counts once per output volume it describes, so a
short series, such as a few reverse phase-encoding b=0 volumes, weighs little.
With ``--distortion-group-merge average`` no ``space-ACPC`` maps are written
and these columns are absent.

When *QSIPrep* applied Jacobian or LSR weights, the same five summaries of the
weights in the ``ACPC`` brain mask are added as ``jacobian_weight_*``, along
with ``jacobian_weight_volume_deviation``. Weights that differ between volumes
are averaged over volumes first, as in the default ``desc-jacobian`` map, so
the columns do not depend on ``--write-jacobian-4d``;
``jacobian_weight_volume_deviation`` is how far each volume's own weight lies
from that mean (as a fraction, 99th percentile over voxels), and 0 when every
volume shares one map. A weight below 1 dims signal the acquisition
compressed, approaching 0 where it piled up, and a weight above 1 brightens
signal it stretched, so a low ``jacobian_weight_p05`` flags strong pile-up. As
for the derivative, modulation ``eddy`` applies internally is not included,
and an output assembled by ``--distortion-group-merge`` gets no columns.


.. _boilerplate:

********************
Citation boilerplate
********************

Every run writes ``log/<run uuid>/CITATION.md`` (with ``.html`` and ``.tex``
versions) describing the methods used, with citations for every tool. It is
also shown at the end of the visual report. ``--boilerplate-only`` writes it
without running anything, which is useful for checking what a set of
options will do.


**********
References
**********

.. footbibliography::
