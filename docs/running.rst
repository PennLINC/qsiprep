.. include:: links.rst

.. _running:

###############
Running QSIPrep
###############

Most options have defaults that do not need to be changed. This page goes
through the options in the order they appear in ``qsiprep --help`` and says
what each one decides and when to change it. The full help text is on the
:doc:`cli` page.


*****************
A minimal command
*****************

Suppose the BIDS input contains::

  sub-1/ses-1/dwi/sub-1_ses-1_acq-multishell_run-01_dwi.nii.gz
  sub-1/ses-1/dwi/sub-1_ses-1_acq-multishell_run-02_dwi.nii.gz
  sub-1/ses-1/dwi/sub-1_ses-1_acq-multishell_run-03_dwi.nii.gz
  sub-1/ses-1/fmap/sub-1_ses-1_dir-PA_epi.nii.gz

with the ``epi`` fieldmap's ``IntendedFor`` naming the three DWI runs. One way
to process these data is::

  qsiprep /path/to/bids /path/to/output participant -w /path/to/work

The three positional arguments follow the BIDS App convention. Without
``--output-spaces``, the preprocessed DWI is written in ``ACPC`` space at
``res-nativemin``, the smallest voxel dimension of the input runs, made
isotropic (see :ref:`output_spaces_ref`). With these options the three runs are
denoised separately, concatenated, motion and distortion corrected as one
series with ``eddy`` and TOPUP, and written to
``/path/to/output/sub-1/ses-1/dwi/sub-1_ses-1_acq-multishell_space-ACPC_res-nativemin_desc-preproc_dwi.nii.gz``.
Adding ``--output-spaces acpc:res-1p7mm MNI152NLin2009cAsym`` would instead make
the preprocessed DWI 1.7 mm isotropic (``space-ACPC_res-1p7mm``) and also write
the transforms to that template and the anatomical derivatives in it.

How to run the container versions of this command is on the
:doc:`installation` page.


**************************************
Selecting subjects, sessions and files
**************************************

``--participant-label`` and ``--session-label`` take space-separated lists of
labels, with or without the ``sub-``/``ses-`` prefix. ``--bids-database-dir``
points PyBIDS at a reusable index, which saves minutes on large datasets, and
``--skip-bids-validation`` skips the check of the dataset with the BIDS
Validator (:ref:`input_validation`).

``--bids-filter-file`` restricts which files are read. *QSIPrep* finds its
inputs with one query per data type::

  {
      "fmap": {"datatype": "fmap"},
      "t2w": {"datatype": "anat", "suffix": "T2w"},
      "t1w": {"datatype": "anat", "suffix": "T1w"},
      "roi": {"datatype": "anat", "suffix": "roi"},
      "dwi": {"datatype": "dwi", "suffix": "dwi"}
  }

The filter file adds BIDS entities to these queries. This file selects
session ``MR1`` for the T1w and DWI queries, and runs 2 and 3 of the DWI
query only::

  {
      "t1w": {"session": "MR1"},
      "dwi": {"session": "MR1", "run": [2, 3]}
  }

Values may be lists, and ``"regex_search": "true"`` inside a query turns its
values into regular expressions (``"acquisition": "(?i)mprage"``). The list
of entities is in the `PyBIDS configuration
<https://github.com/bids-standard/pybids/blob/main/src/bids/layout/config/bids.json>`__.
If you want some scans combined and others processed separately, run
*QSIPrep* more than once with different filter files.

``--derivatives`` reuses an anatomical reference computed by sMRIPrep, or by
the anatomical stage of fMRIPrep. Each dataset is given as ``NAME=PATH`` or a
bare ``PATH``. With ``--anat-modality T1w``, a participant whose
``desc-preproc_T1w`` is in one of the datasets skips the merge, N4 and
SynthStrip, and every template in ``--output-spaces`` that the dataset has
transforms for skips its registration. The raw T1w images are still read
from the BIDS dataset, and they name the anatomical derivatives. See
:ref:`anatomical_methods` for what is reused and what still runs.


.. _workflow_scope:

**************
Workflow scope
**************

``--boilerplate-only`` writes the methods text (see :ref:`boilerplate`) and
exits. ``--reports-only`` rebuilds the HTML reports from an existing output
directory without running anything.

``--ignore`` switches off processing the data would otherwise trigger, and
``--force`` switches on processing the metadata would otherwise skip. Both
take space-separated lists.

.. list-table:: ``--ignore`` values
   :header-rows: 1
   :widths: 20 80

   * - Value
     - Effect
   * - ``fieldmaps``
     - Skip the ``fmap/`` directory. Reverse phase-encoded DWI runs still
       drive distortion correction.
   * - ``pepolar-dwis``
     - Stop pairing DWI series with each other for PEPOLAR estimation. The
       series are still processed, corrected by a fieldmap they are linked to,
       by a fieldmap-less method, or not at all.
   * - ``sdc``
     - No susceptibility distortion correction of any kind.
   * - ``t2w``
     - Drop T2w images, including T2w-based distortion correction.
   * - ``phase``
     - Ignore ``part-phase`` images; denoise as magnitude data.
   * - ``shims``
     - Treat all ``ShimSetting`` values as compatible when grouping series.
   * - ``fov``
     - Concatenate series with differently oriented fields of view anyway.
       The distortion correction is then misapplied to some of them.
   * - ``gradwarp``
     - No gradient nonlinearity correction, including the gradient deviation
       map.
   * - ``jacobian``
     - No Jacobian intensity modulation by *QSIPrep* itself. ``eddy``'s
       internal modulation is unaffected (see :ref:`jacobian_flags`).

.. list-table:: ``--force`` values
   :header-rows: 1
   :widths: 20 80

   * - Value
     - Effect
   * - ``sdc-anat-reference``
     - Use the fieldmap-less correction for every DWI series, instead of only
       for series no fieldmap reaches.
   * - ``one-pass-sdc``
     - Drop the second pass that SynB0 + TOPUP (a new synthetic b=0 from the
       b=0 the first field unwarped, then TOPUP again, with every head motion
       method) and GRE fieldmap registration (the magnitude registered again to
       the b=0 the first field unwarped, keeping the better-scoring pass) run by
       default. Faster, less accurate.
   * - ``gradwarp3D`` / ``gradwarp1D``
     - Apply the full 3D, or only the through-plane, gradient nonlinearity
       correction to every run regardless of ``ImageType``. Mutually
       exclusive; both need ``--gradient-file``.
   * - ``gre-sdc-after-eddy``
     - Apply a GRE fieldmap to ``eddy``'s outputs, as *QSIPrep* did before
       26.1, instead of handing it to ``eddy``. For comparing the two on real
       data. Deprecated, and will be removed in a future release.
   * - ``no-csf-synthstrip``
     - Restrict the nonlinear registration to the template with a tighter
       SynthStrip mask (its ``--no-csf`` model) that excludes CSF and dura, for
       brains where the default mask is looser than the template's. Saved
       brain masks and everything downstream of them are unaffected.
   * - ``t2w-based-dwiref``
     - Where DRBUDDI includes a T2w, place each DWI group by the T2w as
       DRBUDDI's rigid registration placed it on the corrected b=0, instead of
       by the b=0 itself, and have DRBUDDI always run its multistart search for
       that rigid. The subject's sessions then align to each other and to the
       anatomical through one T2w rather than through b=0s whose contrast and
       shading can differ between sessions. The T2w only estimates transforms:
       saved images, template QC and reports all show the b=0s (see
       :ref:`Session- and subject-level DWI reference <dwiref_t2w>`). Groups without a T2w
       in DRBUDDI are placed by their b=0, with a warning. Needs DRBUDDI and a
       T2w, so it cannot be combined with ``--ignore t2w``, ``--ignore sdc``,
       ``--sdc-method topup`` or ``--anat-modality none``.


.. _anatomical_flags:

*********************
Anatomical processing
*********************

``--anat-modality`` picks the *anatomical reference*, ``T1w`` (the default)
or ``T2w``. The reference is skull-stripped and segmented, defines the
subject's ``ACPC`` space, and is normalized to the template. Choose ``none``
to use no anatomical image at all; the b=0 reference is then rigidly aligned
to the template instead. This is rarely a good idea, because it is rare to
have dMRI data without a T1w or T2w of the same person.

``--subject-anatomical-reference`` decides how many anatomical spaces a
subject gets. ``first-lex`` (the default) aligns all sessions' anatomical
images to the first one, ``unbiased`` builds a mid-point template from them,
and ``sessionwise`` gives every session its own space and its own report.
See :ref:`anatomical_methods` for what each involves.

``--anat-biascorrect`` runs N4 on the anatomical images (``n4``, the default),
never (``none``), or only when ``ImageType`` does not contain ``NORM``
(``auto``). The anatomical reference is registered nonlinearly to every
standard space listed in ``--output-spaces``. Listing none (for example
``--output-spaces acpc:res-2mm``) skips that registration, which saves about
twenty minutes per template; the template-space anatomical derivatives and
the ``ACPC`` to template transforms are then not written.
``--force no-csf-synthstrip`` masks that registration with a
tighter brain mask when the default one lets the dura land on the
template's brain edge, as in atrophied brains (see :ref:`anatomical_methods`).

``--infant`` appends ``MNIInfant:cohort-auto`` to ``--output-spaces``, unless
an infant template (``MNIInfant`` or ``UNCInfant``) is already requested, and
the infant template then anchors AC-PC alignment. The cohort matching the
participant's age in months is read from ``participants.tsv`` or the
``*_sessions.tsv`` file. ``--infant`` also narrows the autobox padding of the
output grid and requires ``--subject-anatomical-reference sessionwise``; it
does not change ``--anat-modality``, so pass ``--anat-modality T2w`` when the
T2w is the better infant reference. The cohort selection follows `Nibabies
<https://nibabies.readthedocs.io/>`_.


.. _per_series:

************************
Per-series preprocessing
************************

Each DWI series is denoised on its own before series are concatenated. The
order is fixed: MP-PCA or patch2self denoising on the raw data, then Gibbs
unringing, then, after resampling, B1 bias field correction and b=0
intensity harmonization.

.. list-table::
   :header-rows: 1
   :widths: 22 26 26 26

   * -
     - Denoising
     - Gibbs unringing
     - B1 bias field correction
   * - What it removes
     - Random noise
     - Ringing at sharp edges
     - Smooth intensity non-uniformity
   * - Tools
     - ``dwidenoise`` (MRtrix3), ``dwidenoise2``, ``patch2self`` (DIPY),
       ``svht`` (``svht_denoise``)
     - ``mrdegibbs`` (MRtrix3), ``rpg`` (TORTOISE), ``svht`` (``svht_denoise``)
     - ``N4BiasFieldCorrection`` on the b=0 images, applied to the series
   * - Default
     - ``dwidenoise``
     - Off
     - On
   * - Option
     - ``--denoise-method``
     - ``--unringing-method``
     - ``--dwi-biascorrect``

``--dwidenoise-window`` sets the ``dwidenoise`` patch size in voxels, an odd
integer or ``auto`` (the default, derived from the number of volumes).
``dwidenoise2`` sizes its patches from its own schedule, and ``svht`` from
``extent``; both are set with ``--denoise-config`` (see below).
``dwidenoise`` and ``dwidenoise2`` are licensed for non-commercial use only;
``svht`` is not restricted. ``rpg`` unringing is the method for
partial Fourier acquisitions; ``mrdegibbs`` assumes full Fourier sampling.
``svht`` unringing reads ``PartialFourier`` from the sidecar: it handles full
Fourier sampling and 7/8 or 6/8 partial Fourier along the ``j`` axis, and
stops with an error for any other partial Fourier acquisition.
``--dwi-biascorrect auto`` skips bias correction when every DWI's
``ImageType`` contains ``NORM``, and ``none`` skips it always. We recommend
``none`` for prescan-normalized data. ``--no-b0-harmonization`` skips the
rescaling that matches b=0 intensities across series. ``--b0-threshold``
(default 100) is the b-value below which a volume counts as b=0.

.. _patch2self_warning:

.. warning::
   We do not currently recommend ``--denoise-method patch2self``. In DIPY
   1.10.0 through 1.12.1, Patch2Self writes the wrong data into the last
   volumes of any series whose number of volumes is not a multiple of 5: the
   last ``n % 5`` volumes receive the denoised output of other volumes, so a
   diffusion-weighted volume can end up in a b=0 slot and the reverse. No
   error is raised. *QSIPrep* 1.0.2 and later are built on one of those DIPY
   releases; this version prints a warning when ``patch2self`` is selected.
   Use ``dwidenoise``, ``dwidenoise2`` or ``svht`` instead.

   The bug is fixed in DIPY's development version but not in a release yet.
   We will recommend ``patch2self`` again as soon as the next DIPY release
   includes the fix and *QSIPrep* is built on it. See
   `PennLINC/qsiprep#1213 <https://github.com/PennLINC/qsiprep/issues/1213>`_
   for details and a short script that reproduces the bug.

With ``part-phase`` data, ``dwidenoise`` and ``dwidenoise2`` denoise the
complex signal. Whether the complex data are carried into unringing depends
on ``--mrtrix-version``: only the ``dev`` branch of MRtrix3 has a
complex-valued ``mrdegibbs``; with ``stable`` the data are reduced to
magnitude after denoising. ``svht`` denoising rotates the magnitude and phase
onto the real axis instead, and keeps the magnitude of the result.
``--ignore phase`` drops the phase images altogether.

.. _denoise_config:

Denoising settings
==================

``--denoise-config`` takes a JSON file with settings for the denoiser that
``--denoise-method`` selects, which must be ``dwidenoise2`` or ``svht``. The
keys the file may set depend on that method. Every key is optional and
unknown keys are an error. Settings the two tools share use the same key and
spelling. The file is checked when the command line is parsed, and a copy is
written to ``sub-<label>/log/<run uuid>/<method>.json`` in the output
directory.

dwidenoise2
-----------

Each key sets the ``dwidenoise2`` option of the same name, except
``filter_method``, which sets ``-filter``, and ``schedule``.

================================  ==========================================================
Key                               JSON value
================================  ==========================================================
``aggregator``                    ``"exclusive"``, ``"gaussian"``, ``"invl0"``, ``"rank"``
                                  or ``"uniform"``
``datatype``                      ``"float32"`` or ``"float64"``
``debias_anchor``                 ``"sample"`` or ``"group_mean"``
``decomposition``                 ``"bdcsvd"`` or ``"selfadjoint"``
``demean``                        ``"none"``, ``"volume_groups"``, ``"shells"`` or ``"all"``
``demod_axes``                    a list of non-negative integers, such as ``[0, 1]``
``demodulate``                    ``"none"``, ``"linear"``, ``"hann"`` or ``"apc"``
``estimator``                     ``"exp1"``, ``"exp2"``, ``"med"``, ``"mrm2023"`` or
                                  ``"tbme2022"``
``filter_method``                 ``"optshrink"``, ``"optthresh"`` or ``"truncate"``
``fixed_rank``                    an integer of at least 1
``noise_dof``                     an integer of at least 1
``noise_in``                      a number of at least 0; noise-map files are not supported
``preserve_noise_bias``           ``true`` or ``false``
``vst_method``                    ``"none"``, ``"linear"``, ``"foi"``, ``"koay"`` or ``"mom"``
``schedule``                      a list of iterations, or the name of a bundled schedule
================================  ==========================================================

``-aggregator_fwhm``, ``-rankpermm_in`` and the diagnostic export options
cannot be set. ``demodulate`` other than ``"none"`` needs ``part-phase``
data. ``noise_in`` only seeds the variance-stabilizing transform.

*QSIPrep* always passes ``demean`` explicitly. Left to its default,
``dwidenoise2`` infers b-value shells itself, and on non-shelled sampling
(DSI and compressed-sensing grids) it either pools all volumes or crashes on
pseudo-shells that leave volumes unassigned. When ``demean`` is omitted, every
series uses ``"all"``; ``"shells"`` is allowed only for series *QSIPrep*
classifies as shelled (the classification that decides whether ``eddy`` can
be used).

``dwidenoise2`` excludes voxels that hold the same value in every volume, such
as a background zeroed by masking or defacing, or a non-finite value in any
volume, and crashes when a large region of them lies far from valid data.
Excluded voxels more than 8 voxels from valid data are given small positive
values for denoising; nearer ones are left for ``dwidenoise2`` to exclude,
because filled voxels inside the patches of valid voxels bias the noise
estimate low. All excluded voxels are zero in the output. ``dwidenoise2`` can
write NaN into valid voxels at the edge of the region it excluded; where this
happens within 2 voxels of that region, the voxel keeps its undenoised value,
and the ``DWIDenoise2_nonfinite_voxels`` column of the confounds counts such
voxels in each volume. ``dwidenoise2`` marks each patch whose PCA failed with
NaN in its noise map; the native noise map keeps them, the
``DWIDenoise2_noise_map_nan_voxels`` column counts them, and they take the
median of their neighbors before the map is resampled. A ``dwidenoise2`` run
that fails, or that writes NaN or infinite values anywhere else, stops
processing at the denoising step.

``schedule`` lists the iterations of the multi-resolution noise estimation.
Each iteration is an object whose keys are the columns of a ``dwidenoise2``
schedule file: ``spatial_subsample`` (an integer or a list of three),
``kernel`` (``"aspect=2.0"``, ``"rmse=0.02"``, ``"rank"``, ``"radius=4"``,
``"voxels=100"``, ``"cuboid=1x"`` or ``"rank_fixed"``), ``smooth_noise`` and
``update_noise`` (booleans), ``temporal_subsample`` (a number in (0, 1]),
``partitions`` and ``max_partition_size``. The last iteration is the
reconstruction pass.

.. code-block:: json

  {
    "estimator": "exp2",
    "decomposition": "bdcsvd",
    "schedule": [
      {"spatial_subsample": 8, "kernel": "aspect=2.0", "update_noise": true},
      {"spatial_subsample": [4, 4, 2], "kernel": "rmse=0.02", "update_noise": true},
      {"spatial_subsample": 2, "kernel": "rank", "update_noise": false}
    ]
  }

``schedule`` may instead name a bundled schedule: ``"default"``,
``"legacy"`` or ``"vlarge"`` (recommended by ``dwidenoise2`` for more than
255 volumes). Without a ``schedule`` key, ``dwidenoise2`` uses its default,
except that ``fixed_rank`` selects the single-iteration ``fixedrank``
schedule and ``"vst_method": "none"`` a single iteration.

svht
----

Each key sets the ``svht_denoise`` option of the same name, except
``filter_method``, which sets ``-filter``, and ``demean``.

================================  ==========================================================
Key                               JSON value
================================  ==========================================================
``demean``                        ``"none"`` (the default) or ``"shells"``; ``"shells"``
                                  is recommended only for shelled schemes
``extent``                        an odd positive integer whose cube exceeds the number of
                                  volumes; omitted, ``svht_denoise`` picks the smallest
``filter_method``                 ``"optshrink"``, ``"optthresh"`` or ``"truncate"``
``aggregator``                    ``"gaussian"``, ``"uniform"`` or ``"exclusive"``
``aggregator_fwhm``               a number greater than 0; needs the ``"gaussian"``
                                  aggregator
``shape``                         ``"sphere"`` or ``"cube"``
``stride``                        ``1`` or ``2``; ``"exclusive"`` needs ``1``
``vst``                           ``true`` or ``false``
``noise_dof``                     an integer from 1 to 64
``preserve_noise_bias``           ``true`` or ``false``
================================  ==========================================================

Keys the file omits keep the ``svht_denoise`` defaults.

``"demean": "shells"`` removes the mean of each *b*-value shell before PCA and
restores it afterwards, and passes the series' b-values to ``svht_denoise``
with ``-bval``. **Use it only for shelled schemes** (single- or multi-shell
acquisitions). ``svht_denoise`` groups b-values into shells by clustering, with
neighbours less than 80 s/mm² apart sharing a shell. On a non-shelled scheme
(DSI, CS-DSI), that turns nearly every distinct b-value into its own shell of a
few volumes. Each such mean is restored without being denoised, so much of
the signal, and its noise, bypasses the denoiser. Even with ``"shells"``,
demeaning is skipped for a series where it would leave ``svht_denoise`` fewer
than three volumes to estimate the noise from.

``extent`` is the side of a cubic patch; a spherical patch holds at least
``extent`` cubed voxels. It is checked against each series' volume count when
the workflow is built. ``--dwidenoise-window`` does not apply to ``svht``.
``vst``, ``noise_dof`` and ``preserve_noise_bias`` describe the
variance-stabilizing transform of magnitude data, so they are an error for a
series with ``part-phase`` data, which ``svht_denoise`` rotates onto the real
axis instead.

.. code-block:: json

  {
    "filter_method": "optthresh",
    "shape": "cube",
    "noise_dof": 4
  }


.. _gradwarp_flags:

Gradient nonlinearity correction
================================

``--gradient-file`` enables gradient nonlinearity correction; the accepted
file formats are on the :ref:`data preparation <gradient_files>` page. Two
things are corrected: the spatial displacement of voxels, and the diffusion
encoding, which is written as a voxelwise gradient deviation map
(``*_graddev.nii.gz``). How much spatial correction a run gets is read from
its ``ImageType`` field. Wherever QSIPrep reads ``ImageType``, here and for
the two ``auto`` bias correction settings, it reads ``ImageTypeText`` as well:
Siemens XA software limits ``ImageType`` to four values and writes the
``NORM``, ``DIS2D`` and ``DIS3D`` flags to ``ImageTypeText`` instead.

===================  =======================================================
``ImageType`` tag    Behavior
===================  =======================================================
(no ``DIS`` tag)     Full 3D correction
``DIS2D``            Through-plane correction only; the scanner already
                     corrected in-plane distortion
``DIS3D``            No spatial correction; the scanner already applied it
===================  =======================================================

``--force gradwarp3D`` or ``--force gradwarp1D`` overrides the tag for every
run, and ``--ignore gradwarp`` disables both corrections. The deviation map
is written for every run that is not ignored, ``DIS3D`` included, because
no scanner corrects the encoding. It is not written for outputs assembled by
``--distortion-group-merge``.


.. _grouping_flags:

**************************
Grouping and concatenation
**************************

By default the DWI series of a session are concatenated into one output, so
head motion correction sees as much data as possible. The rules are on the
:ref:`data preparation <grouping>` page; two options change them.

``--separate-all-dwis`` processes every DWI series on its own, giving one
output per input file. ``--distortion-group-merge`` decides what happens to
the corrected halves of an output when they were corrected separately, as
they are for a reverse phase-encoded pair with TORTOISE: ``concat`` (the
default) appends them along the fourth dimension, ``average`` averages the
images at the same q-space coordinate, and ``none`` writes each correction
unit as its own output. Whether an output's series are corrected together
or separately depends on the head motion method: ``eddy`` with TOPUP corrects
a reverse phase-encoded pair as one series, so there is nothing to merge.

Use ``average`` for HCP-style data, where the whole sampling scheme was
acquired in both phase encoding directions::

  --hmc-method tortoise --distortion-group-merge average

This gives one image per q-space sample, like the HCP pipelines. ``concat``
keeps both copies.


.. _hmc_flags:

***************************************
Head motion and eddy-current correction
***************************************

``--hmc-method`` picks the software:

.. list-table::
   :header-rows: 1
   :widths: 18 30 52

   * - Method
     - Works on
     - Corrects
   * - ``eddy`` (default)
     - Single-shell and multi-shell schemes only
     - Head motion, eddy currents, and (with TOPUP or a GRE fieldmap)
       susceptibility distortion in one model. FSL ``eddy``.
   * - ``tortoise``
     - Any scheme, including Cartesian DSI and random q-space sampling
     - Rigid head motion and 24-parameter quadratic eddy currents. TORTOISE
       DIFFPREP.
   * - ``shoreline``
     - Any scheme
     - Head motion only, by registering each volume to a signal-model
       prediction. Scheduled for removal; use ``tortoise`` for non-shelled
       data.

``eddy`` refuses non-shelled data: the run stops with an
``eddy-requires-shelled`` error. What each method does, step by step, is in
:doc:`methods/hmc_eddy`, :doc:`methods/hmc_tortoise` and
:doc:`methods/hmc_shoreline`.

Each method reads its settings from a JSON file, and a default is used when
none is given:

``--eddy-config``
  The arguments to ``eddy``. The default is
  `eddy_params.json <https://github.com/PennLINC/qsiprep/blob/main/qsiprep/data/eddy_params.json>`__.
  Two keys are worth knowing: ``"method"`` (``jac`` or ``lsr``) is ``eddy``'s
  resampling method, which also decides whether ``eddy`` applies Jacobian
  modulation itself, and ``"estimate_move_by_susceptibility"`` lets ``eddy``
  model how the field changes with head position when it has a field to work
  with.
``--diffprep-config``
  The arguments to DIFFPREP. The default is
  `diffprep_params.json <https://github.com/PennLINC/qsiprep/blob/main/qsiprep/data/diffprep_params.json>`__.
  ``"correction_mode"`` selects ``"motion"`` (rigid head motion only),
  ``"quadratic"`` (the default) or ``"cubic"`` eddy-current models.
  ``"drbuddi_synth_shell_bval"`` is described with DRBUDDI in
  :doc:`methods/hmc_tortoise`.
``--shoreline-config``
  ``"model"`` (``"3dshore"``, ``"tensor"`` or ``"none"``), ``"iters"``
  (default 2) and ``"transform"`` (``"Affine"`` or ``"Rigid"``). Only valid
  with ``--hmc-method shoreline``.

GPU acceleration
================

``--gpu`` runs selected tasks on the GPU: ``eddy``, ``diffprep``,
``drbuddi``, ``synthstrip``, ``synthseg``, or ``all``. GPU memory is usually
the limit, so tasks are picked individually; an 8 GB card typically runs
``eddy``, ``diffprep`` and ``drbuddi`` but not the FreeSurfer deep-learning
tools. ``--gpu`` overrides ``use_cuda`` in the eddy and DIFFPREP config
files. GPU builds are not numerically identical to the CPU builds, so this
changes results, not only run time. The GPU must be exposed to the container
(``docker run --gpus all`` or ``apptainer run --nv``). The image ships CUDA
12.2. ``--tortoise-gpu-cpu-ratio`` tunes how DIFFPREP shares volumes between
the GPU and the CPU threads; the help text gives the formula.


.. _sdc_flags:

************************************
Susceptibility distortion correction
************************************

Which correction a series gets is decided from the data: a fieldmap linked to
the series is used if there is one, and reverse phase encoding is preferred
over a GRE fieldmap when both are linked. A series that no fieldmap reaches
is left uncorrected unless ``--sdc-anat-reference`` names an image, which
turns on the fieldmap-less correction, SynB0 + TOPUP unless
``--sdc-fieldmapless-method`` says otherwise. The options below change the
tools.

``--sdc-method``
  The tool for reverse phase-encoded (PEPOLAR) data. ``auto`` (the default)
  is TOPUP for ``eddy`` and DRBUDDI otherwise. ``topup`` and
  ``topup+drbuddi`` (TOPUP inside ``eddy``, then DRBUDDI refining its result)
  require ``--hmc-method eddy``; ``drbuddi`` works with every method.
``--sdc-fieldmapless-method``
  The correction for series that no fieldmap reaches. ``topup`` (the default)
  synthesizes a distortion-free b=0 from the T1w with SynB0-DISCO and pairs it
  with the acquired b=0 in TOPUP. ``syn`` registers the b=0 to the
  ``--sdc-anat-reference`` image with a SyN registration restricted to the
  phase-encoding axis, as fMRIPrep does. ``unpile`` fits the field by matching
  the motion-corrected b=0 to the ``--sdc-anat-reference`` image with a model
  of the EPI readout (:ref:`sdc_unpile`), after any head motion method.
``--sdc-anat-reference``
  The image the fieldmap-less correction uses. ``none`` (the default) leaves
  series that no fieldmap reaches uncorrected. ``synb0`` is the synthetic
  b=0, and works with every method; ``invt1w`` is the inverted-contrast T1w,
  for ``syn``; ``t2w`` is the T2w, for ``unpile``. Any other pairing with ``--sdc-fieldmapless-method`` is an
  error. ``synb0`` and ``invt1w`` need ``--anat-modality T1w``. A series that
  the selected correction cannot handle (no T1w, or no
  ``PhaseEncodingDirection`` or ``TotalReadoutTime``) is an error; pass
  ``--sdc-anat-reference none`` to process it uncorrected instead. Add
  ``--force sdc-anat-reference`` to use the fieldmap-less correction for every
  series, fieldmap or not.

What runs for each kind of data:

.. list-table::
   :header-rows: 1
   :widths: 25 25 25 25

   * - Data available
     - ``--hmc-method eddy``
     - ``--hmc-method tortoise``
     - ``--hmc-method shoreline``
   * - Reverse phase-encoded DWI series or ``epi`` fieldmap
     - TOPUP inside ``eddy``; or DRBUDDI after ``eddy``; or both
     - DRBUDDI after DIFFPREP
     - DRBUDDI after SHORELine
   * - GRE fieldmap
     - Inside ``eddy``
     - Applied after DIFFPREP
     - Applied after SHORELine
   * - T1w, ``--sdc-anat-reference synb0`` (``topup``, the default method)
     - Synthetic b=0 joins the TOPUP inputs before ``eddy``
     - TOPUP after DIFFPREP, from the motion-corrected b=0 and a synthetic b=0
       generated from it
     - TOPUP after SHORELine, likewise
   * - T1w, ``--sdc-fieldmapless-method syn``
     - SyN after ``eddy``
     - SyN after DIFFPREP
     - SyN after SHORELine
   * - T2w or T1w, ``--sdc-fieldmapless-method unpile``
     - unpile after ``eddy``, against the T2w or the synthetic b=0
     - unpile after DIFFPREP
     - unpile after SHORELine
   * - Nothing, or ``--sdc-anat-reference none``
     - Not corrected
     - Not corrected
     - Not corrected

A series left uncorrected is reported as a warning in the log and the report.
The tools themselves are described in :doc:`methods/sdc`.

.. _gre_init_flags:

GRE fieldmaps alongside DRBUDDI or unpile
=========================================

Starting DRBUDDI from a GRE fieldmap that also lists a reverse phase-encoded
pair, and using such a GRE fieldmap as the prior of an unpile correction
forced with ``--force sdc-anat-reference``, are currently disabled, because
neither performed well. The ``qsiplan`` report may still label that GRE
fieldmap ``(initializes DRBUDDI/unpile)``, but *QSIPrep* does not use it:
DRBUDDI starts from identity and unpile fits without a prior. To apply the
GRE fieldmap itself, see :doc:`troubleshooting`.


.. _jacobian_flags:

Intensity modulation
====================

Correcting a spatial distortion moves signal between voxels, so *QSIPrep*
also rescales the corrected image by the local volume change, following
TORTOISE. Which component applies it depends on the backend; the table is in
:ref:`jacobian_methods`. ``--ignore jacobian`` disables only the modulation
*QSIPrep* itself applies. ``eddy`` modulates its own eddy-current and
susceptibility corrections internally whenever its resampling method is
``jac`` (the default), and *QSIPrep* cannot undo that; with ``"method":
"lsr"`` in ``--eddy-config`` those corrections are not modulated at all.


.. _output_resolution:
.. _output_spaces_ref:

*****************************
Output spaces and resolutions
*****************************

``--output-spaces`` says where outputs are written. It takes one or more
space-delimited tokens, each naming a space and, optionally, a resolution or
cohort::

  --output-spaces acpc:res-2mm MNI152NLin2009cAsym

It defaults to ``acpc:res-nativemin MNI152NLin2009cAsym``, so that the
transforms `QSIRecon`_ needs for atlases and template-space maps are written.
``--infant`` adds ``MNIInfant:cohort-auto`` to the list unless an infant template
is already in it, so an infant run without ``--output-spaces`` also writes the
``MNI152NLin2009cAsym`` transforms. A
list given with ``--output-spaces`` replaces the default entirely: one that names
no template writes no template transforms and skips the nonlinear normalization
(unless fieldmap-less distortion correction needs it). At least one DWI space is
required.

DWI spaces
==========

The preprocessed DWI can be written in three spaces. Each is resampled in a
single step from the raw data, so requesting several does not add
interpolations to any of them.

``acpc``
  The anatomical reference, rotated so that the origin is at the anterior
  commissure, with the same orientation convention as the MNI templates
  (``space-ACPC``). This is the only space `QSIRecon`_ reads, so a run without
  ``acpc`` logs a warning.
``anat``
  The anatomical reference before AC-PC alignment (``space-anat``), as
  fMRIPrep's ``T1w`` space. It needs an anatomical image, so it cannot be used
  with ``--anat-modality none``.
``dwiref``
  The DWI reference frame that ``--dwiref-definition`` chose (see
  :ref:`dwiref_flags`): each distortion group's own *b*\=0 reference
  (``space-distortiongroup``), the session's *b*\=0 template
  (``space-session``) or the subject's *b*\=0 template (``space-subject``). The
  DWI is written beside the reference image it was resampled into, and no
  coregistration to the anatomical is applied. At the distortion-group level
  each distortion group has its own frame, so their ``dwiref`` outputs cannot
  be merged: combining ``dwiref`` with ``--distortion-group-merge`` stops the
  run when an output merges distortion groups. Use ``--dwiref-definition
  session`` or ``subject`` to give them one shared frame, or
  ``--distortion-group-merge none`` to keep them apart. An output never spans
  sessions, so the session level is enough.

Every DWI grid is axis-aligned and LPS-oriented, even in ``dwiref``, whose
reference image may be oblique: a space is a coordinate frame, not a voxel
grid. ``acpc`` grids cover the AC-PC anchor template, ``anat`` grids the
anatomical brain mask and ``dwiref`` grids the *b*\=0 brain mask, each with a
small margin. The DWI brain mask's Dice overlap with the anatomical brain mask
is computed in ``ACPC`` for every space and written to its series QC file.

Whenever ``anat`` or ``dwiref`` is requested, the preprocessed anatomical, its
brain mask and its segmentation are also written once in the anatomical frame,
at the anatomical's own resolution and with no ``space-`` entity
(``sub-1_desc-preproc_T1w.nii.gz``), as in fMRIPrep. Bring them into a
``dwiref`` frame with the written ``from-anat_to-ACPC`` and
``from-ACPC_to-<level>`` transforms.

The T1w cannot align white matter to a template accurately, so the preprocessed
DWI is never written in template space; spatial normalization is done after
models are fit, in `QSIRecon`_.

Resolutions
===========

A ``res-`` key sets the resolution of a space. Which forms are accepted depends
on whether the space is a DWI space or a template space.

On ``acpc``, ``anat`` and ``dwiref``:

- **Physical size**, in millimeters, such as ``res-2mm`` or ``res-1p5mm``
  (``p`` is the decimal point), or anisotropic, such as ``res-1p5x1p5x3mm``
  along the left-right, posterior-anterior and inferior-superior axes.
- **Native-resolution strategies**, ``res-nativemin`` (the default) and
  ``res-nativemax``. These take the smallest or largest voxel dimension of the
  runs that make up each output and use it isotropically: a 3x4x5 mm input
  gives 3x3x3 mm for ``nativemin`` and 5x5x5 mm for ``nativemax``.
- **The native voxel size**, ``res-native``: the runs' own voxel size along each
  world axis, which may be anisotropic. Its outputs carry no ``res-`` entity.

`QSIRecon`_ rejects anisotropic DWI. Native resolutions are taken from the runs
of each output, after concatenation and ``--distortion-group-merge``, so two
outputs of one subject can have different native resolutions. For an output
that combines runs of different voxel sizes, ``nativemin`` and ``nativemax``
take the smallest or largest dimension across all of its runs. ``res-native``
has no single voxel size there, so the run stops with an error naming each
run's voxel size. The resolved voxel size is recorded in the ``Resolution`` key
of each output's JSON sidecar.

Pass the acquired resolution to keep it, or a smaller value to upsample; some
downstream methods, such as fixel-based analysis, recommend at least 1.3 mm.
Head motion correction, distortion correction, coregistration and resampling
are combined so the data are interpolated as few times as possible (once with
SHORELine and DIFFPREP, twice with ``eddy``, which writes its own corrected
volumes). Resampling uses Lanczos windowed sinc interpolation, or linear
interpolation when upsampling by more than 10%.

On template spaces, only **TemplateFlow resolution labels** are accepted, such
as ``res-1`` or ``res-2``. The label selects the TemplateFlow grid the template
is fetched on, and appears as the ``res-`` entity in the output filenames.
Which labels exist varies by template; an unavailable label is rejected with
the list of valid ones. Physical (``mm``) sizes are not implemented for
template spaces and are rejected. A template listed without a label is written
on the template's field of view at the anatomical's own voxel size, with no
``res-`` entity, and so are the ``ACPC`` anatomicals.

Several DWI spaces and resolutions
==================================

Listing several DWI spaces or resolutions (``acpc:res-2mm acpc:res-1p5mm
anat``) resamples and writes the preprocessed DWI once per entry, each costing
roughly another full resampling pass. Every DWI derivative carries the
``res-`` entity of its resolution, even when only one is requested, as in
fMRIPrep, except ``res-native``. `QSIRecon`_ selects which resolution to
reconstruct by that entity.

Several DWI spaces and resolutions work with ``--distortion-group-merge``.
Each is merged separately and written with its own ``space-`` and ``res-``
entities, so *N* entries cost *N* merges, each with its own QC, on top of the
*N* resampling passes per correction unit.

Template spaces
===============

Any other space name (``MNI152NLin2009cAsym``, ``MNI152NLin6Asym``,
``MNIInfant``, ...) is a TemplateFlow template. Each template space gets the
``ACPC`` to template transforms and the anatomical derivatives (preprocessed
T1w/T2w, brain mask and segmentation) resampled into it, but never DWI. Each
template needs its own nonlinear registration of the anatomical reference, so
*N* templates cost *N* registrations. Requesting no standard space at all
(``--output-spaces acpc:res-2mm``) skips the registration entirely, unless
fieldmap-less distortion correction (``--sdc-anat-reference``) needs it.

A template may be listed at several TemplateFlow resolutions, either as
repeated tokens or with repeated ``res-`` keys::

  --output-spaces acpc:res-2mm MNI152NLin2009cAsym:res-1:res-2

Each resolution gets its own anatomical derivatives, tagged with its own
``res-`` entity. The transform does not depend on the resolution, so it is
estimated and written once.

AC-PC alignment is anchored to ``MNI152NLin2009cAsym``, or to the infant
template when one is requested (or ``--infant`` is given), whether or not that
template is listed in ``--output-spaces``. When several cohorts of that infant
template are requested, a ``cohort-auto`` entry anchors the alignment, because
it is the cohort matched to the participant's age; otherwise the first cohort
listed does. The other cohorts still receive their transforms and anatomical
derivatives. The choice is logged and stated in the subject summary of the
HTML report; the methods boilerplate names the template the AC-PC registration
used.

Cohorts
=======

Templates with cohorts, such as ``MNIInfant``, require a ``cohort-`` key.
``cohort-auto`` (``MNIInfant:cohort-auto``) picks the cohort from the
participant's age at run time, as ``--infant`` does (see
:ref:`anatomical_flags`); an explicit cohort such as ``MNIInfant:cohort-3``
skips that lookup.

``--output-spaces`` replaces ``--output-resolution``,
``--anatomical-template`` and ``--skip-anat-based-spatial-normalization``;
:doc:`upgrading` lists their equivalents.

Coregistration
==============

``--dwi2anat-dof`` is the number of degrees of freedom of the DWI to
anatomical registration, 6 (rigid, the default) or 12 (affine).

.. _dwiref_flags:

DWI reference construction
==========================

``--dwiref-definition`` decides which image is registered to the anatomical
reference. ``distortion-group`` (the default) registers each distortion
group's own b=0 reference. ``subject`` first builds one mid-point template
from every group's reference, registers that once, and has every group
inherit the result, so that data from different groups end up on exactly the
same alignment. ``session`` does the same within each session: one template
per session, built from that session's groups and registered to the
anatomical on its own. Groups from different sessions are then aligned to each
other only through the anatomical reference, not through a shared DWI
template. Data without sessions get the ``subject`` reference instead, with a
warning. ``--dwiref-construction-iters`` (at least 2) and
``--dwiref-construction-transform`` (``Rigid``, ``Affine``, ``BSplineSyN`` or
``SyN``) configure the template build. A subject or session with a single
distortion group gets the same outputs: no template is built, and that
group's reference becomes the reference, with an identity transform.
``subject`` cannot be combined with ``--subject-anatomical-reference
sessionwise``, which processes each session on its own and so cannot build a
reference that spans the subject's sessions; ``session`` can. Which transforms
are written in each case is described in :ref:`transforms`.


***********************
Resources and execution
***********************

``--nprocs`` (also ``--nthreads`` or ``--n-cpus``) caps the number of
threads across all processes and ``--omp-nthreads`` the number per process;
``--mem`` (or ``--mem-mb``) caps memory in MB, and accepts a ``G`` suffix.
``--low-mem`` trades disk in the working directory for memory.
``--use-plugin`` (or ``--nipype-plugin-file``) points at a Nipype plugin
file for cluster schedulers.

The final resampling of each output is the one step that may use more than
``--omp-nthreads`` threads. The ``--nprocs`` threads are divided between the
resamplings of the run (one per output series and resolution), with no fewer
than ``--omp-nthreads`` each, so a run with a single output resamples with all
of them and a run with many outputs resamples several at once.

``-w``/``--work-dir`` is where intermediate files go; a run that stops can be
restarted with the same working directory and picks up where it left off.
``--report-output-level`` chooses where the HTML reports are written
(``root``, ``subject``, ``session``, or ``auto``, which is ``session`` for
``--subject-anatomical-reference sessionwise`` and ``root`` otherwise).
``--config-file`` loads the settings of a previous run (its ``qsiprep.toml``
is in the log directory); command-line options override it.
A run stops at the first failed node (``--stop-on-first-crash``, the default);
``--no-stop-on-first-crash`` keeps running everything that does not depend on
it. ``--resource-monitor`` records memory and CPU use per node.
``--notrack`` opts out of usage reporting.
``-v``/``--verbose`` raises the log level; ``-vvv`` is debug. ``--version``
prints the version and exits.

``--sloppy``, ``--debug`` and ``--write-graph`` are for developing *QSIPrep*
itself. ``--sloppy`` output is not fit for analysis.

Templates come from TemplateFlow, in the directory named by the
``TEMPLATEFLOW_HOME`` environment variable. The container image holds the
files *QSIPrep* uses from the adult templates ``MNI152NLin2009cAsym`` and
``MNI152NLin6Asym``, so a run on adult data downloads no templates. Other
templates, including the MNIInfant cohorts used by ``--infant``, are
downloaded when a run first needs them. For
compute nodes without network access, populate a TemplateFlow directory once
on a connected machine and bind it as ``TEMPLATEFLOW_HOME``, as described in
:ref:`templateflow_cache`.


.. _reading_the_log:

***************
Reading the log
***************

With ``-v -v``, the terminal shows lines like::

  [Node] Setting-up "qsiprep_wf.single_subject_PNC_wf.dwi_finalize_acq_realistic_wf.transform_dwis_t1.final_b0_ref.b0ref_reportlet" in "/scratch/qsiprep_wf/single_subject_PNC_wf/dwi_finalize_acq_realistic_wf/transform_dwis_t1/final_b0_ref/b0ref_reportlet".
    201229-21:33:46,213 nipype.workflow INFO:
      [Node] Running "b0ref_reportlet" ("niworkflows.interfaces.registration.SimpleBeforeAfterRPT")
    201229-21:33:48,51 nipype.workflow INFO:
      [MultiProc] Running 2 tasks, and 3 jobs ready. Free memory (GB): 3.70/4.00, Free processors: 0/2.
                        Currently running:
                          * qsiprep_wf.single_subject_PNC_wf.dwi_finalize_acq_realistic_wf.transform_dwis_t1.final_b0_ref.b0ref_reportlet
                          * qsiprep_wf.single_subject_PNC_wf.anat_preproc_wf.mni_mask

These describe what is running. Here ``b0ref_reportlet`` and ``mni_mask``
run at the same time, and both of the two processors allowed by
``--nprocs 2`` are busy. The quoted name is the node, and the dotted path
before it is the chain of workflows it belongs to. Those workflow names
appear in the graphs on the :doc:`methods/index` pages: ``mni_mask`` is part
of the anatomical workflow, ``b0ref_reportlet`` of the DWI reference
workflow, and both sit under the subject workflow.
