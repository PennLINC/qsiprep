.. include:: links.rst

.. _troubleshooting:

###############
Troubleshooting
###############

************
Getting help
************

If you have a question about how to use *QSIPrep* or about its behavior,
post it on `NeuroStars <https://neurostars.org/tag/qsiprep>`_ with the
``qsiprep`` tag in the "Software Support" category. Earlier questions are at
https://neurostars.org/tag/qsiprep/.

To report a bug or request a feature, open an issue at
https://github.com/pennlinc/qsiprep/issues. Include the command line, the
version, and the relevant part of the log.


.. _version_warnings:

****************
Version warnings
****************

At startup, *QSIPrep* checks the ``pennlinc/qsiprep`` image tags on Docker
Hub for a newer release (pre-releases excluded) and prints a notice to
standard error if one exists. The latest release is cached in
``~/.cache/qsiprep/latest`` for 14 days. Process a whole dataset with one
version (and, with containers, one image); upgrade between studies, not
in the middle of one. See :doc:`upgrading` for what changed between
releases.

It also checks whether the running version is listed in
`.versions.json <https://github.com/pennlinc/qsiprep/blob/main/.versions.json>`_
on the ``main`` branch, which records releases with a serious known flaw
and the reason. A flagged version prints a ``FLAGGED`` warning with that
reason. If yours is flagged, upgrade as soon as you can and check whether
the flaw affects outputs you have already produced.

Versions 1.0.2 through 26.2.0 are flagged because Patch2Self writes the
wrong data into the last volumes of some series
(:ref:`details <patch2self_warning>`).
The flaw is in the DIPY release those versions are built on, so no *QSIPrep*
release avoids it yet. Runs that use any other ``--denoise-method`` are not
affected and need no action. We will recommend ``patch2self`` again once the
next DIPY release includes the fix.

Both checks time out after a second and are skipped silently when the
network is unavailable.


********************
Logs and crash files
********************

Logs and crash files are written to
``<output_dir>/sub-<label>/log/<run uuid>/``. A crash file is written for
each node that failed and contains the command that was run, its output and
the traceback. The Nipype tutorial's `Errors and Crashes
<https://miykael.github.io/nipype_tutorial/notebooks/basic_error_and_crashes.html>`_
page explains how to read them. Rerunning with the same ``--work-dir`` picks
up after the last successful node.


.. _validation_errors:

**********************
BIDS validation errors
**********************

Unless ``--skip-bids-validation`` is given, *QSIPrep* first runs the BIDS
Validator on the requested participants (:ref:`input_validation`) and prints
its report. Each issue in the report starts with ``[ERROR]`` or ``[WARNING]``
and a code, followed by the files it was found in. Warnings do not stop the
run. Errors stop it before any processing, with the message::

    RuntimeError: The BIDS validator found errors in <bids_dir>; ...

``NOT_INCLUDED`` means that a file's name or location is not part of the BIDS
specification. Rename the file, or list it in a ``.bidsignore`` file at the top
of the dataset if it should stay.

If the message instead says that the validator stopped before it finished, the
validator itself failed and the dataset was not checked.


.. _grouping_errors:

****************************
Grouping and metadata errors
****************************

Before building the workflow, *QSIPrep* groups the subject's scans and checks
the metadata (see :ref:`grouping`). Warnings are printed and shown in the
report; errors stop the run before any processing, with the message::

    GroupingError: ... [<code>]

Run ``qsiplan`` on the dataset to see the same warnings and errors without
starting *QSIPrep* (:ref:`preview_grouping`). Every code is listed with its
meaning in the :external+qsiplan:doc:`qsiplan issue-code reference
<issue_codes>`. The ones seen most often:

``missing-pedir``
  A DWI series has no ``PhaseEncodingDirection``, so no susceptibility
  distortion correction can be estimated for it. Add the field to the
  sidecar.
``eddy-requires-shelled``
  The data are not shelled (Cartesian or random q-space sampling) and
  ``--hmc-method eddy`` cannot run. Use ``--hmc-method tortoise``.
``unlinked-fmap``
  A fieldmap in ``fmap/`` lists no DWI series in its ``IntendedFor`` or
  ``B0FieldIdentifier``, so it is not used. See :ref:`linking_fieldmaps`.
``partial-multipart``
  Some series of the subject have a ``MultipartID`` and others do not, so
  each series without one is an output of its own. Set ``MultipartID`` on
  every series you want combined (:ref:`grouping`).
``reverse-pe-not-inferred``
  The subject has linked fieldmaps, so no reverse phase-encoded pairs are
  inferred and the series named get no fieldmap. Link them too
  (:ref:`linking_fieldmaps`).
``fov-grid-mismatch`` / ``fov-oblique``
  Series that would be concatenated were acquired on different grids or with
  differently rotated fields of view. Use ``--separate-all-dwis``, or
  ``MultipartID`` to keep them apart; ``--ignore fov`` forces concatenation
  of rotated fields of view.
``no-sdc``
  No fieldmap reaches a series and no fallback is configured. The series is
  processed without distortion correction; set ``--sdc-anat-reference`` for a
  fieldmap-less correction.


***
FAQ
***

**Why did several runs become one output file?**
  By default all the DWI series of a session are concatenated so that head
  motion correction has as much data as possible. Use ``--separate-all-dwis``
  or ``MultipartID`` to change that (:ref:`grouping_flags`).

**Why is there no preprocessed DWI in MNI space?**
  The T1w cannot align white matter to a template accurately enough. Outputs
  are in the subject's ``ACPC`` space, and the ``ACPC`` to template transform
  is written so normalization can be done after model fitting, in
  `QSIRecon`_.

**My GRE fieldmap shows up as "also eligible" and is not applied.**
  The series is also linked to a reverse phase-encoded correction, which
  *QSIPrep* prefers. Starting DRBUDDI or unpile from the GRE fieldmap is
  currently disabled, so the GRE fieldmap goes unused (:ref:`sdc_gre_init`).
  To apply the GRE fieldmap itself, list
  only it in the series' ``B0FieldSource`` or pass ``--ignore pepolar-dwis``.

**SHORELine printed a removal notice.**
  ``--hmc-method shoreline`` is scheduled for removal. ``--hmc-method
  tortoise`` handles the same non-shelled data and also corrects eddy
  currents.

**QSIPrep warned me not to use patch2self.**
  The DIPY release *QSIPrep* is built on misplaces the last volumes of any
  series whose number of volumes is not a multiple of 5. Use ``dwidenoise``,
  ``dwidenoise2`` or ``svht`` until the next DIPY release fixes it
  (:ref:`details <patch2self_warning>`).

**How do I use the GPU with Apptainer?**
  Add ``--nv`` to the ``apptainer run`` call and pass ``--gpu`` with the tasks
  to accelerate (:ref:`hmc_flags`).

**QSIPrep refuses my GE gradient coefficient file.**
  Convert it to an ITK displacement field and pass that, or pass ``--ignore
  gradwarp`` (:ref:`gradient_files`).

**The run was killed with no error.**
  The process ran out of memory. On Docker Desktop, raise the memory limit to
  at least 6 GB. Otherwise lower ``--nprocs``, set ``--mem``, or add
  ``--low-mem``.

**How do I run only some sessions or files?**
  ``--session-label`` selects sessions, and ``--bids-filter-file`` any
  combination of BIDS entities (:ref:`running`).
