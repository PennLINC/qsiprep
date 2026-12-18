.. include:: ../links.rst

.. _resampling_methods:

#############################
Coregistration and resampling
#############################

After head motion and distortion correction, the DWI is registered to the
anatomical reference and resampled once into ``ACPC`` space.


.. _dwi_ref:

*******************
DWI reference image
*******************

:func:`qsiprep.workflows.dwi.util.init_dwi_reference_wf`

A reference image is built from the b=0 volumes of the corrected series,
with a generous brain mask. It is the coregistration target, the image the
fieldmap-less methods register, and the ``desc-preproc_dwiref`` derivative.

.. workflow::
    :graph2use: orig
    :simple_form: yes

    from qsiprep_docs import AP
    from qsiprep.workflows.dwi.util import init_dwi_reference_wf

    wf = init_dwi_reference_wf(source_file=AP, gen_report=True)


.. _b0_reg:

******************************
Registration to the anatomical
******************************

:func:`qsiprep.workflows.dwi.registration.init_b0_to_anat_registration_wf`

The reference is registered to the skull-stripped anatomical reference with
``antsRegistration``, rigidly by default or with an affine transform under
``--dwi2anat-dof 12``. Its result is the ``desc-coreg`` transform.

The registration is initialized by a global rotation search with
``antsAI``. A mutual-information registration reliably recovers rotations
of a few tens of degrees; a larger difference in head orientation between
the dMRI and the anatomical scan, which is common in infants, converges to a
wrong local optimum. ``antsAI`` therefore tries a grid of candidate
orientations (three Euler angles at 20 degree spacing, up to 81 degrees per
axis) on 4 mm resamples of the two images, refines each briefly, and hands
the best one to ``antsRegistration`` as the starting transform. The same
search initializes the T2w-to-T1w registration in the anatomical workflow,
the alignment of a T2w into the b=0 frame before DRBUDDI and unpile, and the
registrations of the GRE fieldmap and SyN corrections.

The b=0 reference is prepared before it is registered
(:func:`qsiprep.workflows.dwi.registration.init_registration_input_wf`). It is
corrected for intensity nonuniformity with ``N4BiasFieldCorrection``, and the
registration metric is restricted to its SynthStrip brain mask grown by 5 mm,
which leaves out most of the skull and scalp that the anatomical reference no
longer has. SynthStrip can cut off part of a strongly turned brain, so it runs
on a copy turned upright with the result of the rotation search. Only the b=0
side is masked. The corrected copy is used for registration only: the
resampled data come from the uncorrected images.

With ``--anat-modality none`` the reference is prepared in the same way and
registered to the template instead, with a similarity transform in the rotation
search since the scale is unknown, and only the rigid part of the result is kept.

.. workflow::
    :graph2use: orig
    :simple_form: yes

    from qsiprep.workflows.dwi.registration import init_b0_to_anat_registration_wf

    wf = init_b0_to_anat_registration_wf()

Session- and subject-level DWI reference
========================================

:func:`qsiprep.workflows.dwi.dwiref.init_dwiref_wf`

With ``--dwiref-definition subject``, the references of all the subject's
distortion groups are first combined into one mid-point template. With
``--dwiref-definition session``, the same is done once per session, from that
session's groups, and each session's template is registered to the anatomical
on its own; data without sessions get the subject-level template. The
description below is of one template, using the
transform and number of iterations from ``--dwiref-construction-transform``
and ``--dwiref-construction-iters``. Each reference is first corrected with
``N4BiasFieldCorrection``, and the linear registrations are restricted to the
first reference's SynthStrip brain mask grown by 5 mm. This mask is made
without turning the head upright. The starting template is built by
registering every reference to the first one (with the requested transform for
``Rigid`` and ``Affine``, rigidly for ``BSplineSyN`` and ``SyN``) and averaging
them after resampling each once to their mean position. ``Rigid`` and ``Affine``
templates then iterate registrations to the current template;
``BSplineSyN`` and ``SyN`` templates continue from the starting template with
``antsMultivariateTemplateConstruction2``. These registrations are initialized
from the images' centers of mass, which absorbs table-position shifts between
sessions; no rotation search is run at this step. That template is registered to the
anatomical once, and every group inherits the result, so preprocessed data
from different groups (for example different sessions) are directly
comparable. The agreement between each group's reference and the template
is written as a QC table and shown in the report. With a single distortion
group no template is built: that group's reference is the subject (or
session) reference, reached by an identity transform, and it is registered to
the anatomical in the same way. Which transforms are written in each case is
listed in :ref:`transforms`.

.. _dwiref_t2w:

By default, each group's corrected b=0 decides where the group goes: the
template is built from the b=0s, and the template (or, with
``--dwiref-definition distortion-group``, each b=0) is registered to the
anatomical. With ``--force t2w-based-dwiref``, a group whose DRBUDDI correction
includes a T2w is placed by that T2w instead, as DRBUDDI's rigid registration
of it to the b=0 placed it (``structural_used.nii``), and DRBUDDI always runs
its multistart search for that rigid rather than keeping its cross-correlation
or mutual-information result when the two roughly agree. Every such group then
brings a copy of the same T2w, so the groups are aligned to each other and to
the anatomical through the T2w, and differences in b=0 contrast, shading or
blur between sessions cannot pull them apart.

The T2w is used only to estimate transforms. Every image that is written or
shown is still DWI data: the subject template that is saved, its ACPC copy,
the template QC and every registration and distortion-correction report are
made from the b=0s, moved by the transforms the T2w produced. A b=0 that sits
badly against the anatomical in those reports therefore shows a real problem
with the DWI, not with the T2w.

.. workflow::
    :graph2use: orig
    :simple_form: yes

    from qsiprep_docs import T1W
    from qsiprep.workflows.dwi.dwiref import init_dwiref_wf

    wf = init_dwiref_wf(inputs_list=['sub-01_dir-AP', 'sub-01_dir-PA'], t1w_source_file=T1W)


.. _resampling:

**********
Resampling
**********

:func:`qsiprep.workflows.dwi.resampling.init_dwi_trans_wf`

Every transform that applies to a volume is composed into one: head motion
(when carried rather than applied by the backend), gradient nonlinearity,
susceptibility distortion, and coregistration. Each volume is resampled once
with that transform onto the ``ACPC`` grid of each ``acpc`` resolution in
``--output-spaces``, with
Lanczos windowed sinc interpolation :footcite:p:`lanczos`, or linear
interpolation when upsampling by more than 10%. The Jacobian weights
(:ref:`jacobian_methods`) are applied at the same step.

The gradient table is rotated by the linear part of each volume's
transform, and written in FSL (``.bval``/``.bvec``), MRtrix3 (``.b``) and
DSI Studio (``.b_table.txt``) formats. B1 bias field correction runs on the
resampled series (``--dwi-biascorrect``), followed by the quality measures
that fill the ``t1_`` columns of the image QC table.

.. raw:: html

    <object type="image/svg+xml" data="../_static/biascorr.svg" style="width: 100%; aspect-ratio: 1108 / 939"></object>

The report's bias field figure: a low-b and a high-b volume before and after
the correction (hover to flicker), with the estimated field drawn as
isolines. The field is estimated on the b=0 images and applied to every
volume, so the high-b panel shows the same correction. In this report the
two states are still labeled as in the denoising figure.

.. workflow::
    :graph2use: orig
    :simple_form: yes

    from qsiprep_docs import AP, OUTPUT_SPACES
    from qsiprep.workflows.dwi.resampling import init_dwi_trans_wf

    wf = init_dwi_trans_wf(source_file=AP, mem_gb=3, resolution=OUTPUT_SPACES[0].resolution)


.. _distortion_group_merge:

**********************
Merging corrected data
**********************

:func:`qsiprep.workflows.dwi.distortion_group_merge.init_distortion_group_merge_wf`

When an output's correction units were corrected separately, their
resampled results are combined according to ``--distortion-group-merge``:
concatenated along the fourth dimension (``concat``), averaged over images
that sampled the same q-space coordinate (``average``), or left as separate
outputs (``none``). The merged output gets its own report figures, QC table
and sidecar. The Jacobian and gradient deviation derivatives are not written
for merged outputs.


**********
References
**********

.. footbibliography::
