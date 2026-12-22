.. include:: ../links.rst

.. _anatomical_methods:

#####################
Anatomical processing
#####################

:func:`qsiprep.workflows.anatomical.volume.init_anat_preproc_wf`

*QSIPrep* uses the anatomical reference for three things: a brain mask, a
tissue segmentation that the reports draw over the distortion correction
results, and the definition of the subject's ``ACPC`` space that every
output is written in. It also normalizes the reference to a template,
so that atlases can be brought into the subject's space later.

The reference can be the T1w or the T2w (``--anat-modality``). Whichever is
chosen, the steps are:

1. **Conform.** Every image of the reference contrast is reoriented to LPS+
   and resampled to a common voxel size.
2. **Merge.** If there are several images, they are N4-corrected and aligned
   to one another, starting from an alignment of their centers of mass, since
   sessions can place the head centimeters apart in scanner coordinates. With
   ``--subject-anatomical-reference first-lex`` (the
   default) they are registered to the first image in lexical order; with
   ``unbiased`` an unbiased mid-point template is built instead. Its first
   round registers every image to the first one and averages them after
   resampling each once to their mean position; the second registers every
   image to that template. The registration mask, made from the first image,
   moves with the template. The extra cost of the unbiased template is small
   for two images and about an order of magnitude for three or more.

   The merged reference is an average made the way ANTs builds templates,
   with ``AverageImages``: each aligned image is divided by its mean
   intensity, the images are averaged, and the average is sharpened with a
   Laplacian filter, which ANTs applies to counter the blur of averaging
   resampled images. With ``first-lex`` the images are averaged where the
   first one lies; with ``unbiased`` the reference is the first round's
   average, at their mean position. A reference merged from several images
   therefore has stronger edges than a single image, which is not averaged
   and not sharpened.

   The run stops with an error if an image did not land on the first: inside
   the registration mask, every aligned image must correlate with the first
   at 0.5 or more (aligned images of one head have scored 0.95-0.98,
   misregistered ones 0.03-0.10).
3. **Brain extraction** with SynthStrip :footcite:p:`synthstrip`.
4. **Tissue segmentation** with SynthSeg :footcite:p:`synthseg1`, giving the
   tissue-class ``dseg`` and the regional ``desc-aseg_dseg`` derivatives.

   .. figure:: ../_static/segmentation.svg

       The SynthSeg tissue classes drawn over the anatomical reference, as
       shown in the report.

   If T2w images are present alongside a T1w reference and the selected
   distortion correction uses them (DRBUDDI, or unpile with
   ``--sdc-anat-reference t2w``), several T2ws are first merged into one T2w
   reference the way the reference contrast is in step 2, following
   ``--subject-anatomical-reference`` and with the same check: images of one
   contrast align with each other more closely than each of them does with
   the T1w. The T2w reference is registered to the AC-PC-aligned T1w brain
   with an affine ``antsRegistration``. Each T2w is then resampled into
   ``ACPC`` in a single interpolation, through its merge transform and that
   registration together. The resampled images are each divided by their
   mean and averaged, without the sharpening that the merge applies to its
   own averages. The result is written as ``desc-preproc_T2w``, with a
   skull-desaturated copy (``desc-unfatsat_T2w``) that DRBUDDI and unpile
   register to.

   The registration always starts from an ``antsAI`` rotation search (see
   :ref:`b0_reg`), because the head can move by a large angle or distance
   between two scans of one session. Every session's dMRI uses the same
   subject-level T2w, sessions without anatomical images included.

   The run stops with an error if the T2w covers less than 95% of the T1w
   brain mask, or if its own brain mask overlaps the T1w's with a Dice
   coefficient below 0.8.

5. **AC-PC alignment.** The reference is rigidly registered to the template,
   starting from an ``antsAI`` rotation search so that a strongly tilted head
   is still found,
   and the rigid transform defines ``ACPC`` space: the origin at the anterior
   commissure and the axes aligned with the template's, but with the
   subject's own brain shape and size. All outputs are written in this space.
6. **Spatial normalization.** ``antsRegistration`` registers the reference to
   the template in a multi-scale, mutual-information based, nonlinear scheme.
   The forward and inverse transforms are written with the anatomical
   derivatives. It runs once per standard space in ``--output-spaces``,
   starting from the ``ACPC``-aligned reference, and is skipped when no
   standard space is requested.

   The subject's brain mask restricts this registration. The default
   SynthStrip mask keeps CSF and dura at the brain border, whereas the
   template's brain mask is tight around the brain, so in atrophied brains
   the registration can pull the dura, rather than the cortex, onto the
   template's brain edge. ``--force no-csf-synthstrip`` runs a second
   SynthStrip with its ``--no-csf`` model and uses that tighter mask for
   the nonlinear registration only. The AC-PC alignment, the saved
   ``desc-brain_mask`` images and the DWI workflows keep the default mask,
   so the flag changes the ``from-ACPC_to-<template>`` transforms and
   nothing downstream of the masks.

   .. raw:: html

       <object type="image/svg+xml" data="../_static/T1MNINormalization.svg" style="width: 100%; aspect-ratio: 1108 / 470"></object>

   The report's normalization figure alternates between the template and the
   normalized T1w while the pointer is over it.

The preprocessed reference defines ``ACPC`` space. With several input
images, that space is not exactly aligned with any one of them; the
``from-orig_to-anat`` transforms map each input into it.

.. workflow::
    :graph2use: orig
    :simple_form: yes

    from qsiprep_docs import ACPC_ANCHOR, OUTPUT_SPACES
    from qsiprep.workflows.anatomical.volume import init_anat_preproc_wf

    wf = init_anat_preproc_wf(
        num_anat_images=1,
        num_additional_t2ws=0,
        has_rois=False,
        output_spaces=OUTPUT_SPACES,
        acpc_anchor=ACPC_ANCHOR,
    )


**********************************
Precomputed anatomical derivatives
**********************************

:func:`qsiprep.workflows.anatomical.volume.init_precomputed_anat_wf` and
:func:`qsiprep.workflows.anatomical.volume.init_precomputed_normalization_wf`

``--derivatives`` points *QSIPrep* at an existing sMRIPrep dataset, or at an
fMRIPrep dataset, whose anatomical outputs are the same. With
``--anat-modality T1w``, if a dataset has a ``desc-preproc_T1w`` for the
participant, *QSIPrep* uses it in place of steps 1-3: its
``desc-brain_mask`` replaces SynthStrip, and its ``from-orig_to-T1w``
transforms become the ``from-orig_to-anat`` transforms. The reference keeps
the derivatives' frame and orientation, so their transforms stay valid for
it. The derivatives' tissue classes (``dseg``) become the ``dseg``
derivative, relabeled to *QSIPrep*'s classes (1 CSF, 2 gray matter, 3 white
matter). If the derivatives include FreeSurfer's ``aseg`` of the reference
(``desc-aseg_dseg``, which fMRIPrep and sMRIPrep write when they ran
FreeSurfer), it replaces SynthSeg (step 4), whose labels are the same, as the
``desc-aseg_dseg`` derivative. Otherwise SynthSeg segments the reference, and
a ``dseg`` missing from the derivatives is made from its labels.

sMRIPrep writes its registration to each template as an ITK composite of an
affine followed by a SyN warp
(``from-T1w_to-<template>_mode-image_xfm.h5`` and its inverse), estimated
with the same niworkflows interface *QSIPrep* uses. For every template in
``--output-spaces`` that the derivatives cover:

- If it is the template that anchors AC-PC alignment, the AC-PC transform
  (step 5) is the rigid component of that composite's affine, extracted as
  *QSIPrep* does from its own registration, and no registration runs. The
  composite must hold exactly one affine; *QSIPrep* stops with an error
  otherwise.
- The ``from-ACPC_to-<template>`` transform is the derivatives' transform
  applied after the inverse AC-PC transform, written as one composite, and
  the ``from-<template>_to-ACPC`` transform is its inverse. Step 6 does not
  run. The normalization reportlet shows the reference resampled through the
  composed transform.

Templates the derivatives do not cover are registered as in steps 5 and 6,
starting from the precomputed reference.

**Which reference is used.** With ``--subject-anatomical-reference
sessionwise``, a reference from the session being processed is preferred to
one without a session entity. Otherwise a reference without a session entity
is used, or else the reference of a session whose T1w images *QSIPrep* is
processing; a reference from any other session is ignored, and *QSIPrep*
builds its own.

**Which images it covers.** Each T1w image is matched to its
``from-orig_to-T1w`` transform. An image without one was left out of the
derivatives' reference (sMRIPrep drops images whose resolution differs from
the others), so *QSIPrep* leaves it out too and logs a warning. If the
derivatives have transforms but none for the selected images, the reference
was computed from other images and *QSIPrep* stops with an error. An identity
transform is used only for a single image when the derivatives have no
``from-orig_to-T1w`` transforms at all.

**How it was built.** *QSIPrep* reuses the precomputed reference however it
was built, so ``first-lex`` and ``unbiased`` do not change it: its anatomical
space follows the setting the derivatives were run with. fMRIPrep records
that setting in ``sub-<label>/log/<run>/fmriprep.toml``
(``subject_anatomical_reference``, or ``longitudinal`` in older releases).
*QSIPrep* logs it and warns when it differs from its own
``--subject-anatomical-reference``. sMRIPrep does not record it, so with
sMRIPrep derivatives *QSIPrep* warns only when ``unbiased`` was requested, or
when ``sessionwise`` was requested and the reference has no session entity:
each session is then processed separately but with the same subject-level
reference. The T2w images are still merged following *QSIPrep*'s own
setting, which does not matter, because the T2w reference is then registered
to the T1w reference.

*******
Lesions
*******

For patients with focal lesions (stroke, tumor resection), a binary lesion
mask (1 inside the lesion) in the same space and resolution as the T1w,
named ``sub-<label>_label-lesion_roi.nii.gz`` in ``anat/``, is used as a
mask during spatial normalization :footcite:p:`brett2001`, so that healthy
tissue is not warped into the lesion or the other way around.


********
Sessions
********

By default the anatomical images of all sessions are merged into one
reference and one ``ACPC`` space per subject. ``--subject-anatomical-reference
sessionwise`` processes each session with its own reference, its own space
and its own report, which is required with ``--infant`` and appropriate
whenever the anatomy changes between sessions.


***********
Infant data
***********

``--infant`` replaces the adult template with the MNIInfant cohort matching
the participant's age (see :ref:`running` for where the age is read from).
The cohort selection follows Nibabies. Brain extraction and segmentation are
the same as for adults.


*******************
No anatomical image
*******************

With ``--anat-modality none`` there is no anatomical workflow. The b=0
reference is registered directly to the template and only the rigid part of
that registration is kept, which gives an AC-PC aligned b=0 that keeps the
shape and size of the original. There is no tissue segmentation in the
reports and no template normalization.


**********
References
**********

.. footbibliography::
