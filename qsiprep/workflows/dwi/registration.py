# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
from nipype.interfaces import ants
from nipype.interfaces import utility as niu
from nipype.interfaces.ants import N4BiasFieldCorrection
from nipype.pipeline import engine as pe
from nireports.interfaces.reporting.base import (
    SimpleBeforeAfterRPT as SimpleBeforeAfter,
)
from niworkflows.engine.workflows import LiterateWorkflow as Workflow
from niworkflows.interfaces.nibabel import RegridToZooms
from packaging.version import Version

from ... import config
from ...data import load as load_data
from ...interfaces.ants import ImageMath
from ...interfaces.images import ExtractWM, ReferenceGridAtSpacing
from ...interfaces.itk import ACPCReport, AffineToRigid
from ...utils.versions import versioned

# Slack added around a brain mask before it restricts a structural -> b=0 rigid
FIXED_MASK_MARGIN_MM = 10.0

# Margin around the b=0 brain mask in the b=0 -> anatomical registration (#979)
COREG_MASK_MARGIN_MM = 5.0

DEFAULT_MEMORY_MIN_GB = 0.01


def init_rotation_search_wf(transform='Rigid', name='rotation_search_wf'):
    """Estimate an initial transform for a coregistration by global rotation search.

    ``antsAI`` refines a grid of candidate orientations (all combinations of
    three Euler angles at 20 degree spacing, +-81 degrees per axis) with a few
    conjugate-gradient iterations each and keeps the candidate with the best
    Mattes MI. A center-of-mass start alone leaves antsRegistration to recover
    the full rotation, and a Mattes fit reliably captures only rotations of a
    few tens of degrees; anything larger (an infant positioned differently for
    the dMRI than for the anatomical) converges to a rotated local optimum.
    The search runs on 4 mm resamples of the inputs: there are several hundred
    candidates, and the result only needs to land within the capture range of
    the full-resolution registration that follows.

    The multi-start optimizer behind ``antsAI`` carried state between starts
    before ANTs 2.6.0 (ANTs PR #1861), which made its answer depend on the
    order of the candidates; older ANTs installations get a warning.

    Parameters
    ----------
    transform : str, optional
        'Rigid', 'Similarity' or 'Affine': the transform ``antsAI`` optimizes
        at each candidate orientation. Use 'Rigid' between images of the same
        subject and 'Similarity' against a template, where scale is unknown.
    name : str, optional
        Name of workflow (default: ``rotation_search_wf``)

    Inputs
    ------
    fixed_image
        Image being registered to
    moving_image
        Image that will be transformed to fixed_image

    Outputs
    -------
    initial_transform
        ITK transform file, suitable for ``initial_moving_transform``
    """
    workflow = Workflow(name=name)
    inputnode = pe.Node(
        niu.IdentityInterface(fields=['fixed_image', 'moving_image']), name='inputnode'
    )
    outputnode = pe.Node(niu.IdentityInterface(fields=['initial_transform']), name='outputnode')

    res_fixed = pe.Node(RegridToZooms(zooms=(4.0, 4.0, 4.0), smooth=True), name='res_fixed')
    res_moving = pe.Node(RegridToZooms(zooms=(4.0, 4.0, 4.0), smooth=True), name='res_moving')

    # An arc of 0.45 (+-81 degrees) rather than 0.5 puts a 20-degree grid
    # point at -1 degree: most studies roughly align head position, so a start
    # next to identity matters more than reaching exactly +-90. Sloppy mode
    # shrinks the arc to +-18 degrees (8 candidates vs 729).
    arc_fraction = 0.1 if config.execution.sloppy else 0.45
    rotation_search = pe.Node(
        ants.AI(
            metric=('Mattes', 32, 'Regular', 0.25),
            transform=(transform, 0.1),
            search_factor=(20.0, arc_fraction),
            principal_axes=False,
            convergence=(10, 1e-6, 10),
            verbose=True,
        ),
        name='rotation_search',
        n_procs=config.nipype.omp_nthreads,
    )

    # nipype reports the last release tag (ANTs' "2.6.0.dev1" means one commit
    # past v2.6.0, and parses as "2.6.0"), so this catches exactly the builds
    # that predate the fix. None means ANTs is not on the path yet.
    ants_version = rotation_search.interface.version
    if ants_version and Version(ants_version) < Version('2.6.0'):
        config.loggers.workflow.warning(
            'antsAI from ANTs %s: versions before 2.6.0 carry optimizer state '
            'between candidate orientations (ANTs PR #1861), so the rotation '
            'search can return an arbitrary candidate. Upgrade ANTs.',
            ants_version,
        )

    workflow.connect([
        (inputnode, res_fixed, [('fixed_image', 'in_file')]),
        (inputnode, res_moving, [('moving_image', 'in_file')]),
        (res_fixed, rotation_search, [('out_file', 'fixed_image')]),
        (res_moving, rotation_search, [('out_file', 'moving_image')]),
        (rotation_search, outputnode, [('output_transform', 'initial_transform')]),
    ])  # fmt:skip
    return workflow


def init_structural_to_b0_alignment_wf(name='structural_to_b0_alignment_wf', masked=False):
    """Pre-align a structural image into the frame of a distorted b=0 reference.

    DRBUDDI rigidly registers its structural input to the b=0 internally, but
    only from a center-of-mass initialization, which cannot recover a large
    rotation between the anatomical and the dMRI acquisition, and it does not
    refine a coarse start all the way; unpile refines a rigid pose of its T2w
    reference jointly with the field, within the capture range of its start. An
    ``antsAI`` rotation search provides the capture range and a rigid
    ``antsRegistration`` started from it provides the accuracy; both receive
    the structural resampled into the b=0 frame through that transform.

    Parameters
    ----------
    name : str, optional
        Name of workflow (default: ``structural_to_b0_alignment_wf``)
    masked : bool, optional
        Restrict the rigid registration to ``b0_mask``, dilated by
        ``FIXED_MASK_MARGIN_MM`` (default: False, no mask)

    Inputs
    ------
    structural_image
        Anatomical image (e.g. the unfatsat T2w), in any orientation
    b0_ref
        b=0 reference image in the frame the distortion correction runs in
    b0_mask
        Brain mask of ``b0_ref`` (used only when ``masked``)

    Outputs
    -------
    structural_aligned
        The structural image resampled into the b=0 reference frame, on the
        b=0 field of view but at the structural image's own voxel size

    Notes
    -----
    The structural keeps its own voxel size on purpose. DRBUDDI sizes its
    working grid from the structural image's spacing, refining it by 1.3x
    until it is finer than 1 mm: a T2w handed over at the DWI's 1.7 mm is
    refined to 0.77 mm, which more than doubles the voxel count of a 1 mm
    T2w and exhausts an 8 GB GPU at the full-resolution stages. Resampling
    onto the DWI grid also discards the anatomical detail the structural
    metric is there to provide.
    """
    workflow = Workflow(name=name)
    inputnode = pe.Node(
        niu.IdentityInterface(fields=['structural_image', 'b0_ref', 'b0_mask']), name='inputnode'
    )
    outputnode = pe.Node(niu.IdentityInterface(fields=['structural_aligned']), name='outputnode')

    # fixed=b0: antsAI's transform then maps b0-space points to structural
    # space, which is exactly what resampling into the b0 frame needs
    rotation_search_wf = init_rotation_search_wf(transform='Rigid')
    ants_settings = load_data(
        'fmap-any_registration_testing.json'
        if config.execution.sloppy
        else 'fmap-any_registration.json'
    )
    refine_alignment = pe.Node(
        ants.Registration(from_file=str(ants_settings)),
        name='refine_alignment',
        n_procs=config.nipype.omp_nthreads,
    )
    # The b0's field of view and orientation, at the structural's voxel size
    reference_grid = pe.Node(ReferenceGridAtSpacing(), name='reference_grid')
    resample_structural = pe.Node(
        ants.ApplyTransforms(dimension=3, interpolation='LanczosWindowedSinc'),
        name='resample_structural',
    )

    if masked:
        # A mask clipped to the brain blinds the metric to the skull and scalp, so the
        # full-head structural can slide along the phase-encoding axis while the in-brain
        # histogram still matches; the margin keeps the head boundary in the metric.
        dilate_mask = pe.Node(
            niu.Function(function=_dilate_mask_mm, output_names=['out_file']),
            name='dilate_mask',
        )
        dilate_mask.inputs.margin_mm = FIXED_MASK_MARGIN_MM
        workflow.connect([
            (inputnode, dilate_mask, [('b0_mask', 'in_file')]),
            (dilate_mask, refine_alignment, [('out_file', 'fixed_image_masks')]),
        ])  # fmt:skip

    workflow.connect([
        (inputnode, rotation_search_wf, [
            ('b0_ref', 'inputnode.fixed_image'),
            ('structural_image', 'inputnode.moving_image'),
        ]),
        (inputnode, reference_grid, [
            ('b0_ref', 'fov_image'),
            ('structural_image', 'spacing_image'),
        ]),
        (inputnode, refine_alignment, [
            ('b0_ref', 'fixed_image'),
            ('structural_image', 'moving_image'),
        ]),
        (rotation_search_wf, refine_alignment, [
            ('outputnode.initial_transform', 'initial_moving_transform'),
        ]),
        (inputnode, resample_structural, [('structural_image', 'input_image')]),
        (reference_grid, resample_structural, [('out_file', 'reference_image')]),
        (refine_alignment, resample_structural, [('composite_transform', 'transforms')]),
        (resample_structural, outputnode, [('output_image', 'structural_aligned')]),
    ])  # fmt:skip
    return workflow


def init_b0_to_anat_registration_wf(
    write_report=True,
    transform_type='Rigid',
    masked=True,
    do_biascorr=True,
    name='b0_anat_coreg',
):
    """Build a workflow that registers a reference b0 image to T1 space.

    Calculates the registration between a reference b0 image and T1-space
    using `antsRegistration`, initialized by an ``antsAI`` rotation search
    so that large orientation differences between the dMRI and the
    anatomical are recovered.

    .. workflow::
        :graph2use: orig
        :simple_form: yes

        from qsiprep.workflows.dwi.registration import init_b0_to_anat_registration_wf
        wf = init_b0_to_anat_registration_wf(
                              transform_type="Rigid",
                              write_report=False)

    Parameters
    ----------
    write_report : bool, optional
        Should a reportlet be written?
    transform_type : str, optional
        Either "Rigid" or "Affine"
    masked : bool, optional
        N4-correct the b=0, register it to ``t1_preproc`` cut to ``t1_mask``,
        and restrict the metric to the b=0 brain mask (#979). False registers
        ``ref_b0_brain`` to ``t1_brain`` without a mask. Default: True.
    do_biascorr : bool, optional
        With ``masked``, N4-correct the b=0; the ``--dwi-biascorrect`` decision
        for the DWIs it references. Default: True.
    name : str, optional
        Name of workflow (default: ``b0_anat_coreg``)

    Inputs
    ------
    ref_b0_brain
        b=0 reference image (whole head when ``masked``)
    t1_brain
        Skull-stripped anatomical (without ``masked``)
    t1_preproc
        Bias-corrected anatomical (with ``masked``)
    t1_mask
        Brain mask of ``t1_preproc`` (with ``masked``)
    t1_seg
        Segmentation of preprocessed structural image, including
        gray-matter (GM), white-matter (WM) and cerebrospinal fluid (CSF)
    subjects_dir
        FreeSurfer SUBJECTS_DIR
    subject_id
        FreeSurfer subject ID

    Outputs
    -------
    itk_b0_to_t1
        Affine transform from ``ref_bold_brain`` to T1 space (ITK format)
    itk_t1_to_b0
        Affine transform from T1 space to DWI space (ITK format)
    coreg_metric
        Mattes score from the coregistration
    fallback
        Boolean indicating whether BBR was rejected (mri_coreg registration returned)
    report
        svg reportlet for the coregistration
    """
    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'ref_b0_brain',
                't1_brain',
                't1_preproc',
                't1_mask',
                't1_seg',
                'subjects_dir',
                'subject_id',
            ]
        ),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=['itk_b0_to_t1', 'itk_t1_to_b0', 'fallback', 'coreg_metric', 'report']
        ),
        name='outputnode',
    )

    workflow = Workflow(name=name)
    transform = 'rigid' if transform_type == 'Rigid' else 'affine'
    ants_version = versioned('*ANTs*', ants.Registration().version)
    workflow.__desc__ = (
        f'\n\nThe *b*=0 reference was coregistered to the anatomical reference with a '
        f'{transform} transform estimated by `antsRegistration` ({ants_version}). The '
        'registration was initialized by a global search over rotations with `antsAI`, so '
        'that large differences in head orientation between the DWI and anatomical scans '
        'were recovered. '
    )
    if masked and do_biascorr:
        workflow.__desc__ += (
            'The *b*=0 reference was first corrected for intensity non-uniformity with '
            '`N4BiasFieldCorrection` [@n4], with the field estimated from the *b*=0 with its '
            'intensity tails clipped, inside a brain mask computed with SynthStrip '
            '[@synthstrip]. It was registered to the bias-corrected anatomical reference cut '
            'to its brain mask, with the similarity metric restricted to the *b*=0 brain mask '
            f'dilated by {COREG_MASK_MARGIN_MM:g} mm. '
        )
    elif masked:
        workflow.__desc__ += (
            'A brain mask of the *b*=0 reference was computed with SynthStrip [@synthstrip]. '
            'The *b*=0 reference was registered to the bias-corrected anatomical reference '
            'cut to its brain mask, with the similarity metric restricted to the *b*=0 brain '
            f'mask dilated by {COREG_MASK_MARGIN_MM:g} mm. '
        )

    # Defines a coregistration operation
    coreg = ants.Registration()
    coreg.inputs.metric = ['Mattes']
    coreg.inputs.transforms = [transform_type]
    # All four levels in every mode. Stopping before the full-resolution level under --sloppy
    # saved 18 s but made the truth-scored coregistration drift: 0.1 deg with four levels on the
    # gradient-nonlinearity fixture, 1.15, 1.43 and 1.75 deg on three consecutive CI runs with
    # three (Random sampling at 2x shrink is what the last level pins down).
    coreg.inputs.shrink_factors = [[8, 4, 2, 1]]
    coreg.inputs.smoothing_sigmas = [[7.0, 3.0, 1.0, 0.0]]
    coreg.inputs.number_of_iterations = [[10000, 1000, 10000, 10000]]
    coreg.inputs.sigma_units = ['vox']
    coreg.inputs.sampling_strategy = ['Random']
    coreg.inputs.sampling_percentage = [0.25]
    coreg.inputs.radius_or_number_of_bins = [32]
    coreg.inputs.interpolation = 'HammingWindowedSinc'
    coreg.inputs.dimension = 3
    coreg.inputs.winsorize_lower_quantile = 0.025
    coreg.inputs.winsorize_upper_quantile = 0.975
    coreg.inputs.transform_parameters = [[0.2]]
    coreg.inputs.convergence_threshold = [1e-06]
    coreg.inputs.collapse_output_transforms = True
    coreg.inputs.write_composite_transform = False
    coreg.inputs.output_warped_image = True
    b0_to_anat = pe.Node(coreg, name='b0_to_anat', n_procs=config.nipype.omp_nthreads)

    rotation_search_wf = init_rotation_search_wf(transform='Rigid')

    if masked:
        fixed, moving = _connect_coreg_inputs(workflow, inputnode, b0_to_anat, do_biascorr)
    else:
        fixed, moving = (inputnode, 't1_brain'), (inputnode, 'ref_b0_brain')

    workflow.connect([
        (fixed[0], rotation_search_wf, [(fixed[1], 'inputnode.fixed_image')]),
        (moving[0], rotation_search_wf, [(moving[1], 'inputnode.moving_image')]),
        (rotation_search_wf, b0_to_anat, [
            ('outputnode.initial_transform', 'initial_moving_transform'),
        ]),
        (fixed[0], b0_to_anat, [(fixed[1], 'fixed_image')]),
        (moving[0], b0_to_anat, [(moving[1], 'moving_image')]),
        (b0_to_anat, outputnode, [
            ('forward_transforms', 'itk_b0_to_t1'),
            ('reverse_transforms', 'itk_t1_to_b0'),
            ('metric_value', 'coreg_metric'),
        ]),
    ])  # fmt:skip

    if write_report:
        # Flicker the anatomy against the b=0 that ANTs already resampled into
        # anatomical space, contoured with the GM/WM boundary -- the same
        # reportlet the distortion correction figures use. Both panels and the
        # segmentation are in anatomical space, so nothing needs resampling.
        sel_wm = pe.Node(ExtractWM(), name='sel_wm', mem_gb=DEFAULT_MEMORY_MIN_GB)
        coreg_rpt = pe.Node(
            SimpleBeforeAfter(before_label='Anatomical', after_label='b=0'),
            name='coreg_rpt',
            mem_gb=0.1,
        )
        workflow.connect([
            (inputnode, sel_wm, [('t1_seg', 'in_seg')]),
            (fixed[0], coreg_rpt, [(fixed[1], 'before')]),
            (b0_to_anat, coreg_rpt, [('warped_image', 'after')]),
            (sel_wm, coreg_rpt, [('out', 'wm_seg')]),
            (coreg_rpt, outputnode, [('out_report', 'report')]),
        ])  # fmt:skip

    return workflow


def _connect_coreg_inputs(workflow, inputnode, registration, do_biascorr):
    """Wire the masked registration's inputs; return its fixed and moving (node, field)."""
    # Deferred: anatomical.volume imports this module
    from ..anatomical import init_synthstrip_wf

    # Not b0_template_mask: it can predate SDC, and the subject template has none
    b0_mask_wf = init_synthstrip_wf(do_padding=True, name='b0_mask_wf')
    # Not t1_brain: with a single T1w it is cut before N4
    t1_brain_n4 = pe.Node(
        ants.MultiplyImages(dimension=3, output_product_image='t1_brain_n4.nii.gz'),
        name='t1_brain_n4',
    )
    grow_b0_mask = pe.Node(
        niu.Function(function=_grow_mask_mm, output_names=['out_file']),
        name='grow_b0_mask',
    )
    grow_b0_mask.inputs.margin_mm = COREG_MASK_MARGIN_MM

    workflow.connect([
        (inputnode, b0_mask_wf, [('ref_b0_brain', 'inputnode.original_image')]),
        (b0_mask_wf, grow_b0_mask, [('outputnode.brain_mask', 'in_file')]),
        (inputnode, t1_brain_n4, [
            ('t1_preproc', 'first_input'),
            ('t1_mask', 'second_input'),
        ]),
        # No T1w mask: with one, the coarse levels can leave the b=0 about 1 cm low (#979)
        (grow_b0_mask, registration, [('out_file', 'moving_image_masks')]),
    ])  # fmt:skip
    fixed = (t1_brain_n4, 'output_product_image')

    # Only the b=0 N4 follows --dwi-biascorrect; the masks and fixed image do not
    if not do_biascorr:
        return fixed, (inputnode, 'ref_b0_brain')

    omp_nthreads = config.nipype.omp_nthreads
    # As in the anatomical N4, the field is fitted on the clipped image (negative voxels
    # flatten it) and divides the original. A weight, not a mask: N4 leaves the voxels
    # outside a mask uncorrected
    clip_b0 = pe.Node(
        ImageMath(dimension=3, operation='TruncateImageIntensity', secondary_arg='0.01 0.999 256'),
        name='clip_b0',
    )
    n4_b0 = pe.Node(
        N4BiasFieldCorrection(
            dimension=3,
            copy_header=True,
            save_bias=True,
            shrink_factor=2,
            bspline_fitting_distance=150.0,
            bspline_order=3,
            n_iterations=[50, 50, 50, 50],
            convergence_threshold=1e-7,
            num_threads=omp_nthreads,
        ),
        name='n4_b0',
        n_procs=omp_nthreads,
    )
    unbias_b0 = pe.Node(
        ImageMath(dimension=3, operation='/', out_file='b0_n4.nii.gz'), name='unbias_b0'
    )
    workflow.connect([
        (inputnode, clip_b0, [('ref_b0_brain', 'in_file')]),
        (clip_b0, n4_b0, [('out_file', 'input_image')]),
        (b0_mask_wf, n4_b0, [('outputnode.brain_mask', 'weight_image')]),
        (inputnode, unbias_b0, [('ref_b0_brain', 'in_file')]),
        (n4_b0, unbias_b0, [('bias_image', 'secondary_file')]),
    ])  # fmt:skip
    return fixed, (unbias_b0, 'out_file')


def init_direct_b0_acpc_wf(write_report=True, name='b0_anat_coreg'):
    """Build a workflow that re-orients a b=0 image directly to AC-PC.

    A full affine registration is run,
    but only the rigid (translation + rotation) part is included.

    .. workflow::
        :graph2use: orig
        :simple_form: yes

        from qsiprep.workflows.dwi.registration import init_direct_b0_acpc_wf
        wf = init_direct_b0_acpc_wf(mem_gb=3,
                                    omp_nthreads=1,
                                    write_report=False)

    Parameters
    ----------
    write_report : bool, optional
        Should a reportlet be written?
    name : str, optional
        Name of workflow (default: ``b0_anat_coreg``)

    Inputs
    ------
    ref_b0_brain
        Reference image to which DWI series is aligned
        If ``fieldwarp == True``, ``ref_bold_brain`` should be unwarped
    t1_brain
        Standard space brain, either adult or infant template
    t1_seg
        Segmentation of preprocessed structural image, including
        gray-matter (GM), white-matter (WM) and cerebrospinal fluid (CSF)
    subjects_dir
        FreeSurfer SUBJECTS_DIR
    subject_id
        FreeSurfer subject ID

    Outputs
    -------
    itk_b0_to_t1
        Affine transform from ``ref_bold_brain`` to T1 space (ITK format)
    itk_t1_to_b0
        Affine transform from T1 space to DWI space (ITK format)
    coreg_metric
        Mattes score from the coregistration
    report
        svg reportlet for the coregistration
    """
    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'ref_b0_brain',
                't1_brain',
                't1_seg',
                'subjects_dir',
                'subject_id',
            ]
        ),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=['itk_b0_to_t1', 'itk_t1_to_b0', 'fallback', 'coreg_metric', 'report']
        ),
        name='outputnode',
    )

    workflow = Workflow(name=name)

    ants_settings = str(load_data('intermodal_ACPC.json'))
    acpc_reg = pe.Node(
        ants.Registration(from_file=ants_settings),
        name='acpc_reg',
        n_procs=config.nipype.omp_nthreads,
    )

    # The template is another subject at another age, so scale is unknown
    rotation_search_wf = init_rotation_search_wf(transform='Similarity')

    # Extract the rigid components of the transform
    itk_to_rigid = pe.Node(AffineToRigid(), name='itk_to_rigid')

    # Apply the rigid transform to the b=0 ref
    translation_warp = pe.Node(
        ants.ApplyTransforms(dimension=3, interpolation='BSpline'), name='translation_warp'
    )
    rigid_warp = pe.Node(
        ants.ApplyTransforms(dimension=3, interpolation='BSpline'), name='rigid_warp'
    )
    workflow.connect([
        (inputnode, rotation_search_wf, [
            ('t1_brain', 'inputnode.fixed_image'),
            ('ref_b0_brain', 'inputnode.moving_image'),
        ]),
        (rotation_search_wf, acpc_reg, [
            ('outputnode.initial_transform', 'initial_moving_transform'),
        ]),
        (inputnode, acpc_reg, [
            ('t1_brain', 'fixed_image'),
            (('t1_seg', _format_masks), 'fixed_image_masks'),
            ('ref_b0_brain', 'moving_image'),
        ]),
        (acpc_reg, itk_to_rigid, [('forward_transforms', 'affine_transform')]),
        (itk_to_rigid, rigid_warp, [('rigid_transform', 'transforms')]),
        (itk_to_rigid, translation_warp, [('translation_transform', 'transforms')]),
        (inputnode, rigid_warp, [
            ('ref_b0_brain', 'input_image'),
            ('t1_brain', 'reference_image'),
        ]),
        (inputnode, translation_warp, [
            ('ref_b0_brain', 'input_image'),
            ('t1_brain', 'reference_image'),
        ]),
        (itk_to_rigid, outputnode, [
            ('rigid_transform', 'itk_b0_to_t1'),
            ('rigid_transform_inverse', 'itk_t1_to_b0'),
        ]),
    ])  # fmt:skip

    if write_report:
        acpc_report = pe.Node(ACPCReport(), name='acpc_report')
        workflow.connect([
            (translation_warp, acpc_report, [('output_image', 'translation_image')]),
            (rigid_warp, acpc_report, [('output_image', 'rigid_image')]),
            (acpc_report, outputnode, [('out_report', 'report')]),
        ])  # fmt:skip

    return workflow


def _format_masks(mask_file):
    return ['NULL', mask_file]


def _dilate_mask_mm(in_file, margin_mm):
    """Dilate a binary mask by about ``margin_mm`` millimetres on its own grid."""
    from pathlib import Path

    import nibabel as nb
    import numpy as np
    from scipy import ndimage

    img = nb.load(in_file)
    iterations = max(1, int(np.ceil(margin_mm / min(img.header.get_zooms()[:3]))))
    dilated = ndimage.binary_dilation(np.asanyarray(img.dataobj) > 0, iterations=iterations)
    out_file = str(Path.cwd() / 'dilated_mask.nii.gz')
    out = nb.Nifti1Image(dilated.astype('uint8'), img.affine, img.header)
    out.set_data_dtype('uint8')
    out.to_filename(out_file)
    return out_file


def _grow_mask_mm(in_file, margin_mm):
    """Grow a binary mask by ``margin_mm`` of Euclidean distance (cf. ``_dilate_mask_mm``)."""
    from pathlib import Path

    import nibabel as nb
    import numpy as np
    from scipy import ndimage

    img = nb.load(in_file)
    mask = np.asanyarray(img.dataobj) > 0
    distance = ndimage.distance_transform_edt(~mask, sampling=img.header.get_zooms()[:3])
    out_file = str(Path.cwd() / 'grown_mask.nii.gz')
    out = nb.Nifti1Image((distance <= margin_mm).astype('uint8'), img.affine, img.header)
    out.set_data_dtype('uint8')
    out.to_filename(out_file)
    return out_file
