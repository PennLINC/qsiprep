# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
from nipype.interfaces import ants
from nipype.interfaces import utility as niu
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

# Slack added around a brain mask before it restricts a registration metric: the margin
# keeps the head boundary in the metric, which a mask clipped to the brain would hide
METRIC_MASK_MARGIN_MM = 10.0
# The same slack for a b=0 moving image. Smaller, because what lies outside the brain in a
# b=0 (CSF, dura, scalp) has no counterpart in the skull-stripped image it is registered to.
B0_MASK_MARGIN_MM = 5.0

DEFAULT_MEMORY_MIN_GB = 0.01


def init_registration_input_wf(bias_correct=True, upright=False, name='registration_input_wf'):
    """Prepare an EPI image (a b=0 reference or template) to enter a registration.

    Every registration that moves a b=0 image gets it through this workflow, so they all
    see the same thing: an image corrected for intensity nonuniformity and a metric mask.

    The brain mask comes from SynthStrip (niimath's surface stripper under ``--sloppy``) on
    the image itself, since the masks made upstream predate distortion correction or are
    missing for subject templates. N4 follows the anatomical recipe: the field is fitted on
    a copy with its intensity tails clipped (near-zero voxels are huge outliers in N4's
    log-domain fit), weighted by the brain mask, and the original image is divided by it.
    The metric mask is the brain mask grown by ``B0_MASK_MARGIN_MM``.

    Parameters
    ----------
    bias_correct : bool, optional
        Run N4 (default). Without it ``out_file`` is the input, for images that are only
        registered to others from the same acquisition (the b=0 volumes of one run share
        one receive field).
    upright : bool, optional
        Run SynthStrip on ``in_file`` resampled through ``upright_transform`` and bring the
        mask back. SynthStrip cuts off part of a strongly turned brain.
    name : str, optional
        Name of workflow (default: ``registration_input_wf``)

    Inputs
    ------
    in_file
        The 3D image to prepare
    upright_transform, upright_reference
        (``upright`` only) an approximate transform from ``in_file`` to an image with the
        head upright, and that image

    Outputs
    -------
    out_file
        The whole-head image, bias corrected unless ``bias_correct`` is False
    brain_mask
        SynthStrip brain mask of ``in_file``
    metric_mask
        ``brain_mask`` grown by ``B0_MASK_MARGIN_MM``
    """
    # Deferred: anatomical.volume imports this module
    from ..anatomical import init_synthstrip_wf

    workflow = Workflow(name=name)
    inputnode = pe.Node(
        niu.IdentityInterface(fields=['in_file', 'upright_transform', 'upright_reference']),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(fields=['out_file', 'brain_mask', 'metric_mask']),
        name='outputnode',
    )

    synthstrip_wf = init_synthstrip_wf(do_padding=True, name='synthstrip_wf')
    grow_mask = pe.Node(
        niu.Function(function=_dilate_mask_mm, output_names=['out_file']),
        name='grow_mask',
    )
    grow_mask.inputs.margin_mm = B0_MASK_MARGIN_MM

    if upright:
        to_upright = pe.Node(
            ants.ApplyTransforms(dimension=3, interpolation='Linear', float=True),
            name='to_upright',
        )
        from_upright = pe.Node(
            ants.ApplyTransforms(
                dimension=3, interpolation='NearestNeighbor', invert_transform_flags=[True]
            ),
            name='from_upright',
        )
        workflow.connect([
            (inputnode, to_upright, [
                ('in_file', 'input_image'),
                ('upright_reference', 'reference_image'),
                ('upright_transform', 'transforms'),
            ]),
            (to_upright, synthstrip_wf, [('output_image', 'inputnode.original_image')]),
            (synthstrip_wf, from_upright, [('outputnode.brain_mask', 'input_image')]),
            (inputnode, from_upright, [
                ('in_file', 'reference_image'),
                ('upright_transform', 'transforms'),
            ]),
        ])  # fmt:skip
        mask_source = (from_upright, 'output_image')
    else:
        workflow.connect([(inputnode, synthstrip_wf, [('in_file', 'inputnode.original_image')])])
        mask_source = (synthstrip_wf, 'outputnode.brain_mask')

    workflow.connect([
        (mask_source[0], grow_mask, [(mask_source[1], 'in_file')]),
        (mask_source[0], outputnode, [(mask_source[1], 'brain_mask')]),
        (grow_mask, outputnode, [('out_file', 'metric_mask')]),
    ])  # fmt:skip

    if not bias_correct:
        workflow.connect([(inputnode, outputnode, [('in_file', 'out_file')])])  # fmt:skip
        return workflow

    truncate = pe.Node(
        ImageMath(dimension=3, operation='TruncateImageIntensity', secondary_arg='0.01 0.999 256'),
        name='truncate',
    )
    # dwibiascorrect's N4 settings, which the DWIs themselves are corrected with
    n4 = pe.Node(
        ants.N4BiasFieldCorrection(
            dimension=3,
            copy_header=True,
            save_bias=True,
            n_iterations=[1000],
            convergence_threshold=0.0,
            shrink_factor=4,
            bspline_fitting_distance=100.0,
            num_threads=config.nipype.omp_nthreads,
        ),
        name='n4',
        n_procs=config.nipype.omp_nthreads,
    )
    apply_bias = pe.Node(
        ImageMath(dimension=3, operation='/', out_file='inu_corrected.nii.gz'),
        name='apply_bias',
    )
    workflow.connect([
        (inputnode, truncate, [('in_file', 'in_file')]),
        (truncate, n4, [('out_file', 'input_image')]),
        (mask_source[0], n4, [(mask_source[1], 'weight_image')]),
        (inputnode, apply_bias, [('in_file', 'in_file')]),
        (n4, apply_bias, [('bias_image', 'secondary_file')]),
        (apply_bias, outputnode, [('out_file', 'out_file')]),
    ])  # fmt:skip
    return workflow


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

    # Some b=0 references are 4D files of one volume, which RegridToZooms cannot smooth
    fixed_3d = pe.Node(niu.Function(function=_as_3d, output_names=['out_file']), name='fixed_3d')
    moving_3d = pe.Node(niu.Function(function=_as_3d, output_names=['out_file']), name='moving_3d')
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
        (inputnode, fixed_3d, [('fixed_image', 'in_file')]),
        (inputnode, moving_3d, [('moving_image', 'in_file')]),
        (fixed_3d, res_fixed, [('out_file', 'in_file')]),
        (moving_3d, res_moving, [('out_file', 'in_file')]),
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
        ``METRIC_MASK_MARGIN_MM`` (default: False, no mask)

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
        dilate_mask.inputs.margin_mm = METRIC_MASK_MARGIN_MM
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
    write_report=True, transform_type='Rigid', anchored=False, name='b0_anat_coreg'
):
    """Build a workflow that registers a reference b0 image to T1 space.

    Calculates the registration between a reference b0 image and T1-space
    using `antsRegistration`, initialized by an ``antsAI`` rotation search
    so that large orientation differences between the dMRI and the
    anatomical are recovered.

    With ``anchored`` (``--force t2w-based-dwiref``), ``ref_b0_brain`` is the
    T2w that DRBUDDI placed on the b=0, and the registration is estimated from
    it. The report still shows the b=0, given on ``report_b0`` in the same
    frame, resampled through that registration: the anchor decides where the
    DWI goes, but what the reader judges is the DWI itself.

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
    anchored : bool, optional
        ``ref_b0_brain`` is a T2w anchor; show ``report_b0`` in the report.
    name : str, optional
        Name of workflow (default: ``b0_anat_coreg``)

    Inputs
    ------
    ref_b0_brain
        Reference image to which DWI series is aligned
        If ``fieldwarp == True``, ``ref_bold_brain`` should be unwarped
    report_b0
        (``anchored`` only) the b=0 shown in the report, in the frame of
        ``ref_b0_brain``
    t1_brain
        Skull-stripped ``t1_preproc``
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
                'report_b0',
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
    transform = 'rigid' if transform_type == 'Rigid' else 'affine'
    ants_version = versioned('*ANTs*', ants.Registration().version)
    moving = (
        'The T2-weighted image that DRBUDDI had registered to the corrected *b*=0 reference'
        if anchored
        else 'The *b*=0 reference'
    )
    workflow.__desc__ = (
        f'\n\n{moving} was coregistered to the anatomical reference with a '
        f'{transform} transform estimated by `antsRegistration` ({ants_version}). The '
        'registration was initialized by a global search over rotations with `antsAI`, so '
        'that large differences in head orientation between the DWI and anatomical scans '
        'were recovered. '
    )
    if anchored:
        workflow.__desc__ += 'The *b*=0 reference followed it into the anatomical reference. '
    workflow.__desc__ += (
        'Before registration the moving image was corrected for intensity nonuniformity with '
        '`N4BiasFieldCorrection` [@n4], and the metric was restricted to its SynthStrip '
        f'brain mask [@synthstrip] grown by {B0_MASK_MARGIN_MM:g} mm. '
    )

    # The moving image as every b=0 registration sees it: N4 and a grown brain mask.
    # Only the moving side is masked: with a mask on the T1w, the coarse levels can
    # leave the b=0 about 1 cm low (#979).
    moving_input_wf = init_registration_input_wf(upright=True, name='moving_input_wf')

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

    workflow.connect([
        # The search sees the b=0 as it came: its result is what turns the head upright
        (inputnode, rotation_search_wf, [
            ('t1_brain', 'inputnode.fixed_image'),
            ('ref_b0_brain', 'inputnode.moving_image'),
        ]),
        (inputnode, moving_input_wf, [
            ('ref_b0_brain', 'inputnode.in_file'),
            ('t1_brain', 'inputnode.upright_reference'),
        ]),
        (rotation_search_wf, moving_input_wf, [
            ('outputnode.initial_transform', 'inputnode.upright_transform'),
        ]),
        (rotation_search_wf, b0_to_anat, [
            ('outputnode.initial_transform', 'initial_moving_transform'),
        ]),
        (inputnode, b0_to_anat, [('t1_brain', 'fixed_image')]),
        (moving_input_wf, b0_to_anat, [
            ('outputnode.out_file', 'moving_image'),
            ('outputnode.metric_mask', 'moving_image_masks'),
        ]),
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
            (inputnode, coreg_rpt, [('t1_brain', 'before')]),
            (sel_wm, coreg_rpt, [('out', 'wm_seg')]),
            (coreg_rpt, outputnode, [('out_report', 'report')]),
        ])  # fmt:skip
        if anchored:
            # ANTs resampled the anchor (a T2w); the reader needs the b=0, moved
            # by the same transform, to judge the DWI's alignment.
            report_b0_to_anat = pe.Node(
                ants.ApplyTransforms(interpolation='LanczosWindowedSinc', float=True),
                name='report_b0_to_anat',
                mem_gb=0.1,
            )
            workflow.connect([
                (inputnode, report_b0_to_anat, [
                    ('report_b0', 'input_image'),
                    ('t1_brain', 'reference_image'),
                ]),
                (b0_to_anat, report_b0_to_anat, [('forward_transforms', 'transforms')]),
                (report_b0_to_anat, coreg_rpt, [('output_image', 'after')]),
            ])  # fmt:skip
        else:
            workflow.connect([(b0_to_anat, coreg_rpt, [('warped_image', 'after')])])

    return workflow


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

    # The b=0 prepared as for the anatomical coregistration
    moving_input_wf = init_registration_input_wf(upright=True, name='moving_input_wf')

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
        # The search sees the b=0 as it came: its result is what turns the head upright
        (inputnode, rotation_search_wf, [
            ('t1_brain', 'inputnode.fixed_image'),
            ('ref_b0_brain', 'inputnode.moving_image'),
        ]),
        (inputnode, moving_input_wf, [
            ('ref_b0_brain', 'inputnode.in_file'),
            ('t1_brain', 'inputnode.upright_reference'),
        ]),
        (rotation_search_wf, moving_input_wf, [
            ('outputnode.initial_transform', 'inputnode.upright_transform'),
        ]),
        (rotation_search_wf, acpc_reg, [
            ('outputnode.initial_transform', 'initial_moving_transform'),
        ]),
        (inputnode, acpc_reg, [
            ('t1_brain', 'fixed_image'),
            # Per stage: the Similarity stage unmasked, the Affine stage masked
            (('t1_seg', _format_masks), 'fixed_image_masks'),
        ]),
        (moving_input_wf, acpc_reg, [
            ('outputnode.out_file', 'moving_image'),
            ('outputnode.metric_mask', 'moving_image_masks'),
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


def _as_3d(in_file):
    """Drop the fourth dimension of a one-volume file; a 3D file is returned as is."""
    from pathlib import Path

    import nibabel as nb

    img = nb.load(in_file)
    if len(img.shape) == 3:
        return in_file
    out_file = str(Path.cwd() / 'image_3d.nii.gz')
    nb.squeeze_image(img).to_filename(out_file)
    return out_file


def _format_masks(mask_file):
    return ['NULL', mask_file]


def _dilate_mask_mm(in_file, margin_mm):
    """Dilate a binary mask by about ``margin_mm`` millimetres on its own grid."""
    from pathlib import Path

    import nibabel as nb
    import numpy as np
    from scipy import ndimage

    img = nb.load(in_file)
    mask = np.asanyarray(img.dataobj) > 0
    if not mask.any():
        # An empty metric mask leaves antsRegistration no samples; fall back to no restriction
        dilated = np.ones(mask.shape, dtype=bool)
    else:
        iterations = max(1, int(np.ceil(margin_mm / min(img.header.get_zooms()[:3]))))
        dilated = ndimage.binary_dilation(mask, iterations=iterations)
    out_file = str(Path.cwd() / 'dilated_mask.nii.gz')
    out = nb.Nifti1Image(dilated.astype('uint8'), img.affine, img.header)
    out.set_data_dtype('uint8')
    out.to_filename(out_file)
    return out_file
