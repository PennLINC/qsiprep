"""Head motion correction.

Head motion correction
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autofunction:: init_dwiref_wf

"""

from collections import defaultdict

import nipype.pipeline.engine as pe
from nipype.interfaces import ants
from nipype.interfaces import utility as niu
from niworkflows.engine.workflows import LiterateWorkflow as Workflow

from ... import config
from ...interfaces import DerivativesDataSink
from ...interfaces.ants import MultivariateTemplateConstruction2
from ...interfaces.images import ExtractWM
from ...interfaces.template_qc import TemplateQC
from ...utils.misc import DWI2ANAT_DOF_TO_TRANSFORM
from .hmc import init_b0_hmc_wf, linear_alignment_workflow
from .registration import init_b0_to_anat_registration_wf, init_registration_input_wf
from .util import _list_squeeze

DEFAULT_MEMORY_MIN_GB = 0.01


def unit_session(unit):
    """Return the session label of a preprocessing unit, or None without sessions."""
    sessions = {record.session for record in unit.dwi_records}
    if len(sessions) != 1:
        # QSIPlan never builds a unit across sessions
        raise ValueError(f'{unit.output_name} spans sessions {sorted(map(str, sessions))}')

    return sessions.pop()


def dwiref_scopes(definition, units, subject_id):
    """Resolve ``--dwiref-definition`` for one subject's preprocessing units.

    Parameters
    ----------
    definition : {'distortion-group', 'session', 'subject'}
        The requested ``--dwiref-definition``.
    units : list of :class:`~qsiplan.adapters.PreprocUnit`
        The subject's preprocessing units.
    subject_id : str
        The subject label, for the log.

    Returns
    -------
    level : {'distortiongroup', 'session', 'subject'}
        The level the dwiref is built at, which is also the ``space-`` value of its
        frame. ``session`` falls back to ``subject`` for data without sessions.
    scopes : dict
        Maps each dwiref's session label (None at the subject level) to the sorted
        output names of the units it is built from. Empty at the distortion-group
        level, where each unit is its own reference.
    """
    if definition == 'distortion-group' or not units:
        return 'distortiongroup', {}

    if definition == 'session':
        sessions = {unit.output_name: unit_session(unit) for unit in units}
        if None not in sessions.values():
            scopes = defaultdict(list)
            for name, session in sessions.items():
                scopes[session].append(name)

            return 'session', {session: sorted(scopes[session]) for session in sorted(scopes)}

        config.loggers.workflow.warning(
            '--dwiref-definition session: sub-%s has DWI data without a session level, '
            'so its dwiref is built at the subject level (space-subject).',
            subject_id,
        )

    return 'subject', {None: sorted(unit.output_name for unit in units)}


def init_dwiref_wf(
    inputs_list,
    t1w_source_file,
    transform='BSplineSyN',
    num_iterations=2,
    anchored=False,
    session=None,
    name='dwiref_wf',
):
    """Create an unbiased dwiref for a subject, or for one of its sessions.

    This aligns the b=0 references from all the scans of a subject (or of the
    session). Can be rigid, affine or nonlinear (BSplineSyN).

    The inputnode has one ``[workflow_name]_b0_template`` input for each input image
    (there is no input called ``inputs_list``), and the outputnode has one
    ``[workflow_name]_transform`` output for each input image, holding the transform
    files to the dwiref.

    With a single input no template is built: that b=0 reference is the dwiref,
    and its transform to the dwiref is an identity affine.

    With ``anchored`` (``--force t2w-based-dwiref``) the inputnode also has one
    ``[workflow_name]_anchor`` input for each input image: the T2w that DRBUDDI
    placed on that run's b=0 (or the b=0 itself where DRBUDDI had no T2w). The
    alignment is estimated from the anchors -- the template's transforms and its
    registration to the anatomical -- but the dwiref, its ACPC copy, the
    template QC and the registration report are made from the b=0 references,
    moved by those transforms. Every image this workflow writes or reports is
    therefore DWI data.

    Parameters
    ----------
    inputs_list : list of str
        List if identifiers for the input b=0 images.
    t1w_source_file : str
        Generalized anatomical image path that accounts for entities in all inputs.
    transform : {'Rigid', 'Affine', 'BSplineSyN'}, optional
        Which transform to ultimately use. If 'BSplineSyN', first 2 iterations of Affine will
        be run.
    num_iterations : int, optional
        Number of template-building iterations. Default: 2.
    anchored : bool, optional
        Estimate the alignment from ``[workflow_name]_anchor`` inputs.
    session : str or None, optional
        The session label of a session-level dwiref (``--dwiref-definition
        session``), or None for a subject-level one. Only changes the methods text.
    name : str, optional
        Name of workflow (default: ``dwiref_wf``)

    Inputs
    ------
    t1w_image

    Outputs
    -------
    dwiref_to_t1w_transform
        Transform from the b0
    """
    omp_nthreads = config.nipype.omp_nthreads
    workflow = Workflow(name=name)
    if session is None:
        scope, level = 'The subject', 'subject'
        runs = 'each DWI run'
    else:
        scope, level = f'Session {session}', 'session'
        runs = f'each DWI run in session {session}'

    workflow.__desc__ = (
        f'\n\nAn unbiased template was constructed from the *b*=0 reference of {runs}. '
    )

    input_names = [name.replace('-', '_') + '_b0_template' for name in inputs_list]
    output_names = [name.replace('-', '_') + '_transform' for name in inputs_list]
    # The images the alignment is estimated from
    anchor_names = (
        [name.replace('-', '_') + '_anchor' for name in inputs_list] if anchored else input_names
    )

    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=input_names
            + (anchor_names if anchored else [])
            + [
                't1_brain',
                't1_preproc',
                't1_mask',
                't1_seg',
                'subjects_dir',
                'subject_id',
                't1_aseg',
                't1_aparc',
                't1_tpms',
                't1_2_mni_forward_transform',
                't1_2_mni_reverse_transform',
            ]
        ),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=output_names
            + [
                'dwiref',
                'dwiref_acpc',
                'dwiref_wm_seg',
                'template_qc_file',
                'template_agreement_map',
                'dwiref_to_t1_affine',
                't1_to_dwiref_affine',
            ]
        ),
        name='outputnode',
    )

    if len(input_names) == 1:
        # One distortion group is its own template: building one would only
        # resample the b=0 (and mvtc2 needs at least two inputs anyway). The
        # level's outputs are still produced so that their presence does not
        # depend on how many groups a subject or session has, as fMRIPrep does
        # for a single-run --bold-coreg-level subject.
        workflow.__desc__ = (
            f'\n\n{scope} had a single DWI distortion group, so its *b*=0 reference was used '
            f'as the {level}-level reference, with an identity transform, and was '
            'coregistered to the anatomical reference. '
        )
        if anchored:
            workflow.__desc__ += (
                'That coregistration was estimated from the T2-weighted image DRBUDDI '
                'had placed on the *b*=0 reference. '
            )
        identity_xfm = pe.Node(
            niu.Function(function=_write_identity_affine, input_names=[]),
            name='identity_xfm',
        )
        workflow.connect([
            (inputnode, outputnode, [(input_names[0], 'dwiref')]),
            (identity_xfm, outputnode, [('out', output_names[0])]),
        ])  # fmt:skip
        estimate_source = (inputnode, anchor_names[0])
        b0_source = (inputnode, input_names[0])
    else:
        estimate_source, b0_source = _init_template_construction(
            workflow,
            inputnode,
            outputnode,
            inputs_list,
            input_names,
            anchor_names,
            output_names,
            transform,
            num_iterations,
            omp_nthreads,
            anchored,
        )
        workflow.__desc__ += (
            'The template was coregistered to the anatomical reference once, and every DWI '
            'run inherited that template-to-anatomical transform. '
        )

    _connect_template_coregistration(
        workflow,
        inputnode,
        outputnode,
        estimate_source,
        b0_source,
        t1w_source_file,
        anchored,
    )

    return workflow


def _write_identity_affine():
    """Write an identity ITK affine, in the binary .mat format antsRegistration writes."""
    import os

    import SimpleITK as sitk

    out_file = os.path.abspath('identity0GenericAffine.mat')
    sitk.WriteTransform(sitk.AffineTransform(3), out_file)
    return out_file


def _init_template_construction(
    workflow,
    inputnode,
    outputnode,
    inputs_list,
    input_names,
    anchor_names,
    output_names,
    transform,
    num_iterations,
    omp_nthreads,
    anchored,
):
    """Build the midpoint template from two or more b=0 references.

    The template is built from ``anchor_names``, which are ``input_names``
    unless ``anchored``. With ``anchored`` a second, b=0 template is made by
    moving each b=0 reference through the transform its anchor received.

    Returns
    -------
    estimate_source, b0_source : tuple of (node, field)
        The template the anatomical registration is estimated from, and the b=0
        template that is written out and shown (the same one unless ``anchored``).
    """
    # Each input is prepared as every b=0 registration's input is: N4 (references from
    # different runs sit differently in the receive field) and a grown brain mask, of which
    # the first input's restricts the metric, as in the anatomical merge.
    workflow.__desc__ += (
        'Each reference was corrected for intensity nonuniformity with '
        '`N4BiasFieldCorrection` [@n4] first, and the registrations were restricted to the '
        'head around the SynthStrip [@synthstrip] brain mask of the first reference. '
    )
    merge_inputs = pe.Node(niu.Merge(len(anchor_names)), name='merge_inputs')
    input_wfs = []
    for input_num, input_name in enumerate(anchor_names):
        input_wf = init_registration_input_wf(name=f'template_input_{input_num:02d}_wf')
        input_wfs.append(input_wf)
        workflow.connect([
            (inputnode, input_wf, [(input_name, 'inputnode.in_file')]),
            (input_wf, merge_inputs, [('outputnode.out_file', f'in{input_num + 1}')]),
        ])  # fmt:skip
    first_mask = (input_wfs[0], 'outputnode.metric_mask')

    rename_inputs = pe.MapNode(
        niu.Rename(keep_ext=True),
        iterfield=['in_file', 'format_string'],
        name='rename_inputs',
    )
    rename_inputs.inputs.format_string = anchor_names
    rename_inputs.synchronize = True
    workflow.connect([(merge_inputs, rename_inputs, [('out', 'in_file')])])

    split_outputs = pe.Node(
        niu.Split(splits=[1] * len(input_names), squeeze=True),
        name='split_outputs',
    )
    for output_num, output_name in enumerate(output_names):
        workflow.connect([(split_outputs, outputnode, [(f'out{output_num + 1}', output_name)])])

    # antsMultivariateTemplateConstruction2 only offers BSplineSyN/SyN/Affine, so
    # linear-only templates are built with init_b0_hmc_wf instead. That also lets
    # Rigid be offered at all -- it is not in the mvtc2 enum.
    # aMTC2's Affine option produces equivalent results to init_b0_hmc_wf, but is slower,
    # so we just use init_b0_hmc_wf for Affine.
    linear_only = transform in ('Rigid', 'Affine')
    if linear_only:
        workflow.__desc__ += (
            f'The references were aligned to the evolving template over {num_iterations} '
            f'iterations of {transform.lower()} registrations, the first of which '
            'registered each reference to the first and averaged them after resampling '
            'each once to their mean position. '
        )

        # initialize_com because sessions can differ by centimetres of table
        # position, which the shoreline settings' two resolution levels and
        # absent initialization will not recover from.
        linear_template_wf = init_b0_hmc_wf(
            align_to='iterative',
            transform=transform,
            num_iters=max(int(num_iterations), 2),
            initialize_com=True,
            boilerplate=False,
            settings='unbiased_template',
            use_masks=True,
            name='dwiref_linear_template',
        )
        workflow.connect([
            (rename_inputs, linear_template_wf, [('out_file', 'inputnode.b0_images')]),
            (first_mask[0], linear_template_wf, [(first_mask[1], 'inputnode.template_mask')]),
            (linear_template_wf, split_outputs, [
                (('outputnode.forward_transforms', _list_squeeze), 'inlist'),
            ]),
        ])  # fmt:skip

        estimate_source = (linear_template_wf, 'outputnode.final_template')
        transforms_source = (linear_template_wf, ('outputnode.forward_transforms', _list_squeeze))
        aligned_source = (linear_template_wf, 'outputnode.aligned_images')
    else:
        workflow.__desc__ += (
            'The references were aligned to the template with '
            f'`antsMultivariateTemplateConstruction2.sh` using {transform} transforms, '
            'starting from a template made by rigidly registering each reference to the '
            'first and averaging them after resampling each once to their mean position. '
        )
        seed_template_wf = linear_alignment_workflow(
            omp_nthreads=omp_nthreads,
            use_masks=True,
            initialize_com=True,
            settings='unbiased_template',
            seed_from_first=True,
        )
        runtime_opts = {'num_cores': 1, 'parallel_control': 0}
        if omp_nthreads > 1:
            runtime_opts = {'num_cores': omp_nthreads, 'parallel_control': 2}

        ants_mvtc2 = pe.Node(
            MultivariateTemplateConstruction2(
                dimension=3,
                iteration_limit=num_iterations,
                transform=transform,
                # The inputs are already corrected (above), as on the linear path
                n4_bias_correct=False,
                **runtime_opts,
            ),
            name='ants_mvtc2',
            n_procs=omp_nthreads,
        )
        workflow.connect([
            (rename_inputs, seed_template_wf, [('out_file', 'inputnode.image_paths')]),
            (first_mask[0], seed_template_wf, [(first_mask[1], 'inputnode.template_mask')]),
            (seed_template_wf, ants_mvtc2, [('outputnode.updated_template', 'initial_template')]),
            (rename_inputs, ants_mvtc2, [('out_file', 'input_images')]),
            (ants_mvtc2, split_outputs, [('forward_transforms', 'inlist')]),
        ])  # fmt:skip

        estimate_source = (ants_mvtc2, 'templates')
        # Stored as [affine, warp]; ANTs wants the warp listed first
        transforms_source = (ants_mvtc2, ('forward_transforms', _pairs_in_ants_order))
        aligned_source = None

    if anchored:
        b0_source, aligned_source = _init_anchored_b0_template(
            workflow, inputnode, input_names, estimate_source, transforms_source
        )
        workflow.__desc__ += (
            'The template and the transforms were estimated from the T2-weighted images '
            'DRBUDDI had placed on each *b*=0 reference; the *b*=0 template was the mean '
            'of the *b*=0 references moved by those transforms. '
        )
    else:
        b0_source = estimate_source

    workflow.connect([(b0_source[0], outputnode, [(b0_source[1], 'dwiref')])])

    if linear_only:
        # Per-input agreement with the template, linear-only: mvtc2 does not
        # expose the per-input aligned images TemplateQC needs, and its
        # transforms are not single affines.
        template_qc = pe.Node(TemplateQC(labels=list(inputs_list)), name='template_qc')
        workflow.connect([
            (b0_source[0], template_qc, [(b0_source[1], 'template')]),
            (aligned_source[0], template_qc, [(aligned_source[1], 'aligned_images')]),
            (transforms_source[0], template_qc, [(transforms_source[1], 'transforms')]),
            (template_qc, outputnode, [
                ('out_file', 'template_qc_file'),
                ('agreement_map', 'template_agreement_map'),
            ]),
        ])  # fmt:skip

    return estimate_source, b0_source


def _pairs_in_ants_order(pairs):
    """Turn mvtc2's ``[affine, warp]`` pairs into antsApplyTransforms order.

    The pairs are stored by meaning (the resampling interfaces build their own
    stacks, ``[coreg, warp, affine]``); ``antsApplyTransforms`` applies the last
    transform listed first, so the warp has to come before the affine.
    """
    return [list(pair)[::-1] for pair in pairs]


def _init_anchored_b0_template(workflow, inputnode, input_names, anchor_template, transforms):
    """Move each b=0 reference through its anchor's transform and average them.

    Each run's anchor is on its b=0's frame, so the transform that took the
    anchor into the template takes the b=0 there too.

    Returns the (node, field) of the b=0 template and of the moved b=0s.
    """
    merge_b0s = pe.Node(niu.Merge(len(input_names)), name='merge_b0_refs')
    for input_num, input_name in enumerate(input_names):
        workflow.connect([(inputnode, merge_b0s, [(input_name, f'in{input_num + 1}')])])

    b0s_to_template = pe.MapNode(
        ants.ApplyTransforms(interpolation='LanczosWindowedSinc', float=True),
        iterfield=['input_image', 'transforms'],
        name='b0_refs_to_template',
    )
    # Normalized like the templates built from b=0s (init_b0_hmc_wf, mvtc2)
    b0_template = pe.Node(
        ants.AverageImages(normalize=True, dimension=3), name='b0_template_from_anchors'
    )
    workflow.connect([
        (merge_b0s, b0s_to_template, [('out', 'input_image')]),
        (anchor_template[0], b0s_to_template, [(anchor_template[1], 'reference_image')]),
        (transforms[0], b0s_to_template, [(transforms[1], 'transforms')]),
        (b0s_to_template, b0_template, [('output_image', 'images')]),
    ])  # fmt:skip
    return (b0_template, 'output_average_image'), (b0s_to_template, 'output_image')


def _connect_template_coregistration(
    workflow, inputnode, outputnode, estimate_source, b0_source, t1w_source_file, anchored
):
    """Register the template to the anatomical once and derive its ACPC products.

    The registration is estimated from ``estimate_source``; what is written and
    shown is ``b0_source``, which is on the same grid and frame (the same image
    unless ``anchored``).
    """
    # calculate dwi registration to T1w
    b0_coreg_wf = init_b0_to_anat_registration_wf(
        write_report=True,
        transform_type=DWI2ANAT_DOF_TO_TRANSFORM[config.workflow.dwi2anat_dof],
        anchored=anchored,
    )
    workflow.connect([
        (inputnode, b0_coreg_wf, [
            ('t1_brain', 'inputnode.t1_brain'),
            ('subjects_dir', 'inputnode.subjects_dir'),
            ('t1_seg', 'inputnode.t1_seg'),
            ('subject_id', 'inputnode.subject_id'),
        ]),
        (estimate_source[0], b0_coreg_wf, [(estimate_source[1], 'inputnode.ref_b0_brain')]),
        (b0_coreg_wf, outputnode, [
            ('outputnode.itk_b0_to_t1', 'dwiref_to_t1_affine'),
            ('outputnode.itk_t1_to_b0', 't1_to_dwiref_affine'),
        ]),
    ])  # fmt:skip
    if anchored:
        workflow.connect([(b0_source[0], b0_coreg_wf, [(b0_source[1], 'inputnode.report_b0')])])

    ds_report_imtcoreg = pe.Node(
        DerivativesDataSink(
            datatype='figures',
            desc='dwirefcoreg',
            source_file=t1w_source_file,
        ),
        name='ds_report_imtcoreg',
        run_without_submitting=True,
        mem_gb=DEFAULT_MEMORY_MIN_GB,
    )
    workflow.connect([(b0_coreg_wf, ds_report_imtcoreg, [('outputnode.report', 'in_file')])])

    # The template lives in its own midpoint space, not ACPC: anything written
    # out has to go through the coregistration b0_coreg_wf computes, or it would
    # be mislabelled if tagged space-ACPC.
    template_to_acpc = pe.Node(
        ants.ApplyTransforms(interpolation='LanczosWindowedSinc', float=True),
        name='template_to_acpc',
    )
    workflow.connect([
        (inputnode, template_to_acpc, [('t1_brain', 'reference_image')]),
        (b0_coreg_wf, template_to_acpc, [('outputnode.itk_b0_to_t1', 'transforms')]),
        (template_to_acpc, outputnode, [('output_image', 'dwiref_acpc')]),
        (b0_source[0], template_to_acpc, [(b0_source[1], 'input_image')]),
    ])  # fmt:skip

    # White matter contours for the registration reportlet: invert the
    # template->anat affine to carry the anatomical segmentation into template
    # space. itk_b0_to_t1 is an affine regardless of the dwiref construction
    # type, so the exact inversion stays valid for Rigid/Affine/SyN alike.
    seg_to_template = pe.Node(
        ants.ApplyTransforms(
            dimension=3,
            float=True,
            interpolation='MultiLabel',
            invert_transform_flags=[True],
        ),
        name='seg_to_template',
    )
    workflow.connect([
        (inputnode, seg_to_template, [('t1_seg', 'input_image')]),
        (b0_coreg_wf, seg_to_template, [('outputnode.itk_b0_to_t1', 'transforms')]),
        (b0_source[0], seg_to_template, [(b0_source[1], 'reference_image')]),
    ])  # fmt:skip

    template_wm = pe.Node(ExtractWM(), name='template_wm')
    workflow.connect([
        (seg_to_template, template_wm, [('output_image', 'in_seg')]),
        (template_wm, outputnode, [('out', 'dwiref_wm_seg')]),
    ])  # fmt:skip
