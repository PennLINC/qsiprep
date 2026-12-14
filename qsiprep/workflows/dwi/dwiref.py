"""Head motion correction.

Head motion correction
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autofunction:: init_dwiref_wf

"""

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
from .registration import init_b0_to_anat_registration_wf
from .util import _list_squeeze

DEFAULT_MEMORY_MIN_GB = 0.01


def init_dwiref_wf(
    inputs_list,
    t1w_source_file,
    transform='BSplineSyN',
    num_iterations=2,
    do_biascorr=True,
    name='dwiref_wf',
):
    """Create an unbiased dwiref for a subject.

    This aligns the b=0 references
    from all the scans of a subject. Can be rigid, affine or nonlinear (BSplineSyN).

    The inputnode has one ``[workflow_name]_b0_template`` input for each input image
    (there is no input called ``inputs_list``), and the outputnode has one
    ``[workflow_name]_transform`` output for each input image, holding the transform
    files to the dwiref.

    With a single input no template is built: that b=0 reference is the dwiref,
    and its transform to the dwiref is an identity affine.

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
    do_biascorr : bool, optional
        N4-correct the dwiref before it is registered to the anatomical.
        Default: True.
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
    workflow.__desc__ = (
        '\n\nAn unbiased template was constructed from the *b*=0 reference of each DWI run. '
    )

    input_names = [name.replace('-', '_') + '_b0_template' for name in inputs_list]
    output_names = [name.replace('-', '_') + '_transform' for name in inputs_list]

    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=input_names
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
        # subject-level outputs are still produced so that their presence does
        # not depend on how many groups a subject has, as fMRIPrep does for a
        # single-run --bold-coreg-level subject.
        workflow.__desc__ = (
            '\n\nThe subject had a single DWI distortion group, so its *b*=0 reference was used '
            'as the subject-level reference, with an identity transform, and was '
            'coregistered to the anatomical reference. '
        )
        identity_xfm = pe.Node(
            niu.Function(function=_write_identity_affine, input_names=[]),
            name='identity_xfm',
        )
        workflow.connect([
            (inputnode, outputnode, [(input_names[0], 'dwiref')]),
            (identity_xfm, outputnode, [('out', output_names[0])]),
        ])  # fmt:skip
        template_node, template_field = inputnode, input_names[0]
    else:
        template_node, template_field = _init_template_construction(
            workflow,
            inputnode,
            outputnode,
            inputs_list,
            input_names,
            output_names,
            transform,
            num_iterations,
            omp_nthreads,
        )
        workflow.__desc__ += (
            'The template was coregistered to the anatomical reference once, and every DWI '
            'run inherited that template-to-anatomical transform. '
        )

    _connect_template_coregistration(
        workflow,
        inputnode,
        outputnode,
        template_node,
        template_field,
        t1w_source_file,
        do_biascorr,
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
    output_names,
    transform,
    num_iterations,
    omp_nthreads,
):
    """Build the midpoint template from two or more b=0 references.

    Returns the node and field that hold the template.
    """
    merge_inputs = pe.Node(niu.Merge(len(input_names)), name='merge_inputs')
    for input_num, input_name in enumerate(input_names):
        workflow.connect([(inputnode, merge_inputs, [(input_name, f'in{input_num + 1}')])])

    rename_inputs = pe.MapNode(
        niu.Rename(keep_ext=True),
        iterfield=['in_file', 'format_string'],
        name='rename_inputs',
    )
    rename_inputs.inputs.format_string = input_names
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
            name='dwiref_linear_template',
        )
        workflow.connect([
            (rename_inputs, linear_template_wf, [('out_file', 'inputnode.b0_images')]),
            (linear_template_wf, split_outputs, [
                (('outputnode.forward_transforms', _list_squeeze), 'inlist'),
            ]),
            (linear_template_wf, outputnode, [
                ('outputnode.final_template', 'dwiref'),
            ]),
        ])  # fmt:skip

        # Per-input agreement with the template, linear-only: mvtc2 does not
        # expose the per-input aligned images TemplateQC needs.
        template_qc = pe.Node(TemplateQC(labels=list(inputs_list)), name='template_qc')
        workflow.connect([
            (linear_template_wf, template_qc, [
                ('outputnode.final_template', 'template'),
                ('outputnode.aligned_images', 'aligned_images'),
                (('outputnode.forward_transforms', _list_squeeze), 'transforms'),
            ]),
            (template_qc, outputnode, [
                ('out_file', 'template_qc_file'),
                ('agreement_map', 'template_agreement_map'),
            ]),
        ])  # fmt:skip

        template_node, template_field = linear_template_wf, 'outputnode.final_template'
    else:
        workflow.__desc__ += (
            'The references were aligned to the template with '
            f'`antsMultivariateTemplateConstruction2.sh` using {transform} transforms, '
            'starting from a template made by rigidly registering each reference to the '
            'first and averaging them after resampling each once to their mean position. '
        )
        seed_template_wf = linear_alignment_workflow(
            omp_nthreads=omp_nthreads,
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
                **runtime_opts,
            ),
            name='ants_mvtc2',
            n_procs=omp_nthreads,
        )
        workflow.connect([
            (rename_inputs, seed_template_wf, [('out_file', 'inputnode.image_paths')]),
            (seed_template_wf, ants_mvtc2, [('outputnode.updated_template', 'initial_template')]),
            (rename_inputs, ants_mvtc2, [('out_file', 'input_images')]),
            (ants_mvtc2, split_outputs, [('forward_transforms', 'inlist')]),
            (ants_mvtc2, outputnode, [('templates', 'dwiref')]),
        ])  # fmt:skip

        template_node, template_field = ants_mvtc2, 'templates'

    return template_node, template_field


def _connect_template_coregistration(
    workflow, inputnode, outputnode, template_node, template_field, t1w_source_file, do_biascorr
):
    """Register the template to the anatomical once and derive its ACPC products."""
    # calculate dwi registration to T1w
    b0_coreg_wf = init_b0_to_anat_registration_wf(
        write_report=True,
        transform_type=DWI2ANAT_DOF_TO_TRANSFORM[config.workflow.dwi2anat_dof],
        do_biascorr=do_biascorr,
    )
    workflow.connect([
        (inputnode, b0_coreg_wf, [
            ('t1_preproc', 'inputnode.t1_preproc'),
            ('t1_mask', 'inputnode.t1_mask'),
            ('subjects_dir', 'inputnode.subjects_dir'),
            ('t1_seg', 'inputnode.t1_seg'),
            ('subject_id', 'inputnode.subject_id'),
        ]),
        (template_node, b0_coreg_wf, [(template_field, 'inputnode.ref_b0_brain')]),
        (b0_coreg_wf, outputnode, [
            ('outputnode.itk_b0_to_t1', 'dwiref_to_t1_affine'),
            ('outputnode.itk_t1_to_b0', 't1_to_dwiref_affine'),
        ]),
    ])  # fmt:skip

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
        (template_node, template_to_acpc, [(template_field, 'input_image')]),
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
        (template_node, seg_to_template, [(template_field, 'reference_image')]),
    ])  # fmt:skip

    template_wm = pe.Node(ExtractWM(), name='template_wm')
    workflow.connect([
        (seg_to_template, template_wm, [('output_image', 'in_seg')]),
        (template_wm, outputnode, [('out', 'dwiref_wm_seg')]),
    ])  # fmt:skip
