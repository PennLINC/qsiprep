"""Orchestrating the dwi-preprocessing workflow.

Orchestrating the dwi-preprocessing workflow
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autofunction:: init_qsiprep_hmcsdc_wf

"""

from nipype.interfaces import ants
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe
from niworkflows.engine.workflows import LiterateWorkflow as Workflow

from ... import config
from ...interfaces.gradients import CombineMotions, GradientRotation, SliceQC
from ...interfaces.images import SplitDWIsBvals, TSplit
from ...utils.gpu import gpu_enabled
from ..fieldmap.base import SDC_ANAT_CONNECTIONS, init_gre_seed_wf, init_sdc_wf
from ..fieldmap.drbuddi import init_drbuddi_wf, seeds_from_gre
from ..fieldmap.synb0 import connect_post_hmc_synb0_topup
from .gradwarp import (
    connect_gradwarp_sdc_reference,
    connect_gradwarp_sdc_volumes,
    resolve_gradwarp_plan,
)

# dwi workflows
from .hmc import init_dwi_hmc_wf


def init_qsiprep_hmcsdc_wf(
    unit,
    source_file,
    t2w_sdc,
):
    """Build a workflow that runs qsiprep's head motion and distortion correction.

    This workflow controls the head motion correction and susceptibility distortion
    correction parts of the qsiprep workflow. These parts have been combined because they're
    also combined in the eddy pipeline.

    .. workflow::
        :graph2use: orig
        :simple_form: yes

        from qsiprep.workflows.dwi.hmc_sdc import init_qsiprep_hmcsdc_wf
        from qsiprep.tests.preproc_factory import make_preproc_unit
        wf = init_qsiprep_hmcsdc_wf(
            make_preproc_unit(['/data/sub-1/dwi/sub-1_dwi.nii.gz']),
            source_file='/data/sub-1/dwi/sub-1_dwi.nii.gz',
            t2w_sdc=False,
        )
    """
    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'dwi_file',
                'bvec_file',
                'bval_file',
                'json_file',
                'rpe_b0',
                't2w_unfatsat',
                'original_files',
                'rpe_b0_info',
                'hmc_optimization_data',
                't1_preproc',
                't1_brain',
                't1_2_mni_reverse_transform',
                't1_mask',
                't1_seg',
                'dwi_sampling_grid',
                't2_brain',
                'gradwarp_field',
                'to_template_affine_transform',
                'acpc_inv_transform',
            ]
        ),
        name='inputnode',
    )

    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'b0_template',
                'dwiref_anchor',
                'b0_template_mask',
                'pre_sdc_template',
                'hmc_optimization_data',
                'sdc_method',
                'slice_quality',
                'motion_params',
                'ec_file',
                'cnr_map',
                'bvec_files_to_transform',
                'dwi_files_to_transform',
                'b0_indices',
                'bval_files',
                'to_dwi_ref_affines',
                'to_dwi_ref_warps',
                'sdc_scaling_images',
                # From SDC
                'fieldmap_type',
                'b0_up_image',
                'b0_up_corrected_image',
                'b0_down_image',
                'b0_down_corrected_image',
                'up_fa_image',
                'up_fa_corrected_image',
                'down_fa_image',
                'down_fa_corrected_image',
                't2w_image',
                # Will not be defined
                'fieldmap_hz',
                # Only defined when a GRE fieldmap was used
                'fieldmap_motion',
            ],
        ),
        name='outputnode',
    )

    workflow = Workflow(name='qsiprep_hmcsdc_wf')

    # Whether a spatial gradwarp field exists for this unit. It gates two
    # things: gradwarp-correcting SDC estimation inputs (see the note above
    # connect_gradwarp_sdc_volumes in gradwarp.py) and gradwarp-correcting the
    # b=0 that coregistration is estimated from (see the note above
    # connect_gradwarp_coreg_reference).
    #
    # No TOPUP carve-out applies here: every SDC warp this backend produces is
    # carried out in to_dwi_ref_warps and applied downstream of gradwarp.
    gradwarp_plan = resolve_gradwarp_plan(unit)
    has_gradwarp = gradwarp_plan is not None and gradwarp_plan.warp_dim is not None

    # Split the input data into single volumes, put bvecs in LPS+ world reference frame
    split_dwis = pe.Node(TSplit(digits=4, out_name='vol'), name='split_dwis')
    split_bvals = pe.Node(
        SplitDWIsBvals(b0_threshold=config.workflow.b0_threshold, deoblique_bvecs=True),
        name='split_bvals',
    )

    # Motion correct the data
    dwi_hmc_wf = init_dwi_hmc_wf(
        source_file=source_file,
        num_model_iterations=config.workflow.shoreline_iters,
    )

    # Impute slice data if requested
    slice_qc = pe.Node(SliceQC(), name='slice_qc')

    # Compute distance travelled to the template
    summarize_motion = pe.Node(CombineMotions(), name='summarize_motion')

    workflow.connect([
        (inputnode, split_dwis, [('dwi_file', 'in_file')]),
        (inputnode, split_bvals, [
            ('bval_file', 'bval_file'),
            ('bvec_file', 'bvec_file'),
        ]),
        (split_dwis, split_bvals, [('out_files', 'split_files')]),
        (split_bvals, dwi_hmc_wf, [
            ('bval_files', 'inputnode.bvals'),
            ('bvec_files', 'inputnode.bvecs'),
            ('b0_images', 'inputnode.b0_images'),
            ('b0_indices', 'inputnode.b0_indices'),
        ]),
        (split_dwis, dwi_hmc_wf, [('out_files', 'inputnode.dwi_files')]),
        (inputnode, dwi_hmc_wf, [
            ('t1_brain', 'inputnode.t1_brain'),
            ('t1_mask', 'inputnode.t1_mask'),
            ('t1_seg', 'inputnode.t1_seg'),
            ('original_files', 'inputnode.original_files'),
        ]),
        (split_dwis, slice_qc, [('out_files', 'uncorrected_dwi_files')]),
        (dwi_hmc_wf, outputnode, [
            ('outputnode.final_template', 'pre_sdc_template'),
            (('outputnode.forward_transforms', _list_squeeze), 'to_dwi_ref_affines'),
            ('outputnode.optimization_data', 'hmc_optimization_data'),
            ('outputnode.cnr_image', 'cnr_map'),
            ('outputnode.final_template_mask', 'b0_template_mask'),
        ]),
        (dwi_hmc_wf, summarize_motion, [
            ('outputnode.final_template', 'ref_file'),
            (('outputnode.forward_transforms', _list_squeeze), 'transform_files'),
        ]),
        (dwi_hmc_wf, slice_qc, [
            ('outputnode.noise_free_dwis', 'ideal_image_files'),
            ('outputnode.final_template_mask', 'mask_image'),
        ]),
        (summarize_motion, outputnode, [('spm_motion_file', 'motion_params')]),
        (split_bvals, outputnode, [
            ('bvec_files', 'bvec_files_to_transform'),
            ('bval_files', 'bval_files'),
            ('b0_indices', 'b0_indices'),
        ]),
        (slice_qc, outputnode, [
            ('slice_stats', 'slice_quality'),
            ('imputed_images', 'dwi_files_to_transform'),
        ]),
    ])  # fmt:skip

    if unit.is_pepolar:
        # No TOPUP-in-eddy carve-out for this backend (see the note above
        # has_gradwarp): every SDC warp SHORELine produces, including
        # DRBUDDI's, is carried as to_dwi_ref_warps and reaches
        # ComposeJacobianWeights externally (recorded by
        # jacobian_provenance.jacobian_provenance_for, not here).
        gre_seed = seeds_from_gre(unit)
        drbuddi_wf = init_drbuddi_wf(
            unit=unit,
            t2w_sdc=t2w_sdc,
            use_cuda=gpu_enabled('drbuddi'),
            initialize_from_field=gre_seed,
        )

        # apply the head motion correction transforms
        apply_hmc_transforms = pe.MapNode(
            ants.ApplyTransforms(
                dimension=3,
                interpolation=('LanczosWindowedSinc' if not config.execution.sloppy else 'Linear'),
            ),
            iterfield=['input_image', 'reference_image', 'transforms'],
            name='uncorrect_model_images',
        )
        rotate_gradients = pe.Node(GradientRotation(), name='rotate_gradients')
        workflow.connect([
            (dwi_hmc_wf, apply_hmc_transforms, [('outputnode.forward_transforms', 'transforms')]),
            (dwi_hmc_wf, rotate_gradients, [
                (('outputnode.forward_transforms', _list_squeeze), 'affine_transforms'),
            ]),
            (split_dwis, apply_hmc_transforms, [
                ('out_files', 'input_image'),
                ('out_files', 'reference_image'),
            ]),
            (split_bvals, rotate_gradients, [
                ('bvec_files', 'bvec_files'),
                ('bval_files', 'bval_files'),
            ]),
            (rotate_gradients, drbuddi_wf, [
                ('bvals', 'inputnode.bval_files'),
                ('bvecs', 'inputnode.bvec_files'),
            ]),
            (inputnode, drbuddi_wf, [
                ('t1_brain', 'inputnode.t1_brain'),
                ('t2w_unfatsat', 'inputnode.t2w_unfatsat'),
                ('original_files', 'inputnode.original_files'),
            ]),
            (dwi_hmc_wf, drbuddi_wf, [('outputnode.final_template', 'inputnode.b0_ref')]),
            (drbuddi_wf, outputnode, [
                ('outputnode.sdc_warps', 'to_dwi_ref_warps'),
                ('outputnode.sdc_scaling_images', 'sdc_scaling_images'),
                ('outputnode.method', 'sdc_method'),
                ('outputnode.fieldmap_type', 'fieldmap_type'),
                ('outputnode.b0_up_image', 'b0_up_image'),
                ('outputnode.b0_up_corrected_image', 'b0_up_corrected_image'),
                ('outputnode.b0_down_image', 'b0_down_image'),
                ('outputnode.b0_down_corrected_image', 'b0_down_corrected_image'),
                ('outputnode.up_fa_image', 'up_fa_image'),
                ('outputnode.up_fa_corrected_image', 'up_fa_corrected_image'),
                ('outputnode.down_fa_image', 'down_fa_image'),
                ('outputnode.down_fa_corrected_image', 'down_fa_corrected_image'),
                ('outputnode.t2w_image', 't2w_image'),
                ('outputnode.b0_ref', 'b0_template'),
                ('outputnode.dwiref_anchor', 'dwiref_anchor'),
            ]),
        ])  # fmt:skip

        if has_gradwarp:
            connect_gradwarp_sdc_volumes(
                workflow, inputnode, apply_hmc_transforms, 'output_image', drbuddi_wf
            )
        else:
            workflow.connect([
                (apply_hmc_transforms, drbuddi_wf, [('output_image', 'inputnode.dwi_files')]),
            ])  # fmt:skip
        if gre_seed:
            gre_seed_wf = init_gre_seed_wf(unit, has_gradwarp, source_file, use='drbuddi')
            workflow.connect([
                (dwi_hmc_wf, gre_seed_wf, [
                    ('outputnode.final_template', 'inputnode.b0_template'),
                ]),
                (inputnode, gre_seed_wf, [
                    ('t1_brain', 'inputnode.t1_brain'),
                    ('t1_2_mni_reverse_transform', 'inputnode.t1_2_mni_reverse_transform'),
                    ('gradwarp_field', 'inputnode.gradwarp_field'),
                ]),
                (gre_seed_wf, drbuddi_wf, [('outputnode.out_warp', 'inputnode.initial_field')]),
                (gre_seed_wf, outputnode, [('outputnode.fieldmap_motion', 'fieldmap_motion')]),
            ])  # fmt:skip

        return workflow

    if unit.run.stage_with('topup') is not None:
        # SynB0 + TOPUP after SHORELine: the synthetic b=0 is generated from the
        # motion-corrected template TOPUP corrects. Its warp reaches
        # ComposeJacobianWeights externally, like the other SHORELine SDC warps.
        synb0_topup_wf = connect_post_hmc_synb0_topup(
            workflow,
            unit,
            inputnode,
            (dwi_hmc_wf, 'outputnode.final_template'),
            source_file,
            has_gradwarp,
        )
        outputnode.inputs.sdc_method = 'TOPUP (SynB0)'
        workflow.connect([
            (synb0_topup_wf, outputnode, [
                ('outputnode.b0_corrected', 'b0_template'),
                ('outputnode.out_warp', 'to_dwi_ref_warps'),
            ]),
        ])  # fmt:skip
        return workflow

    if unit.method is None:
        config.loggers.workflow.warning(
            'SDC: no fieldmaps found or they were ignored (%s).', source_file
        )
    else:
        config.loggers.workflow.log(
            25,
            'SDC: fieldmap estimation of type "%s" intended for %s found.',
            unit.method,
            source_file,
        )
        # init_sdc_wf's out_warp reaches ComposeJacobianWeights externally
        # (see the has_gradwarp note above: no TOPUP-in-eddy carve-out here).
        # Recorded by jacobian_provenance.jacobian_provenance_for, not here.

    # Perform SDC if possible. This will pass-through if no sdc is to be done
    b0_sdc_wf = init_sdc_wf(unit, gradwarp=has_gradwarp, source_file=source_file)

    # init_sdc_wf builds a pure pass-through ('sdc_bypass_wf') when there is no
    # fieldmap, forwarding b0_ref straight to outputnode.b0_template -- the
    # DWI/T1w coregistration reference. There is no field to estimate on a
    # bypass, but that reference still has to be gradwarp-corrected, so the same
    # connection serves both rules and the bypass is no longer excluded.
    if has_gradwarp:
        connect_gradwarp_sdc_reference(
            workflow,
            inputnode,
            dwi_hmc_wf,
            (
                'outputnode.final_template',
                'outputnode.final_template_brain',
                'outputnode.final_template_mask',
            ),
            b0_sdc_wf,
        )
    else:
        workflow.connect([
            (dwi_hmc_wf, b0_sdc_wf, [
                ('outputnode.final_template', 'inputnode.b0_ref'),
                ('outputnode.final_template_brain', 'inputnode.b0_ref_brain'),
                ('outputnode.final_template_mask', 'inputnode.b0_mask'),
            ]),
        ])  # fmt:skip

    workflow.connect([
        (inputnode, b0_sdc_wf, SDC_ANAT_CONNECTIONS),
        (b0_sdc_wf, outputnode, [
            ('outputnode.method', 'sdc_method'),
            ('outputnode.b0_ref', 'b0_template'),
            ('outputnode.out_warp', 'to_dwi_ref_warps'),
            ('outputnode.fieldmap_motion', 'fieldmap_motion'),
        ]),
    ])  # fmt:skip

    return workflow


def _get_first(in_list):
    return in_list[0]


def _list_squeeze(in_list):
    from collections.abc import Iterable
    from pathlib import Path

    def flatten(items):
        """Yield items from any nested iterable.

        See
        Beazley, D. and B. Jones. Recipe 4.14, Python Cookbook 3rd Ed.,
        O'Reilly Media Inc. Sebastopol, CA: 2013..
        https://stackoverflow.com/questions/952914/how-do-i-make-a-flat-list-out-of-a-list-of-lists
        """
        for x in items:
            if isinstance(x, Iterable) and not isinstance(x, str | bytes | Path):
                for sub_x in flatten(x):
                    yield sub_x
            else:
                yield x

    return list(flatten(in_list))
