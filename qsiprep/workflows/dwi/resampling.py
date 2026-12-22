# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
"""Resampling workflows.

Resampling workflows
++++++++++++++++++++

.. autofunction:: init_dwi_trans_wf

"""

from nipype.interfaces import ants
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe
from niworkflows.engine.workflows import LiterateWorkflow as Workflow

from ... import config
from ...interfaces.ants import GetImageType
from ...interfaces.fmap import ApplyJacobianWeights
from ...interfaces.gradients import (  # LocalGradientRotation,
    ComposeSDCWarp,
    ComposeTransforms,
    ExtractB0s,
    GradientRotation,
)
from ...interfaces.images import ChooseInterpolator
from .qc import init_modelfree_qc_wf
from .util import init_dwi_reference_wf

DEFAULT_MEMORY_MIN_GB = 0.01
#: The ComposeTransforms stages ApplyJacobianWeights transports the weights through.
_TRANSPORT_STAGES = ('to b=0 affine', 'to b=0 warp', 'b=0 to T1w')


def init_dwi_trans_wf(
    source_file,
    mem_gb,
    resolution,
    template='ACPC',
    name='dwi_trans_wf',
    use_compression=True,
    write_local_bvecs=False,
    concatenate=True,
    doing_topup=False,
    sdc_warp_source=None,
    sdc_pe_dir=None,
    sdc_readout_time=None,
    drop_stages=(),
):
    """Build a workflow that resamples dwi images to the output grid in a single shot.

    This workflow samples dwi images to the ``output_grid`` in a "single shot"
    from the original DWI series.

    .. workflow::
        :graph2use: colored
        :simple_form: yes

        from qsiprep.workflows.dwi.resampling import init_dwi_trans_wf
        wf = init_dwi_trans_wf(source_file='sub-1_dwi.nii.gz',
                               template='MNI152NLin2009cAsym',
                               resolution=Resolution(kind='mm', label='1p2mm',
                                                      zooms=(1.2, 1.2, 1.2)),
                               mem_gb=3,
                               omp_nthreads=1)

    Parameters
    ----------
    source_file : str
        Source DWI file used to name the resampled b=0 reference reports.
    mem_gb : float
        Size of DWI file in GB
    resolution : :class:`~qsiprep.utils.spaces.Resolution`
        The requested output resolution, used to describe the output voxel size
    template : str, optional
        The output space, for the methods text: ``'ACPC'``, or a phrase naming the
        space (``'the space of the anatomical reference'``).
    name : str, optional
        Name of workflow (default: ``dwi_trans_wf``)
    use_compression : bool, optional
        Save registered DWI series as ``.nii.gz``
    write_local_bvecs : bool, optional
        if true, local bvec niftis are written
    concatenate : bool, optional
        Whether to merge the resampled volumes into a single 4D series (and
        compute the resampled b=0 reference and QC). If False, the list of
        resampled volumes is sent to ``outputnode.dwi_resampled``.
    doing_topup : bool, optional
        Whether TOPUP was used, in which case ``inputnode.fieldmap_hz`` is
        resampled to the output grid.
    sdc_warp_source : str or None, optional
        Where the SDC displacement field written on the output grid comes from:
        ``'fieldwarp'``, ``'topup'``, ``'gre_in_eddy'`` or ``'topup+drbuddi'``
        (see :func:`~qsiprep.utils.sdc.sdc_warp_source`). If None, no SDC
        displacement field is written.
    sdc_pe_dir : str or None, optional
        Phase-encoding direction used to rebuild the displacement field from a
        fieldmap in Hz.
    sdc_readout_time : float or None, optional
        Total readout time used to rebuild the displacement field from a
        fieldmap in Hz.
    drop_stages : sequence of str, optional
        Transform stages left out of the chain (see ``ComposeTransforms``), so it
        ends in an earlier frame: a ``dwiref`` output drops the coregistration.

    Inputs
    ------
    itk_b0_to_t1
        Affine transform from ``ref_bold_brain`` to T1 space (ITK format)
    t1_2_mni_forward_transform
        ANTs-compatible affine-and-warp transform file
    dwi_files
        Individual 3D volumes, not motion corrected
    cnr_map
        Contrast to noise map from model-based hmc
    fieldmap_hz
        Fieldmap in Hz. Only written out if TOPUP was used.
    bval_files
        individual bval files
    bvec_files
        one-lined bvec files
    b0_indices
        List of indices that contain a b0 image
    name_source
        DWI series NIfTI file
        Used to recover original information lost during processing
    hmc_xforms
        Per-volume head motion transforms (affines, or DIFFPREP's displacement fields)
        aligning each volume to ``ref_image``, in ITK format
    fieldwarps
        a :abbr:`DFM (displacements field map)` in ITK format
    gradwarp_field
        a gradient nonlinearity displacement field in native DWI space, or
        undefined if no gradwarp correction is being applied
    output_grid
        File defining the output space
    jacobian_weight_images
        Each volume's intensity weight map in undistorted b=0 reference space
        (``ComposeJacobianWeights``), which does not depend on the output grid.
        Undefined when no correction is modulated.
    trailing_transform
        A transform applied after every other stage, such as ACPC to anat; left
        undefined for ACPC and dwiref outputs
    t1_mask
        Brain mask from the t1w

    Outputs
    -------
    dwi_resampled
        DWI series, resampled to template space. One file if ``concatenate``, otherwise a
        list of files
    dwi_ref_resampled
        Reference, contrast-enhanced summary of the DWI series, resampled to template space
    dwi_mask_resampled
        DWI series mask in template space
    cnr_map_resampled
        Contrast to noise map resampled
    bvals
        bvals file for the DWI series
    rotated_bvecs
        bvecs rotated for transforms to ``output_grid``
    local_bvecs
        NIfTI file containing the bvec rotation matrix (due to transforms) in each voxel.
        Includes rotations introduced by warpingdenoisin
    """
    workflow = Workflow(name=name)
    space = 'AC-PC space' if template == 'ACPC' else template
    if resolution.kind == 'native' and resolution.strategy is None:
        voxel = 'the native voxel size of the input'
    elif resolution.kind == 'native':
        voxel = f'the {resolution.strategy}imum native voxel size'
    elif len(set(resolution.zooms)) == 1:
        voxel = f'{resolution.zooms[0]:g} mm isotropic resolution'
    else:
        voxel = '×'.join(f'{zoom:g}' for zoom in resolution.zooms) + ' mm voxels'

    # ChooseInterpolator picks the method from the data at run time
    interpolation = (
        'linear interpolation'
        if config.execution.sloppy
        else 'windowed-sinc (Lanczos) interpolation, or linear interpolation where the '
        'output voxels were more than 10% smaller than the input voxels'
    )
    # ComposeJacobianWeights covers gradwarp and SDC (and DIFFPREP's eddy-current
    # Jacobian), or DRBUDDI's LSR ratios instead; HMC and coregistration never.
    if 'jacobian' in (config.workflow.ignore or []):
        jacobian = 'No Jacobian modulation was applied in this step. '
    else:
        jacobian = (
            'Any gradient nonlinearity, susceptibility distortion or (with DIFFPREP) '
            'eddy-current correction applied in this step was Jacobian-modulated (after '
            "DRBUDDI, *TORTOISE*'s intensity-correction maps were applied instead); head "
            'motion and coregistration were not modulated. '
        )
    workflow.__desc__ = (
        f'\n\nThe DWI series were resampled into {space} at {voxel} with '
        f'{interpolation}. The transforms not already applied were combined '
        'so that this was a single resampling step. '
        f'{jacobian}'
        'The *b*-vectors were reoriented with the '
        "affine part of each volume's head motion and coregistration transforms. "
    )

    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'itk_b0_to_t1',
                't1_mask',
                't1_brain',
                'b0_to_dwiref_transforms',
                'dwiref_to_t1_affine',
                't1_2_mni_forward_transform',
                'name_source',
                'dwi_files',
                'cnr_map',
                'bval_files',
                'bvec_files',
                'b0_indices',
                'hmc_xforms',
                'fieldwarps',
                'gradwarp_field',
                'output_grid',
                # Applied after every other stage: ACPC to anat for an anat output
                'trailing_transform',
                # Each volume's weight map before resampling
                'jacobian_weight_images',
                # Only written out if TOPUP was used
                'fieldmap_hz',
            ]
        ),
        name='inputnode',
    )

    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'dwi_resampled',
                'dwi_ref_resampled',
                'dwi_mask_resampled',
                'cnr_map_resampled',
                'bvals',
                'resampled_dwi_mask',
                'rotated_bvecs',
                'local_bvecs',
                'b0_series',
                'resampled_qc',
                # Only defined when Jacobian weighting applied (no --ignore jacobian)
                # weights: the output-grid weight maps and the per-volume index
                # into them. Without --write-jacobian-4d that is one map, the mean
                # over volumes, and the deviation of a volume from it.
                'jacobian_weights',
                'jacobian_weight_index',
                'jacobian_weight_deviation',
                # The transforms that carry an unresampled weight map to the output grid
                'jacobian_weight_transforms',
                # Each volume's ANTs-ordered transforms to the output grid
                'volume_transforms',
                # Only written out if TOPUP was used
                'fieldmap_hz_resampled',
                # The SDC displacement field on the output grid
                'sdc_warp_to_template',
                # TOPUP+DRBUDDI only: DRBUDDI's refinement of the TOPUP field
                'sdc_refinement_to_template',
                # ANTs-ordered transforms from the output grid to the motion-,
                # gradwarp- and SDC-corrected native frame
                'sdc_warp_transforms',
            ]
        ),
        name='outputnode',
    )

    # Each volume's transform chain for warping, and its composed affine for rotating.
    # One antsApplyTransforms call per volume composes the affines; num_threads runs
    # them in the interface's ThreadPoolExecutor, paired with n_procs as for
    # scale_dwis below.
    compose_transforms = pe.Node(
        ComposeTransforms(
            num_threads=config.nipype.omp_nthreads,
            drop_stages=list(drop_stages),
        ),
        name='compose_transforms',
        n_procs=config.nipype.omp_nthreads,
    )
    get_interpolation = pe.Node(
        ChooseInterpolator(sloppy=config.execution.sloppy),
        name='get_interpolation',
    )
    # scale_dwis resamples each volume through its chain, weights it and stacks the
    # series, so one copy of the series is written rather than three.
    # num_threads parallelizes the per-volume and per-unique-map antsApplyTransforms calls
    # inside the interface's own ThreadPoolExecutor -- see ApplyJacobianWeights'
    # docstring. n_procs must be paired with it (as every other in-node
    # fan-out in this repo does -- e.g. diffprep.py's synth_dwis, fsl.py's
    # gather_inputs, hmc.py's iter_reg, anatomical/volume.py's n4_correct) so
    # nipype's MultiProc scheduler reserves that many slots for this node
    # instead of co-scheduling other work against a node that is itself
    # running up to omp_nthreads concurrent antsApplyTransforms processes.
    # spread_resampling_threads raises both once the whole run is built.
    # The Jacobian transport drops the stages the resampling drops, so the weights
    # land in the frame the DWI does. hmc, gradwarp and fieldwarp are not transport.
    transport_drop = [stage for stage in drop_stages if stage in _TRANSPORT_STAGES]
    scale_dwis = pe.Node(
        ApplyJacobianWeights(
            num_threads=config.nipype.omp_nthreads,
            drop_stages=transport_drop,
            merge=concatenate,
            compress=use_compression,
            average_weights=not config.workflow.write_jacobian_4d,
        ),
        name='scale_dwis',
        n_procs=config.nipype.omp_nthreads,
        mem_gb=mem_gb * 2,
    )
    rotate_gradients = pe.Node(GradientRotation(), name='rotate_gradients')
    cnr_image_type = pe.Node(GetImageType(), name='cnr_image_type')
    cnr_tfm = pe.Node(
        ants.ApplyTransforms(interpolation='LanczosWindowedSinc', float=True),
        name='cnr_tfm',
        mem_gb=1,
    )

    workflow.connect([
        (inputnode, compose_transforms, [
            ('output_grid', 'reference_image'),
            ('dwi_files', 'dwi_files'),
            ('hmc_xforms', 'hmc_affines'),
            ('itk_b0_to_t1', 'hmcsdc_dwi_ref_to_t1w_affine'),
            ('fieldwarps', 'fieldwarps'),
            (('gradwarp_field', _listify), 'gradwarp'),
            ('b0_to_dwiref_transforms', 'b0_to_dwiref_transforms'),
            (('dwiref_to_t1_affine', _get_first),
             'dwiref_to_t1_affine'),
            ('trailing_transform', 'trailing_transform'),
        ]),
        # The CNR map is computed from motion-corrected volumes (SHORELine) or is
        # already in eddy's corrected frame, so volume 0's hmc stage must not be
        # applied to it again.
        (compose_transforms, cnr_tfm, [('hmc_corrected_transforms', 'transforms')]),
        (inputnode, rotate_gradients, [
            ('bvec_files', 'bvec_files'),
            ('bval_files', 'bval_files'),
            ('dwi_files', 'original_images'),
        ]),
        (compose_transforms, rotate_gradients, [('out_affines', 'affine_transforms')]),
        (rotate_gradients, outputnode, [
            ('bvals', 'bvals'),
            ('bvecs', 'rotated_bvecs'),
        ]),
        (inputnode, cnr_image_type, [('cnr_map', 'image')]),
        (cnr_image_type, cnr_tfm, [('image_type', 'input_image_type')]),
        (inputnode, cnr_tfm, [
            ('cnr_map', 'input_image'),
            ('output_grid', 'reference_image'),
        ]),
        (cnr_tfm, outputnode, [('output_image', 'cnr_map_resampled')]),
        (compose_transforms, scale_dwis, [('transform_lists', 'volume_transforms')]),
        (compose_transforms, outputnode, [
            ('transform_lists', 'volume_transforms'),
            ('sdc_warp_transforms', 'sdc_warp_transforms'),
        ]),
        (inputnode, get_interpolation, [
            ('dwi_files', 'dwi_files'),
            ('output_grid', 'output_grid'),
        ]),
        (get_interpolation, scale_dwis, [('interpolation_method', 'interpolation')]),
        (inputnode, scale_dwis, [
            ('dwi_files', 'dwi_files'),
            ('name_source', 'header_source'),
            ('output_grid', 'reference_image'),
            ('itk_b0_to_t1', 'hmcsdc_dwi_ref_to_t1w_affine'),
            ('b0_to_dwiref_transforms', 'b0_to_dwiref_transforms'),
            (('dwiref_to_t1_affine', _get_first), 'dwiref_to_t1_affine'),
            ('trailing_transform', 'trailing_transform'),
        ]),
    ])  # fmt:skip

    # The weight maps come from the caller, which builds them once for every
    # output grid (compose_jacobian in init_dwi_finalize_wf).
    if 'jacobian' not in (config.workflow.ignore or []):
        workflow.connect([
            (inputnode, scale_dwis, [
                ('jacobian_weight_images', 'jacobian_weight_images'),
            ]),
            (scale_dwis, outputnode, [
                ('resampled_weight_images', 'jacobian_weights'),
                ('weight_index', 'jacobian_weight_index'),
                ('weight_volume_deviation', 'jacobian_weight_deviation'),
                ('weight_transforms', 'jacobian_weight_transforms'),
            ]),
        ])  # fmt:skip

    if doing_topup:
        fieldmap_hz_tfm = pe.Node(
            ants.ApplyTransforms(interpolation='NearestNeighbor', float=True),
            name='fieldmap_hz_tfm',
            mem_gb=1,
        )
        workflow.connect([
            (inputnode, fieldmap_hz_tfm, [
                ('fieldmap_hz', 'input_image'),
                ('output_grid', 'reference_image'),
            ]),
            (compose_transforms, fieldmap_hz_tfm, [
                (('transform_lists', _get_first), 'transforms'),
            ]),
            (fieldmap_hz_tfm, outputnode, [('output_image', 'fieldmap_hz_resampled')]),
        ])  # fmt:skip

    if sdc_warp_source is not None:
        # Re-express the SDC (susceptibility) displacement field on the output
        # grid as a transform, so its vectors are rotated into ACPC world
        # coordinates. It rides only the stages that carry the corrected DWI
        # frame to the output grid (compose_transforms.sdc_warp_transforms) --
        # see ComposeSDCWarp.
        compose_sdc_warp = pe.Node(ComposeSDCWarp(), name='compose_sdc_warp', mem_gb=1)

        def _first_sdc_warp_node():
            # Volume 0's susceptibility warp, as a node rather than an inline
            # connection function: the DIFFPREP SynB0 + TOPUP path already reaches
            # ``fieldwarps`` through one (``_as_transform_list`` in diffprep.py),
            # and nipype refuses two inline functions in series across an
            # IdentityInterface. Built only on the branches that read a
            # standalone warp; on the TOPUP branch ``fieldwarps`` is empty.
            node = pe.Node(
                niu.Function(function=_first_warp, output_names=['out']),
                name='first_sdc_warp',
                run_without_submitting=True,
            )
            workflow.connect([(inputnode, node, [('fieldwarps', 'fieldwarps')])])
            return node

        workflow.connect([
            (inputnode, compose_sdc_warp, [('output_grid', 'reference_image')]),
            (compose_transforms, compose_sdc_warp, [
                ('sdc_warp_transforms', 'to_template_transforms'),
            ]),
            (compose_sdc_warp, outputnode, [('sdc_warp_to_template', 'sdc_warp_to_template')]),
        ])  # fmt:skip

        if sdc_warp_source == 'fieldwarp':
            # DRBUDDI, GRE, SyN and unpile all write the susceptibility warp
            # directly (fieldwarps); conjugate volume 0's onto the output grid.
            first_sdc_warp = _first_sdc_warp_node()
            workflow.connect([
                (first_sdc_warp, compose_sdc_warp, [('out', 'sdc_warps')]),
            ])  # fmt:skip
        else:
            # TOPUP only estimates an off-resonance field, and a GRE fieldmap handed
            # to eddy is one too (eddy applies it and leaves no standalone warp --
            # its fieldwarps carry eddy's *combined* motion/eddy-current/SDC
            # correction, not a pure susceptibility warp), so the displacement
            # field is rebuilt from the field.
            hz_to_warp = pe.Node(
                niu.Function(function=_hz_to_warp, output_names=['out_file']),
                name='hz_to_warp',
            )
            hz_to_warp.inputs.readout_time = sdc_readout_time
            hz_to_warp.inputs.pe_dir = sdc_pe_dir
            workflow.connect([(inputnode, hz_to_warp, [('fieldmap_hz', 'in_file')])])

            if sdc_warp_source in ('topup', 'gre_in_eddy'):
                workflow.connect([(hz_to_warp, compose_sdc_warp, [('out_file', 'sdc_warps')])])
            else:
                # TOPUP+DRBUDDI: DRBUDDI refined the series eddy had already
                # corrected with TOPUP's field, so its fieldwarp is only the
                # residual. The total field runs a corrected point through
                # DRBUDDI's refinement, then TOPUP's field; the refinement is also
                # conjugated on its own, to show where DRBUDDI changed TOPUP's answer.
                sdc_warp_chain = pe.Node(niu.Merge(2), name='sdc_warp_chain')
                compose_sdc_refinement = pe.Node(
                    ComposeSDCWarp(), name='compose_sdc_refinement', mem_gb=1
                )
                first_sdc_warp = _first_sdc_warp_node()
                workflow.connect([
                    (first_sdc_warp, sdc_warp_chain, [('out', 'in1')]),
                    (hz_to_warp, sdc_warp_chain, [('out_file', 'in2')]),
                    (sdc_warp_chain, compose_sdc_warp, [('out', 'sdc_warps')]),
                    (inputnode, compose_sdc_refinement, [('output_grid', 'reference_image')]),
                    (first_sdc_warp, compose_sdc_refinement, [('out', 'sdc_warps')]),
                    (compose_transforms, compose_sdc_refinement, [
                        ('sdc_warp_transforms', 'to_template_transforms'),
                    ]),
                    (compose_sdc_refinement, outputnode, [
                        ('sdc_warp_to_template', 'sdc_refinement_to_template'),
                    ]),
                ])  # fmt:skip

    # If concatenation is not happening here, send the still-split images to outputs
    if not concatenate:
        workflow.connect([(scale_dwis, outputnode, [('scaled_images', 'dwi_resampled')])])
        return workflow

    extract_b0_series = pe.Node(ExtractB0s(), name='extract_b0_series')
    final_b0_ref = init_dwi_reference_wf(
        # The denoising workflow writes this reportlet from the final image; a
        # second copy here has always raced it for the same filename.
        gen_report=False,
        desc='resampled',
        name='final_b0_ref',
        source_file=source_file,
    )

    workflow.connect([
        (scale_dwis, outputnode, [('out_file', 'dwi_resampled')]),
        (scale_dwis, extract_b0_series, [('out_file', 'dwi_series')]),
        (inputnode, extract_b0_series, [('b0_indices', 'b0_indices')]),
        (extract_b0_series, final_b0_ref, [('b0_average', 'inputnode.b0_template')]),
        (inputnode, final_b0_ref, [('t1_mask', 'inputnode.t1_mask')]),
        (final_b0_ref, outputnode, [
            ('outputnode.ref_image', 'dwi_ref_resampled'),
            ('outputnode.dwi_mask', 'resampled_dwi_mask'),
        ]),
    ])  # fmt:skip

    # Calculate QC metrics on the resampled data
    calculate_qc = init_modelfree_qc_wf(
        bvec_convention='DIPY',  # Resampled is always LPS+
        name='calculate_qc',
    )
    workflow.connect([
        (rotate_gradients, calculate_qc, [
            ('bvals', 'inputnode.bval_file'),
            ('bvecs', 'inputnode.bvec_file'),
        ]),
        (scale_dwis, calculate_qc, [('out_file', 'inputnode.dwi_file')]),
        (final_b0_ref, calculate_qc, [('outputnode.dwi_mask', 'inputnode.mask_file')]),
        (calculate_qc, outputnode, [('outputnode.qc_summary', 'resampled_qc')]),
    ])  # fmt:skip
    # if write_local_bvecs:
    #     local_grad_rotation = pe.Node(LocalGradientRotation(), name="local_grad_rotation")
    #     workflow.connect([
    #         (compose_transforms, local_grad_rotation, [('out_warps', 'warp_transforms')]),
    #         (inputnode, local_grad_rotation, [('bvec_files', 'bvec_files')]),
    #         (local_grad_rotation, outputnode, [('local_bvecs', 'local_bvecs')])
    #     ])  # fmt:skip

    return workflow


def spread_resampling_threads(workflow):
    """Give each resampling node its share of the run's processes.

    The resampling nodes of a run tend to be ready together, at the end. A run
    with one of them has nothing to run beside it, so it takes every process;
    several take ``nprocs`` divided between them, and no fewer than
    ``omp_nthreads`` each.
    """
    nodes = [
        node
        for node in workflow._get_all_nodes()
        if isinstance(node.interface, ApplyJacobianWeights)
    ]
    if not nodes:
        return
    threads = max(config.nipype.omp_nthreads, config.nipype.nprocs // len(nodes))
    for node in nodes:
        node.inputs.num_threads = threads
        node.n_procs = threads


def _hz_to_warp(in_file, readout_time, pe_dir, newpath=None):
    """Convert a TOPUP off-resonance field (Hz) to an ITK displacement field along the PE axis.

    TOPUP shifts each voxel by ``field_Hz * TotalReadoutTime`` voxels along its
    acquisition-parameter vector, which qsiprep writes from the raw BIDS
    ``PhaseEncodingDirection`` in the voxel axes of the grid TOPUP ran on (LAS+,
    not the input's own orientation). The shift is therefore taken along that
    voxel axis of this image and carried to world space by its affine, so the
    vector is right on any grid; ``FUGUEvsm2ANTSwarp`` instead hard-codes
    +i=R, +j=A, +k=I, which is wrong for the i and k axes of an LAS+ grid.
    """
    import os

    import nibabel as nb
    import numpy as np
    from nipype.utils.filemanip import fname_presuffix

    img = nb.load(in_file)
    axis = 'ijk'.index(pe_dir[0])
    sign = -1.0 if pe_dir.endswith('-') else 1.0
    shift = np.asanyarray(img.dataobj, dtype='float32') * float(readout_time) * sign
    # One voxel step along the PE axis in world mm, RAS -> ITK's LPS.
    step_lps = img.affine[:3, axis] * np.array([-1.0, -1.0, 1.0])
    field = (shift[..., np.newaxis] * step_lps)[:, :, :, np.newaxis, :].astype('float32')

    out = nb.Nifti1Image(field, img.affine)
    out.header.set_intent('vector')
    out_file = fname_presuffix(in_file, suffix='_warp', newpath=newpath or os.getcwd())
    out.to_filename(out_file)
    return out_file


def _first_warp(fieldwarps):
    """Return volume 0's SDC warp: GRE hands over a single path, the others a list."""
    return fieldwarps if isinstance(fieldwarps, str) else fieldwarps[0]


def _first(inlist):
    return inlist[0]


def _get_first(lll):
    from nipype.interfaces.base import isdefined

    if isdefined(lll):
        return lll[0]
    return lll


def _listify(value):
    """Wrap a single gradwarp field in a one-element list for ``ComposeTransforms``.

    ``ComposeTransforms.gradwarp`` silently drops a list whose length matches
    neither 1 nor the DWI count -- unlike ``fieldwarps``, it does not warn on a
    mismatch. Asserting single-element-ness here means a future mis-wire that
    feeds this something other than one field fails loudly instead of vanishing
    into ``ComposeTransforms``.

    ``Undefined`` (an unconnected ``gradwarp_field``, e.g. no gradwarp plan, or
    a DIS3D plan that intentionally is not wired into resampling) passes
    through unchanged rather than becoming a spurious single-item list.
    """
    from nipype.interfaces.base import isdefined

    if not isdefined(value):
        return value
    assert not isinstance(value, list), (
        f'_listify expects a single gradwarp field, got a list: {value!r}'
    )
    return [value]
