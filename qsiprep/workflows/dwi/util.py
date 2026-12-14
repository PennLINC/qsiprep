# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
"""Utility workflows.

Utility workflows
^^^^^^^^^^^^^^^^^

.. autofunction:: init_dwi_reference_wf

"""

import os

import nibabel as nb
import numpy as np
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe
from nireports.interfaces.reporting.base import (
    SimpleBeforeAfterRPT as SimpleBeforeAfter,
)
from niworkflows.engine.workflows import LiterateWorkflow as Workflow

from ... import config
from ...interfaces import DerivativesDataSink
from ...interfaces.nilearn import MaskWithinDWIFieldOfView
from ...utils.spaces import ACPC, res_entities_for
from ..anatomical import init_synthstrip_wf

DEFAULT_MEMORY_MIN_GB = 0.01


def add_synb0_outputs(workflow, synb0_wf, source_file):
    """Wire ``init_synb0_wf``'s deliverables into datasinks.

    Shared by the eddy+TOPUP and DIFFPREP consumers so both emit the same
    acquired-vs-synthetic and U-Net-input figures (registered in
    ``reports-spec.yml`` as ``synb0acquired``/``synb0unet``) and the same
    ``space-ACPC_desc-synb0_dwiref`` image derivative - the synthetic b=0 on
    the first ACPC output grid, kept regardless of which correction consumed it.
    Without an ``acpc`` output space, the synthetic b=0 is written on the unit's
    own b=0 grid instead, as ``space-distortiongroup_desc-synb0_dwiref``.
    """
    ds_report_synb0_acquired = pe.Node(
        DerivativesDataSink(
            datatype='figures',
            desc='synb0acquired',
            suffix='dwi',
            source_file=source_file,
        ),
        name='ds_report_synb0_acquired',
        run_without_submitting=True,
        mem_gb=DEFAULT_MEMORY_MIN_GB,
    )
    ds_report_synb0_unet = pe.Node(
        DerivativesDataSink(
            datatype='figures',
            desc='synb0unet',
            suffix='dwi',
            source_file=source_file,
        ),
        name='ds_report_synb0_unet',
        run_without_submitting=True,
        mem_gb=DEFAULT_MEMORY_MIN_GB,
    )
    # synthetic_b0_acpc is resampled onto the first ACPC grid, so it carries
    # that resolution's res- entity like every other output on a DWI grid.
    acpc_specs = [s for s in config.workflow.parsed_output_spaces() if s.space == ACPC]
    if acpc_specs:
        synb0_field = 'outputnode.synthetic_b0_acpc'
        entities = {'space': 'ACPC', **res_entities_for(acpc_specs[0])}
    else:
        # Already on the unit's b=0 grid, in its distortion-group frame
        synb0_field = 'outputnode.synthetic_b0'
        entities = {'space': 'distortiongroup'}
    ds_synb0_dwiref = pe.Node(
        DerivativesDataSink(
            source_file=source_file,
            **entities,
            desc='synb0',
            suffix='dwiref',
            extension='.nii.gz',
            compress=True,
        ),
        name='ds_synb0_dwiref',
        run_without_submitting=True,
        mem_gb=DEFAULT_MEMORY_MIN_GB,
    )
    ds_synb0_qc = pe.Node(
        DerivativesDataSink(
            source_file=source_file,
            desc='synb0',
            suffix='qc',
            extension='.tsv',
        ),
        name='ds_synb0_qc',
        run_without_submitting=True,
        mem_gb=DEFAULT_MEMORY_MIN_GB,
    )
    workflow.connect([
        (synb0_wf, ds_report_synb0_acquired, [
            ('outputnode.acquired_synthetic_report', 'in_file'),
        ]),
        (synb0_wf, ds_report_synb0_unet, [('outputnode.unet_input_report', 'in_file')]),
        (synb0_wf, ds_synb0_dwiref, [(synb0_field, 'in_file')]),
        (synb0_wf, ds_synb0_qc, [('outputnode.qc_file', 'in_file')]),
    ])  # fmt:skip


def init_dwi_reference_wf(
    dwi_file=None,
    name='dwi_reference_wf',
    gen_report=False,
    source_file=None,
    desc='initial',
    sink_entities=None,
):
    """Create dwiref reference image.

    If ``register_t2``, a skull-stripped T1w image is downsampled to the resolution
    of the b=0 input image and registered to it.

    .. workflow::
        :graph2use: orig
        :simple_form: yes

        from qsiprep.workflows.dwi.util import init_dwi_reference_wf

        wf = init_dwi_reference_wf(omp_nthreads=1)

    Parameters
    ----------
    dwi_file : str, optional
        A b=0 image
        Default is None.
    name : str, optional
        Name of workflow (default: ``dwi_reference_wf``)
    gen_report : bool, optional
        Whether a mask report node should be appended in the end.
        Default is False.
    source_file : str, optional
        Source file for the mask report.
        Default is None.
    desc : str, optional
        Description of the dwi reference image.
        Default is ``initial``.

    Inputs
    ------
    b0_template
        the b0 template used as the motion correction reference
    t1_brain
        skull-stripped T1w image from the same subject
    t1_mask
        mask image for t1_brain
    wm_seg
        white matter segmentation from the T1w image

    Outputs
    -------
    raw_ref_image
        Reference image to which dwi series is motion corrected
    ref_image
        The ``b0_template`` input, unchanged
    ref_image_brain
        Skull-stripped reference image
    dwi_mask
        Skull-stripping (rough) mask of reference image, restricted to voxels
        with b=0 signal
    validation_report
        HTML reportlet indicating whether ``dwi_file`` had a valid affine

    See Also
    --------
    * :py:func:`~qsiprep.workflows.dwi.util.init_enhance_and_skullstrip_wf`
    """
    workflow = Workflow(name=name)
    workflow.__desc__ = ''
    inputnode = pe.Node(
        niu.IdentityInterface(fields=['b0_template', 't1_brain', 't1_mask', 't1_seg']),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'raw_ref_image',
                'ref_image',
                'ref_image_brain',
                'dwi_mask',
                'validation_report',
            ],
        ),
        name='outputnode',
    )

    # Simplify manually setting input image
    if dwi_file is not None:
        inputnode.inputs.b0_template = dwi_file

    # Use synthstrip to extract the brain
    synthstrip_wf = init_synthstrip_wf(do_padding=True, name='synthstrip_wf')

    # SynthStrip runs on a padded image and can extend the mask past the edge of
    # the acquired field of view, where the b=0 image is zero (#1072).
    mask_to_fov = pe.Node(
        MaskWithinDWIFieldOfView(),
        name='mask_to_fov',
        mem_gb=DEFAULT_MEMORY_MIN_GB,
    )

    workflow.connect([
        # (inputnode, t1_mask_to_b0, [
        #     ('t1_mask', 'input_image'),
        #     ('b0_template', 'reference_image'),
        # ]),
        (inputnode, outputnode, [
            ('b0_template', 'raw_ref_image'),
            ('b0_template', 'ref_image'),
        ]),
        (inputnode, synthstrip_wf, [('b0_template', 'inputnode.original_image')]),
        (inputnode, mask_to_fov, [('b0_template', 'b0_image')]),
        (synthstrip_wf, mask_to_fov, [('outputnode.brain_mask', 'in_mask')]),
        (synthstrip_wf, outputnode, [('outputnode.brain_image', 'ref_image_brain')]),
        (mask_to_fov, outputnode, [('out_mask', 'dwi_mask')]),
    ])  # fmt:skip

    if gen_report:
        if source_file is None:
            raise Exception('Needs a source_file to write a report')

        report_desc = 'b0ref' if desc == 'initial' else f'{desc}b0ref'
        b0ref_reportlet = pe.Node(SimpleBeforeAfter(), name='b0ref_reportlet', mem_gb=0.1)
        ds_report_b0_mask = pe.Node(
            DerivativesDataSink(
                datatype='figures',
                desc=report_desc,
                suffix='dwi',
                source_file=source_file,
                **(sink_entities or {}),
            ),
            name='ds_report_b0_mask',
            mem_gb=DEFAULT_MEMORY_MIN_GB,
            run_without_submitting=True,
        )

        workflow.connect([
            (inputnode, b0ref_reportlet, [('b0_template', 'before')]),
            (synthstrip_wf, b0ref_reportlet, [('outputnode.brain_image', 'after')]),
            (mask_to_fov, b0ref_reportlet, [('out_mask', 'wm_seg')]),
            (b0ref_reportlet, outputnode, [('out_report', 'validation_report')]),
            (b0ref_reportlet, ds_report_b0_mask, [('out_report', 'in_file')]),
        ])  # fmt:skip

    return workflow


def _create_mem_gb(dwi_fname):
    dwi_size_gb = os.path.getsize(dwi_fname) / (1024**3)
    try:
        dwi_nvols = nb.load(dwi_fname).shape[3]
    except IndexError:
        dwi_nvols = 1
    except nb.filebasedimages.ImageFileError:
        dwi_nvols = 1

    mem_gb = {
        'filesize': dwi_size_gb,
        'resampled': dwi_size_gb * 4,
        'largemem': dwi_size_gb * (max(dwi_nvols / 100, 1.0) + 4),
    }

    return dwi_nvols, mem_gb


def tortoise_convert_mem_gb(dwi_files):
    """Estimate the peak memory for nodes that hold a whole DWI series as float32.

    Sized from the voxel count rather than the file size: the consumers load
    with ``dtype='float32'``, so the working set is ``nvoxels * 4`` whatever the
    on-disk dtype, and a gzipped file size badly understates it. The 1.5 factor
    covers the transient source array and interpreter overhead.
    """
    total_voxels = 0
    for fname in dwi_files:
        try:
            total_voxels += int(np.prod(nb.load(fname).shape))
        except (OSError, nb.filebasedimages.ImageFileError):
            # unreadable at build time (docs builds pass fake paths); fall back
            # to the on-disk size, knowing it understates a compressed input
            try:
                total_voxels += os.path.getsize(fname) // 4
            except OSError:
                continue
    float32_gb = total_voxels * 4 / (1024**3)
    return max(float32_gb * 1.5, DEFAULT_MEMORY_MIN_GB)


def _get_wf_name(dwi_fname):
    """Derive the workflow name based on the output file prefix."""
    spl = dwi_fname.split('_')
    nosub = '_'.join(spl[1:])
    return f'dwi_preproc_{nosub}_wf'.replace('__', '_').replace('-', '_')


def _list_squeeze(in_list):
    squeezed = []
    for item in in_list:
        if not isinstance(item, str):
            squeezed.append(item[0])
        else:
            squeezed.append(item)
    return squeezed


def _get_first(in_list):
    return in_list[0]
