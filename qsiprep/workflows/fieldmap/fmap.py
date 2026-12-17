# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
"""Workflows for directly measured B0 fieldmaps.

.. _sdc_direct_b0:

Direct B0 mapping sequences
~~~~~~~~~~~~~~~~~~~~~~~~~~~

When the fieldmap is directly measured with a prescribed sequence (such as
:abbr:`SE (spiral echo)`), we only need to calculate the corresponding B-Spline
coefficients to adapt the fieldmap to the TOPUP tool.
This procedure is described with more detail `here <https://cni.stanford.edu/\
wiki/GE_Processing#Fieldmaps>`__.

This corresponds to the section 8.9.3 --fieldmap image (and one magnitude image)--
of the BIDS specification.

"""

import os

from nipype.interfaces import ants
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe
from niworkflows.engine.workflows import LiterateWorkflow as Workflow
from niworkflows.interfaces.images import IntraModalMerge
from niworkflows.interfaces.reportlets.masks import SimpleShowMaskRPT

from ... import config
from ...interfaces import DerivativesDataSink, FieldToHz, FieldToRadS
from ...interfaces.fmap import MedianFilter
from ...interfaces.niimath import RomeoUnwrap, SkullStrip
from ...utils.versions import niimath_version, versioned
from .unwarp import GRE_SECOND_PASS_DESC
from .utils import cleanup_edge_pipeline, demean_image


def init_fmap_wf(name='fmap_wf'):
    """Build a workflow that prepares a directly measured fieldmap.

    When we have a sequence that directly measures the fieldmap
    we just need to mask it (using the corresponding magnitude image) to remove the
    noise in the surrounding air region, and ensure that units are Hz.

    .. workflow ::
        :graph2use: orig
        :simple_form: yes

        from qsiprep.workflows.fieldmap.fmap import init_fmap_wf
        wf = init_fmap_wf()

    """
    # Check for FSL binary
    fsl_check = os.environ.get('FSL_BUILD')
    if fsl_check == 'no_fsl':
        raise Exception(
            """Container in use does not have FSL. To use this workflow,
            please download the qsiprep container with FSL installed."""
        )
    workflow = Workflow(name=name)
    second_pass = GRE_SECOND_PASS_DESC if config.workflow.two_pass_sdc else ''
    niimath = versioned('*niimath*', niimath_version())
    workflow.__desc__ = f"""

Susceptibility distortion was corrected with a directly measured field map. The
field map was masked with a brain mask derived from its magnitude image, unwrapped
with the ROMEO algorithm [@romeo] as implemented in {niimath} [@niimath],
median-filtered and coregistered to the *b*=0 reference by rigidly registering its
magnitude image, initialized by a global search over rotations with `antsAI`.{second_pass}
"""
    inputnode = pe.Node(niu.IdentityInterface(fields=['magnitude', 'fieldmap']), name='inputnode')
    outputnode = pe.Node(
        niu.IdentityInterface(fields=['fmap', 'fmap_ref', 'fmap_mask']), name='outputnode'
    )

    # Merge input magnitude images
    magmrg = pe.Node(IntraModalMerge(), name='magmrg')
    # Merge input fieldmap images
    fmapmrg = pe.Node(IntraModalMerge(zero_based_avg=False, hmc=False), name='fmapmrg')

    # de-gradient the fields ("bias/illumination artifact")
    n4_correct = pe.Node(
        ants.N4BiasFieldCorrection(dimension=3, copy_header=True),
        name='n4_correct',
        n_procs=config.nipype.omp_nthreads,
    )
    # niimath's surface stripper on the N4-corrected magnitude (replaces FSL BET)
    skullstrip = pe.Node(SkullStrip(), name='skullstrip')
    skullstrip_rpt = pe.Node(SimpleShowMaskRPT(), name='skullstrip_rpt')

    ds_report_fmap_mask = pe.Node(
        DerivativesDataSink(datatype='figures', desc='brainmask', suffix='fieldmap'),
        name='ds_report_fmap_mask',
        run_without_submitting=True,
    )

    workflow.connect([
        (inputnode, magmrg, [('magnitude', 'in_files')]),
        (inputnode, fmapmrg, [('fieldmap', 'in_files')]),
        (magmrg, n4_correct, [('out_file', 'input_image')]),
        (n4_correct, skullstrip, [('output_image', 'in_file')]),
        (n4_correct, skullstrip_rpt, [('output_image', 'background_file')]),
        (skullstrip, skullstrip_rpt, [('mask_file', 'mask_file')]),
        (skullstrip, outputnode, [
            ('mask_file', 'fmap_mask'),
            ('out_file', 'fmap_ref'),
        ]),
        (inputnode, ds_report_fmap_mask, [('fieldmap', 'source_file')]),
        (skullstrip_rpt, ds_report_fmap_mask, [('out_report', 'in_file')]),
    ])  # fmt:skip

    torads = pe.Node(FieldToRadS(), name='torads')
    prelude = pe.Node(RomeoUnwrap(), name='prelude')
    tohz = pe.Node(FieldToHz(), name='tohz')

    denoise = pe.Node(MedianFilter(kernel_radius_mm=3), name='denoise')
    demean = pe.Node(niu.Function(function=demean_image), name='demean')
    cleanup_wf = cleanup_edge_pipeline(name='cleanup_wf')

    workflow.connect([
        (skullstrip, prelude, [
            ('mask_file', 'mask_file'),
            ('out_file', 'magnitude_file'),
        ]),
        (fmapmrg, torads, [('out_file', 'in_file')]),
        (torads, tohz, [('fmap_range', 'range_hz')]),
        (torads, prelude, [('out_file', 'phase_file')]),
        (prelude, tohz, [('unwrapped_phase_file', 'in_file')]),
        (tohz, denoise, [('out_file', 'in_file')]),
        (denoise, demean, [('out_file', 'in_file')]),
        (demean, cleanup_wf, [('out', 'inputnode.in_file')]),
        (skullstrip, cleanup_wf, [('mask_file', 'inputnode.in_mask')]),
        # the cleanup extrapolates the field beyond the brain mask on purpose; no re-masking
        (cleanup_wf, outputnode, [('outputnode.out_file', 'fmap')]),
    ])  # fmt:skip

    return workflow
