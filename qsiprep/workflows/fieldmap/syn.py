# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
"""Fieldmap-less susceptibility distortion estimation workflows.

.. _sdc_fieldmapless :

Fieldmap-less estimation (experimental)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In the absence of direct measurements of fieldmap data, we provide an (experimental)
option to estimate the susceptibility distortion based on the ANTs symmetric
normalization (SyN) technique, using the inverted-contrast T1w as the anatomical
reference. This feature may be enabled with ``--sdc-anat-reference invt1w``, and
by default is only applied to series no fieldmap reaches; a measured fieldmap
takes precedence unless ``--force sdc-anat-reference`` is also given.

Feedback will be enthusiastically received.


"""

import nibabel as nb
from nipype.interfaces import ants
from nipype.interfaces import utility as niu
from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    File,
    SimpleInterface,
    TraitedSpec,
    traits,
)
from nipype.interfaces.image import Rescale
from nipype.pipeline import engine as pe
from nipype.utils.filemanip import fname_presuffix
from niworkflows.engine.workflows import LiterateWorkflow as Workflow

from ... import config
from ...data import load as load_data
from ...utils.versions import versioned
from ..dwi.registration import init_registration_input_wf, init_rotation_search_wf

DEFAULT_MEMORY_MIN_GB = 0.01


class ThreshAndBinInputSpec(BaseInterfaceInputSpec):
    atlas_threshold = traits.Int(2, desc='threshold value')
    in_file = File(desc='file to modify, atlas', mandatory=True)


class ThreshAndBinOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='file with threshold and binarization applied')


class ThreshAndBin(SimpleInterface):
    input_spec = ThreshAndBinInputSpec
    output_spec = ThreshAndBinOutputSpec

    def _run_interface(self, runtime):
        # specify output fname
        out_file = fname_presuffix(
            self.inputs.in_file, newpath=runtime.cwd, suffix='_threshbin.nii.gz', use_ext=False
        )
        # load in data
        input_img = nb.load(self.inputs.in_file)
        out_data = input_img.get_fdata()
        # apply threshold and binarize
        out_data[out_data < self.inputs.atlas_threshold] = 0
        out_data[out_data > 0] = 1

        # save out new image
        nb.Nifti1Image(out_data, input_img.affine, header=input_img.header).to_filename(out_file)
        self._results['out_file'] = out_file

        return runtime


def init_syn_sdc_wf(bold_pe=None, atlas_threshold=2, target='invt1w'):
    """Build a workflow that estimates a fieldmap-less SDC warp with ANTs SyN.

    This workflow takes a skull-stripped T1w image and reference b0 image and
    estimates a susceptibility distortion correction warp, using ANTs symmetric
    normalization (SyN) and the average fieldmap atlas described in
    :footcite:t:`fieldmapless3`.

    SyN deformation is restricted to the phase-encoding (PE) direction.
    If no PE direction is specified, anterior-posterior PE is assumed.

    SyN deformation is also restricted to regions that are expected to have a
    >2mm (approximately 1 voxel) warp, based on the fieldmap atlas.

    This technique is a variation on those developed in
    :footcite:t:`fieldmapless2` and :footcite:t:`fieldmapless1`.

    With ``target='synb0'`` the b0 is registered to a SynB0 synthetic
    distortion-free b0 on its own grid instead of the inverted T1w; the T1w is
    still used to bring the fieldmap atlas onto the b0.

    .. workflow ::
        :graph2use: orig
        :simple_form: yes

        from qsiprep.workflows.fieldmap.syn import init_syn_sdc_wf
        wf = init_syn_sdc_wf(
            bold_pe='j',
            omp_nthreads=8)

    Parameters
    ----------
    bold_pe : str
        BIDS ``PhaseEncodingDirection``
    atlas_threshold : float
        Fieldmap atlas displacement (mm) below which deformation is not allowed
    target : {'invt1w', 'synb0'}
        The image SyN registers the b0 to

    Inputs
    ------
    bold_ref
        reference image
    synthetic_b0
        SynB0 synthetic b0 on the ``bold_ref`` grid (``target='synb0'`` only)
    t1_brain
        skull-stripped, bias-corrected structural image
    t1_2_mni_reverse_transform
        inverse registration transform of T1w image to MNI template

    Outputs
    -------
    out_reference
        the ``bold_ref`` image after unwarping
    out_reference_brain
        the ``bold_ref_brain`` image after unwarping
    out_warp
        the corresponding :abbr:`DFM (displacements field map)` compatible with
        ANTs
    out_mask
        mask of the unwarped input file

    References
    ----------
    .. footbibliography::
    """
    omp_nthreads = config.nipype.omp_nthreads
    if bold_pe is None or bold_pe[0] not in ['i', 'j']:
        config.loggers.workflow.warning(
            'Incorrect phase-encoding direction, assuming PA (posterior-to-anterior).'
        )
        bold_pe = 'j'

    workflow = Workflow(name='syn_sdc_wf')
    target_sentence = (
        "a synthetic distortion-free *b*=0 image generated from the subject's T1w image\n"
        'with SynB0-DISCO [@synb0disco]'
        if target == 'synb0'
        else "the subject's T1w reference with its intensity inverted [@fieldmapless1;\n"
        '@fieldmapless2]'
    )
    ants_version = versioned('*ANTs*', ants.Registration().version)
    workflow.__desc__ = f"""

Susceptibility distortion was corrected without a field map, following *fMRIPrep*'s
fieldmap-less approach: the *b*=0 reference was nonlinearly registered to
{target_sentence}. The registration, with `antsRegistration` ({ants_version}),
allowed deformation only along the phase-encoding direction and was modulated with an
average field map template [@fieldmapless3].
"""
    inputnode = pe.Node(
        niu.IdentityInterface(
            ['bold_ref', 't1_brain', 't1_2_mni_reverse_transform', 'synthetic_b0']
        ),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(['out_reference', 'out_reference_brain', 'out_mask', 'out_warp']),
        name='outputnode',
    )

    # Collect predefined data
    # Atlas image and registration affine
    atlas_img = str(load_data('mni_lps_fmap_atlas.nii.gz'))
    affine_transform = str(load_data('affine.json'))
    syn_transform = str(load_data('susceptibility_syn.json'))

    invert_t1w = pe.Node(Rescale(invert=True), name='invert_t1w', mem_gb=0.3)

    ref_2_t1 = pe.Node(
        ants.Registration(from_file=affine_transform), name='ref_2_t1', n_procs=omp_nthreads
    )
    rotation_search_wf = init_rotation_search_wf(transform='Rigid')
    # The b=0 prepared as for the anatomical coregistration, for this affine only
    moving_input_wf = init_registration_input_wf(upright=True, name='moving_input_wf')
    t1_2_ref = pe.Node(
        ants.ApplyTransforms(invert_transform_flags=[True]), name='t1_2_ref', n_procs=omp_nthreads
    )

    # 1) BO -> T1; 2) MNI -> T1
    transform_list = pe.Node(niu.Merge(2), name='transform_list', mem_gb=DEFAULT_MEMORY_MIN_GB)

    # Inverting (1), then applying in reverse order:
    #
    # ATLAS -> MNI -> T1 -> BOLD
    atlas_2_ref = pe.Node(
        ants.ApplyTransforms(), name='atlas_2_ref', n_procs=omp_nthreads, mem_gb=0.3
    )
    atlas_2_ref.inputs.input_image = atlas_img
    atlas_2_ref.inputs.invert_transform_flags = [True, False]
    threshold_atlas = pe.Node(
        ThreshAndBin(atlas_threshold=atlas_threshold), name='threshold_atlas', mem_gb=0.3
    )

    fixed_image_masks = pe.Node(
        niu.Merge(2), name='fixed_image_masks', mem_gb=DEFAULT_MEMORY_MIN_GB
    )
    fixed_image_masks.inputs.in1 = 'NULL'

    restrict = [[int(bold_pe[0] == 'i'), int(bold_pe[0] == 'j'), 0]] * 2
    syn = pe.Node(
        ants.Registration(from_file=syn_transform, restrict_deformation=restrict),
        name='syn',
        n_procs=omp_nthreads,
    )

    unwarp_ref = pe.Node(
        ants.ApplyTransforms(dimension=3, float=True, interpolation='LanczosWindowedSinc'),
        name='unwarp_ref',
    )

    workflow.connect([
        (inputnode, invert_t1w, [
            ('t1_brain', 'in_file'),
            ('bold_ref', 'ref_file'),
        ]),
        (inputnode, rotation_search_wf, [
            ('t1_brain', 'inputnode.fixed_image'),
            ('bold_ref', 'inputnode.moving_image'),
        ]),
        (rotation_search_wf, ref_2_t1, [
            ('outputnode.initial_transform', 'initial_moving_transform'),
        ]),
        (inputnode, moving_input_wf, [
            ('bold_ref', 'inputnode.in_file'),
            ('t1_brain', 'inputnode.upright_reference'),
        ]),
        (rotation_search_wf, moving_input_wf, [
            ('outputnode.initial_transform', 'inputnode.upright_transform'),
        ]),
        (moving_input_wf, ref_2_t1, [
            ('outputnode.out_file', 'moving_image'),
            ('outputnode.metric_mask', 'moving_image_masks'),
        ]),
        (invert_t1w, ref_2_t1, [('out_file', 'fixed_image')]),
        (inputnode, t1_2_ref, [('bold_ref', 'reference_image')]),
        (invert_t1w, t1_2_ref, [('out_file', 'input_image')]),
        (ref_2_t1, t1_2_ref, [('forward_transforms', 'transforms')]),
        (ref_2_t1, transform_list, [('forward_transforms', 'in1')]),
        (inputnode, transform_list, [('t1_2_mni_reverse_transform', 'in2')]),
        (inputnode, atlas_2_ref, [('bold_ref', 'reference_image')]),
        (transform_list, atlas_2_ref, [('out', 'transforms')]),
        (atlas_2_ref, threshold_atlas, [('output_image', 'in_file')]),
        (threshold_atlas, fixed_image_masks, [('out_file', 'in2')]),
        (inputnode, syn, [('bold_ref', 'moving_image')]),
        (fixed_image_masks, syn, [('out', 'fixed_image_masks')]),
        (syn, outputnode, [('forward_transforms', 'out_warp')]),
        (syn, unwarp_ref, [('forward_transforms', 'transforms')]),
        (inputnode, unwarp_ref, [
            ('bold_ref', 'reference_image'),
            ('bold_ref', 'input_image'),
        ]),
        (unwarp_ref, outputnode, [
            ('output_image', 'out_reference'),
            ('output_image', 'out_reference_brain'),
        ]),
    ])  # fmt:skip
    if target == 'synb0':
        workflow.connect([(inputnode, syn, [('synthetic_b0', 'fixed_image')])])  # fmt:skip
    else:
        workflow.connect([(t1_2_ref, syn, [('output_image', 'fixed_image')])])  # fmt:skip

    return workflow
