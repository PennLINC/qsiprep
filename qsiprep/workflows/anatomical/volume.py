# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Many portions of this were copied from pre-apache fmriprep, but some are
# copied post-apache.
#
# Copyright The NiPreps Developers <nipreps@gmail.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# We support and encourage derived works from this project, please read
# about our expectations at
#
#     https://www.nipreps.org/community/licensing/
#
"""Anatomical reference preprocessing workflows.

Anatomical reference preprocessing workflows
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autofunction:: init_anat_preproc_wf
.. autofunction:: init_synthstrip_wf

"""

from dataclasses import replace

from nipype.interfaces import afni, ants, mrtrix3
from nipype.interfaces import utility as niu
from nipype.interfaces.ants import BrainExtraction, N4BiasFieldCorrection
from nipype.interfaces.base import traits
from nipype.pipeline import engine as pe
from niworkflows.engine.workflows import LiterateWorkflow as Workflow
from niworkflows.interfaces.images import TemplateDimensions
from niworkflows.interfaces.nibabel import ApplyMask
from niworkflows.interfaces.reportlets.masks import ROIsPlot
from niworkflows.interfaces.reportlets.registration import SimpleBeforeAfterRPT

from ... import config
from ...data import load as load_data
from ...interfaces import Conform, DerivativesDataSink
from ...interfaces.anatomical import (
    CheckMergeAlignment,
    CheckT2wPlacement,
    DesaturateSkull,
    GetTemplate,
)
from ...interfaces.ants import AverageNormalizedImages, ImageMath
from ...interfaces.freesurfer import (
    FixHeaderSynthStrip,
    MockSynthSeg,
    PrepareSynthStripGrid,
    SynthSeg,
)
from ...interfaces.images import AnatomicalReportlet, SamplingGrid
from ...interfaces.itk import AffineToRigid, AssembleCompositeTransform, DisassembleTransform
from ...interfaces.niimath import Allineate, SkullStrip
from ...interfaces.niworkflows import RobustMNINormalizationRPT
from ...utils.gpu import gpu_enabled
from ...utils.misc import fix_multi_source_name, image_type_tags
from ...utils.spaces import NATIVE_FRAMES, templateflow_kwargs
from ..dwi.registration import init_rotation_search_wf

ANTS_VERSION = BrainExtraction().version or '<ver>'
FS_VERSION = '8.2.0'
#: Citation keys (boilerplate.bib) for the anatomical templates.
_TEMPLATE_CITATIONS = {'MNI152NLin2009cAsym': ' [@mni]'}


def _resample_interpolation():
    """Interpolation for the anatomical resamplings: Lanczos, or Linear under --sloppy.

    A 1 mm 193^3 resampling takes 8 s with LanczosWindowedSinc and 2 s with Linear on one
    thread, and there are eight of them per subject.
    """
    return 'Linear' if config.execution.sloppy else 'LanczosWindowedSinc'


def _label_interpolation():
    """Interpolation for label and mask resamplings: MultiLabel, or NearestNeighbor under --sloppy.

    MultiLabel smooths every label before voting and took 28 s per 1 mm volume in the sloppy
    runs; nearest neighbour takes 2 s.
    """
    return 'NearestNeighbor' if config.execution.sloppy else 'MultiLabel'


def _get_first(in_list):
    if isinstance(in_list, list | tuple):
        return in_list[0]
    return in_list


def _spec_node_label(spec) -> str:
    """Return the node-name fragment identifying one requested output space.

    ``fullname`` alone is not unique: ``MNI152NLin2009cAsym:res-1`` and
    ``MNI152NLin2009cAsym:res-2`` share it, and nipype refuses duplicate node
    names. Specs carrying a resolution get it appended; a bare template keeps the
    historical label so cached working directories still match.
    """
    label = spec.fullname.replace('+', '')
    if spec.resolution is not None:
        return f'{label}res{spec.resolution.label}'
    return label


def _is_default_mni(spec) -> bool:
    """Check for a bare ``MNI152NLin2009cAsym``, which keeps its legacy node names."""
    return spec.space == 'MNI152NLin2009cAsym' and spec.resolution is None


#  pylint: disable=R0914
def init_anat_preproc_wf(
    num_anat_images,
    num_additional_t2ws,
    has_rois,
    output_spaces,
    acpc_anchor,
    do_biascorr=True,
    t2w_do_biascorr=True,
    t2w_anchors=None,
    precomputed=None,
    name='anat_preproc_wf',
):
    r"""Build a workflow that runs the anatomical preprocessing stages of qsiprep.

    This includes:

     - Creation of a structural template (AC-PC aligned)
     - Skull-stripping and bias correction
     - Tissue segmentation
     - Normalization

    With ``precomputed`` (an sMRIPrep-style anatomical reference, see
    :func:`~qsiprep.utils.bids.collect_anatomical_derivatives`), the reference,
    its brain mask and its registrations to templates are taken from the
    derivatives instead (see :func:`init_precomputed_anat_wf` and
    :func:`init_precomputed_normalization_wf`). The reference is still segmented
    with SynthSeg, and templates the derivatives do not cover are registered as
    usual.

    .. workflow::
        :graph2use: orig
        :simple_form: yes

        from qsiprep.workflows.anatomical import init_anat_preproc_wf

        wf = init_anat_preproc_wf(
            num_anat_images=1,
            num_additional_t2ws=0,
            has_rois=False,
        )

    Parameters
    ----------
    num_anat_images : int
        Number of anatomical images available in the chosen modality
    num_additional_t2ws : int
        If anat modality is T1w and there are available T2ws that can be
        used by DRBUDDI, how many are there?
    has_rois : bool
        Are there lesion ROI files?
    output_spaces : :obj:`list` of :class:`~qsiprep.utils.spaces.SpaceSpec`
        Every requested output space, with cohorts already resolved.
    acpc_anchor : :class:`~qsiprep.utils.spaces.SpaceSpec`
        The template that anchors ACPC alignment and the output grid's bounding box.
    do_biascorr : bool, optional
        Whether to apply N4 bias correction to the T1w(?) or not. Default is True.
    t2w_do_biascorr : bool, optional
        Whether to apply N4 bias correction to the T2w or not. Default is True.
    t2w_anchors : list of tuple of str, optional
        For each additional T2w, the T1w images from its session, which
        initialize the registration of the T2w reference (see
        :func:`init_t2w_preproc_wf`). Ignored with ``precomputed``.
    precomputed : dict, optional
        A precomputed anatomical reference, as returned by
        :func:`~qsiprep.utils.bids.collect_anatomical_derivatives`. Only with
        ``--anat-modality T1w``.
    name : str, optional
        Name of workflow (default: ``anat_preproc_wf``)

    Inputs
    ------
    t1w
        List of T1-weighted structural images
    t2w
        List of T2-weighted structural images
    roi
        A mask to exclude regions during standardization (as list)
    subjects_dir
        FreeSurfer SUBJECTS_DIR

    Outputs
    -------
    t1_preproc
        Bias-corrected structural template, defining T1w space
    t1_brain
        Skull-stripped ``t1_preproc``
    t1_mask
        Mask of the skull-stripped template image
    t1_seg
        Segmentation of preprocessed structural image, including
        gray-matter (GM), white-matter (WM) and cerebrospinal fluid (CSF)
    t1_tpms
        List of tissue probability maps in T1w space
    t2_preproc
        List of preprocessed t2w files
    t1_2_mni
        T1w template, normalized to MNI space
    t1_2_mni_forward_transform
        ANTs-compatible affine-and-warp transform file
    t1_2_mni_reverse_transform
        ANTs-compatible affine-and-warp transform file (inverse)
    to_template_affine_transform
        The full affine to the anatomical template that ``acpc_transform``
        (its rigid component) was extracted from. Maps the pre-AC-PC
        anatomical reference; compose with ``acpc_inv_transform`` to map
        AC-PC space linearly into the template space (used by SyNb0).
    acpc_grid_template
        The AC-PC anchor template in LPS, whose field of view the ACPC DWI grids
        are built on
    acpc_anat_grid
        The anchor template's field of view at the anatomical's own voxel size: the
        grid the written ACPC anatomicals are on
    anat_preproc, anat_brain, anat_mask, anat_dseg
        The bias-corrected anatomical reference, its brain, brain mask and
        segmentation, in the anatomical frame before AC-PC alignment
    """
    anat_modality = config.workflow.anat_modality
    dwi_only = anat_modality == 'none'

    workflow = Workflow(name=name)
    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=['t1w', 't2w', 'roi', 'subjects_dir', 'subject_id'],
        ),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                't1_preproc',
                't2_preproc',
                't1_brain',
                't1_mask',
                't1_seg',
                't1_aseg',
                't1_aparc',
                't1_2_mni',
                't1_2_mni_forward_transform',
                't1_2_mni_reverse_transform',
                't2w_unfatsat',
                'segmentation_qc',
                'template_transforms',
                'acpc_transform',
                'acpc_inv_transform',
                'acpc_grid_template',
                'acpc_anat_grid',
                'anat_preproc',
                'anat_brain',
                'anat_mask',
                'anat_dseg',
                'standard_forward_transforms',
                'standard_reverse_transforms',
                'standard_template_lps',
                'to_template_affine_transform',
            ]
        ),
        name='outputnode',
    )

    get_template = pe.Node(
        GetTemplate(
            anatomical_contrast=anat_modality,
            **templateflow_kwargs(acpc_anchor),
        ),
        name='get_template_image',
        run_without_submitting=True,
    )
    anchor_lps_wf = init_template_lps_wf(name='anchor_lps_wf')

    # The DWI grids are built per output in init_single_subject_wf, where each
    # output's runs are known; they all take their ACPC field of view from here.
    workflow.connect([
        (get_template, anchor_lps_wf, [
            ('template_file', 'inputnode.template_file'),
            ('mask_file', 'inputnode.mask_file'),
        ]),
        (anchor_lps_wf, outputnode, [('outputnode.template_lps', 'acpc_grid_template')]),
    ])  # fmt:skip

    if dwi_only:
        config.loggers.workflow.info(
            'No anatomical scans will be processed! Visual reports will show template masks.'
        )
        workflow.connect([
            (anchor_lps_wf, outputnode, [
                ('outputnode.template_lps', 't1_brain'),
                ('outputnode.mask_lps', 't1_mask'),
                ('outputnode.mask_lps', 't1_seg'),
            ]),
        ])  # fmt:skip

        reorient_tpl_to_lps = pe.Node(
            afni.Resample(orientation='RAI', outputtype='NIFTI_GZ'),
            name='reorient_tpl_to_lps',
        )
        workflow.connect([
            (get_template, reorient_tpl_to_lps, [('template_file', 'in_file')]),
            (reorient_tpl_to_lps, outputnode, [('out_file', 't1_preproc')]),
        ])  # fmt:skip

        workflow.add_nodes([inputnode])
        return workflow

    if precomputed and anat_modality != 'T1w':
        raise ValueError(
            'A precomputed anatomical reference can only be used with --anat-modality T1w.',
        )

    contrast = anat_modality[:-1]
    desc = """

#### Anatomical data preprocessing

"""
    if precomputed:
        # The derivatives replace the merge, N4 and SynthStrip. A T2w registration
        # anchored on the T1w merge would rely on QSIPrep's own merge transforms.
        t2w_anchors = None
        source = precomputed.get('generated_by') or 'a precomputed anatomical workflow'
        desc += f"""\
The preprocessed {contrast}-weighted ({contrast}w) reference and its brain mask were taken from
existing derivatives computed with *{source}*, and used as the anatomical reference
throughout preprocessing.
"""
    else:
        desc += (
            f"""\
A total of {num_anat_images} {contrast}-weighted ({contrast}w) images were found in the input
BIDS dataset.
"""
            if num_anat_images > 1
            else f"""\
The {contrast}-weighted ({contrast}w) image was used as the anatomical reference throughout
preprocessing.
"""
        )

    if do_biascorr and not precomputed:
        image = 'Each image was' if num_anat_images > 1 else 'It was'
        desc += (
            f'{image} corrected for intensity nonuniformity with `N4BiasFieldCorrection` '
            f'(*ANTs* {ANTS_VERSION}) [@n4]. '
        )

    # Do some padding to prevent memory issues in the synth workflows
    pad_anat_reference_wf = init_dl_prep_wf()

    if precomputed:
        # One workflow stands in for both the reference and the skull stripping: it
        # has the output ports of both, so everything downstream connects unchanged.
        anat_reference_wf = init_precomputed_anat_wf(precomputed)
        synthstrip_anat_wf = anat_reference_wf
    else:
        # Ensure there is 1 and only 1 anatomical reference
        anat_reference_wf = init_anat_template_wf(
            num_images=num_anat_images,
            do_biascorr=do_biascorr,
        )

        # Skull strip the anatomical reference
        synthstrip_anat_wf = init_synthstrip_wf(
            unfatsat=anat_modality == 'T2w',
            name='synthstrip_anat_wf',
        )
        workflow.connect([
            (pad_anat_reference_wf, synthstrip_anat_wf, [
                ('outputnode.padded_image', 'inputnode.padded_image'),
            ]),
            (anat_reference_wf, synthstrip_anat_wf, [
                ('outputnode.template', 'inputnode.original_image'),
            ]),
        ])  # fmt:skip

    # The mask that restricts the nonlinear registration to the template.
    # May be set to exclude CSF. Only used for normalization.
    # Discarded after use.
    normalization_mask_buffer = pe.Node(
        niu.IdentityInterface(fields=['brain_mask']),
        name='normalization_mask_buffer',
    )
    if config.workflow.force_nocsf_synthstrip:
        synthstrip_anat_nocsf_wf = init_synthstrip_wf(
            no_csf=True,
            name='synthstrip_anat_nocsf_wf',
        )
        workflow.connect([
            (pad_anat_reference_wf, synthstrip_anat_nocsf_wf, [
                ('outputnode.padded_image', 'inputnode.padded_image'),
            ]),
            (anat_reference_wf, synthstrip_anat_nocsf_wf, [
                ('outputnode.template', 'inputnode.original_image'),
            ]),
            (synthstrip_anat_nocsf_wf, normalization_mask_buffer, [
                ('outputnode.brain_mask', 'brain_mask'),
            ]),
        ])  # fmt:skip
    else:
        workflow.connect([
            (synthstrip_anat_wf, normalization_mask_buffer, [
                ('outputnode.brain_mask', 'brain_mask'),
            ]),
        ])  # fmt:skip

    # The padded reference feeds SynthStrip and SynthSeg only
    if not (precomputed or {}).get('anat_aseg') or config.workflow.force_nocsf_synthstrip:
        workflow.connect([
            (anat_reference_wf, pad_anat_reference_wf, [
                ('outputnode.template', 'inputnode.image'),
            ]),
        ])  # fmt:skip

    # Segment the anatomical reference, unless the derivatives have a FreeSurfer
    # aseg of it, which has the labels SynthSeg writes. A tissue-class dseg in the
    # derivatives is used as the dseg; otherwise the dseg is made from the aseg.
    precomputed_aseg = (precomputed or {}).get('anat_aseg')
    precomputed_dseg = (precomputed or {}).get('anat_dseg')
    if precomputed_aseg:
        synthseg_anat_wf = anat_reference_wf
    else:
        synthseg_anat_wf = init_synthseg_wf()
        workflow.connect([
            (pad_anat_reference_wf, synthseg_anat_wf, [
                ('outputnode.padded_image', 'inputnode.padded_image'),
            ]),
            (anat_reference_wf, synthseg_anat_wf, [
                ('outputnode.template', 'inputnode.original_image'),
            ]),
            (synthseg_anat_wf, outputnode, [('outputnode.qc_file', 'segmentation_qc')]),
        ])  # fmt:skip

    # Synthstrip is used a lot elsewhere, so make boilerplate for the anatomy-specific
    # version here. TODO: get version number automatically
    if precomputed_aseg and precomputed_dseg:
        workflow.__postdesc__ = """\
The tissue-class segmentation and the *FreeSurfer* segmentation were taken from the
same derivatives. """
    elif precomputed_aseg:
        workflow.__postdesc__ = """\
The tissue-class segmentation was derived from the *FreeSurfer* segmentation in the
same derivatives. """
    elif precomputed_dseg:
        workflow.__postdesc__ = f"""\
The tissue-class segmentation was taken from the same derivatives, and the image was
segmented into regions with SynthSeg [@synthseg1; @synthseg2] from *FreeSurfer*
{FS_VERSION}. """
    elif precomputed:
        workflow.__postdesc__ = f"""\
The image was segmented with SynthSeg [@synthseg1; @synthseg2] from *FreeSurfer*
{FS_VERSION}. """
    else:
        workflow.__postdesc__ = f"""\
The brain was extracted from the {anat_modality} image with SynthStrip [@synthstrip], and the
image was segmented with SynthSeg [@synthseg1; @synthseg2], both from *FreeSurfer*
{FS_VERSION}. """
    if config.workflow.force_nocsf_synthstrip and precomputed:
        workflow.__postdesc__ += """\
A brain mask excluding CSF at the brain border (SynthStrip `--no-csf` [@synthstrip])
was used to restrict any nonlinear registration to a template that was estimated
here. """
    elif config.workflow.force_nocsf_synthstrip:
        workflow.__postdesc__ += """\
A second brain mask excluding CSF at the brain border (SynthStrip `--no-csf`)
was used to restrict the nonlinear registration to the template. """

    standard_specs = [spec for spec in output_spaces if spec.is_template]

    # The anchor's *nonlinear* component is only ever consumed by a standard-space
    # output or by fieldmap-less SDC, which warps its atlas prior into subject space
    # through t1_2_mni_reverse_transform. With neither requested, antsRegistration
    # would run for nothing, so skip it.
    #
    # `sdc_anat_reference` replaced the old `use_syn_sdc` flag. Any value other than
    # 'none' means an anatomical-derived fieldmap-less reference may be built, so the
    # transform is kept -- deliberately conservative, because a missing transform
    # fails at run time while a redundant registration only costs time.
    needs_nonlinear = bool(standard_specs) or config.workflow.sdc_anat_reference != 'none'
    if not needs_nonlinear:
        config.loggers.workflow.info(
            'No standard output space was requested and SyN-SDC is off: skipping the '
            'anatomical nonlinear normalization.'
        )

    # Perform registrations. This one anchors ACPC alignment: its rigid component
    # becomes acpc_transform/acpc_inv_transform, used throughout for every
    # ACPC-space anatomical output, regardless of which (if any) standard spaces
    # were requested. With a precomputed registration to the anchor, the rigid
    # component comes from that registration's affine instead.
    precomputed_transforms = (precomputed or {}).get('transforms', {})
    precomputed_source = (precomputed or {}).get('generated_by')
    if acpc_anchor.fullname in precomputed_transforms:
        anat_normalization_wf = init_precomputed_normalization_wf(
            acpc_anchor,
            precomputed_transforms[acpc_anchor.fullname],
            nonlinear=needs_nonlinear,
            generated_by=precomputed_source,
        )
    else:
        if precomputed:
            config.loggers.workflow.info(
                'The precomputed derivatives have no transform to %s, the template that '
                'anchors AC-PC alignment: registering the precomputed reference to it.',
                acpc_anchor.fullname,
            )
        anat_normalization_wf = init_anat_normalization_wf(
            acpc_anchor,
            has_rois=has_rois,
            nonlinear=needs_nonlinear,
        )

    # One nonlinear normalization per template and cohort, not per requested
    # resolution: a res- label changes only the grid the template was fetched on,
    # not where the registration lands, so two labels of one template share a
    # registration and differ only in the grid derivatives are resampled onto. No
    # standard space requested means no normalization runs. The anchor's own
    # normalization is always built, so it seeds the cache.
    # Resampling into the anchor's ACPC frame. These are declared here, above the
    # standard-space fan-out, because that loop connects from them: workflow.connect
    # evaluates immediately, so a declaration further down would be an
    # UnboundLocalError for every non-anchor space.
    rigid_acpc_resample_brain = pe.Node(
        ants.ApplyTransforms(
            input_image_type=0, float=True, interpolation=_resample_interpolation()
        ),
        name='rigid_acpc_resample_brain',
    )
    rigid_acpc_resample_head = pe.Node(
        ants.ApplyTransforms(
            input_image_type=0, float=True, interpolation=_resample_interpolation()
        ),
        name='rigid_acpc_resample_head',
    )
    rigid_acpc_resample_unfatsat = pe.Node(
        ants.ApplyTransforms(
            input_image_type=0, float=True, interpolation=_resample_interpolation()
        ),
        name='rigid_acpc_resample_unfatsat',
    )
    rigid_acpc_resample_aseg = pe.Node(
        ants.ApplyTransforms(input_image_type=0, float=True, interpolation=_label_interpolation()),
        name='rigid_acpc_resample_aseg',
    )
    rigid_acpc_resample_mask = pe.Node(
        ants.ApplyTransforms(input_image_type=0, float=True, interpolation=_label_interpolation()),
        name='rigid_acpc_resample_mask',
    )

    # The non-anchor normalizations restrict their nonlinear stage with the same
    # mask as the anchor's, resampled into the ACPC frame they work in. Under
    # --force no-csf-synthstrip that is the --no-csf mask, not the ACPC brain mask,
    # and it is resampled only once a non-anchor normalization needs it.
    rigid_acpc_resample_nonlinear_mask = (
        None if config.workflow.force_nocsf_synthstrip else rigid_acpc_resample_mask
    )

    if has_rois:
        # Resampled once here rather than inside each normalization: with
        # moving_is_acpc the per-space workflows no longer estimate the rigid
        # transform that resampling needs.
        rigid_acpc_resample_roi = pe.Node(
            ants.ApplyTransforms(
                input_image_type=0, float=True, interpolation=_label_interpolation()
            ),
            name='rigid_acpc_resample_roi',
        )
        workflow.connect([
            (inputnode, rigid_acpc_resample_roi, [('roi', 'input_image')]),
            (anchor_lps_wf, rigid_acpc_resample_roi, [
                ('outputnode.template_lps', 'reference_image'),
            ]),
            (anat_normalization_wf, rigid_acpc_resample_roi, [
                ('outputnode.to_template_rigid_transform', 'transforms'),
            ]),
        ])  # fmt:skip

    # Registrations are shared per template+cohort; the fetched grid is per spec,
    # because two res- labels of one template land in the same place but are
    # resampled onto different grids. Both caches feed one record per spec, in
    # standard_specs order, so the transform list and the grid list below cannot be
    # assembled independently and drift out of alignment.
    registrations = {acpc_anchor.fullname: anat_normalization_wf}
    lps_chains = {str(acpc_anchor): anchor_lps_wf}

    def _lps_chain(chain_spec):
        """Fetch one template grid and reorient it to LPS+, once per spec."""
        chain = lps_chains.get(str(chain_spec))
        if chain is None:
            chain_label = _spec_node_label(chain_spec)
            get_std_template = pe.Node(
                GetTemplate(anatomical_contrast=anat_modality, **templateflow_kwargs(chain_spec)),
                name=f'get_template_{chain_label}',
                run_without_submitting=True,
            )
            chain = init_template_lps_wf(name=f'template_lps_{chain_label}_wf')
            workflow.connect([
                (get_std_template, chain, [
                    ('template_file', 'inputnode.template_file'),
                    ('mask_file', 'inputnode.mask_file'),
                ]),
            ])  # fmt:skip
            lps_chains[str(chain_spec)] = chain
        return chain

    per_spec = []
    for spec in standard_specs:
        std_lps_wf = _lps_chain(spec)

        norm_wf = registrations.get(spec.fullname)
        if norm_wf is None and spec.fullname in precomputed_transforms:
            # The derivatives already registered the reference to this template:
            # chain that registration after the anchor's ACPC transform.
            registration_spec = replace(spec, resolution=None)
            reg_lps_wf = _lps_chain(registration_spec)
            norm_wf = init_precomputed_normalization_wf(
                spec,
                precomputed_transforms[spec.fullname],
                moving_is_acpc=True,
                generated_by=precomputed_source,
                name=f'anat_normalization_{_spec_node_label(registration_spec)}_wf',
            )
            registrations[spec.fullname] = norm_wf
            workflow.connect([
                (reg_lps_wf, norm_wf, [
                    ('outputnode.template_lps', 'inputnode.template_image'),
                    ('outputnode.mask_lps', 'inputnode.template_mask'),
                ]),
                (anat_normalization_wf, norm_wf, [
                    ('outputnode.to_template_rigid_transform', 'inputnode.acpc_transform'),
                    ('outputnode.from_template_rigid_transform', 'inputnode.acpc_inv_transform'),
                ]),
                (rigid_acpc_resample_head, norm_wf, [
                    ('output_image', 'inputnode.anatomical_reference'),
                ]),
            ])  # fmt:skip
        elif norm_wf is None:
            # Register to the default resolution; a res- label only picks the grid
            registration_spec = replace(spec, resolution=None)
            reg_lps_wf = _lps_chain(registration_spec)
            if rigid_acpc_resample_nonlinear_mask is None:
                rigid_acpc_resample_nonlinear_mask = pe.Node(
                    ants.ApplyTransforms(
                        input_image_type=0, float=True, interpolation=_label_interpolation()
                    ),
                    name='rigid_acpc_resample_nonlinear_mask',
                )
                workflow.connect([
                    (normalization_mask_buffer, rigid_acpc_resample_nonlinear_mask, [
                        ('brain_mask', 'input_image'),
                    ]),
                    (anchor_lps_wf, rigid_acpc_resample_nonlinear_mask, [
                        ('outputnode.template_lps', 'reference_image'),
                    ]),
                    (anat_normalization_wf, rigid_acpc_resample_nonlinear_mask, [
                        ('outputnode.to_template_rigid_transform', 'transforms'),
                    ]),
                ])  # fmt:skip
            norm_wf = init_anat_normalization_wf(
                spec,
                has_rois=has_rois,
                moving_is_acpc=True,
                name=f'anat_normalization_{_spec_node_label(registration_spec)}_wf',
            )
            registrations[spec.fullname] = norm_wf
            workflow.connect([
                (reg_lps_wf, norm_wf, [
                    ('outputnode.template_lps', 'inputnode.template_image'),
                    ('outputnode.mask_lps', 'inputnode.template_mask'),
                ]),
                # ACPC-frame inputs, not the raw reference: this workflow no longer
                # estimates its own rigid alignment, so what it is given defines the
                # frame its composite maps from.
                (rigid_acpc_resample_mask, norm_wf, [
                    ('output_image', 'inputnode.brain_mask'),
                ]),
                (rigid_acpc_resample_nonlinear_mask, norm_wf, [
                    ('output_image', 'inputnode.nonlinear_brain_mask'),
                ]),
                (rigid_acpc_resample_head, norm_wf, [
                    ('output_image', 'inputnode.anatomical_reference'),
                ]),
            ])  # fmt:skip
            if has_rois:
                workflow.connect([
                    (rigid_acpc_resample_roi, norm_wf, [('output_image', 'inputnode.roi')]),
                ])  # fmt:skip

        per_spec.append((spec, norm_wf, std_lps_wf))

    if standard_specs:
        merge_std_forward_transforms = pe.Node(
            niu.Merge(len(standard_specs)), name='merge_std_forward_transforms'
        )
        merge_std_reverse_transforms = pe.Node(
            niu.Merge(len(standard_specs)), name='merge_std_reverse_transforms'
        )
        # One normalization reportlet per standard space, in the same order as
        # standard_specs, so init_anat_reports_wf can hand each back to its own
        # ds_report_t1_2_* sink.
        merge_std_reports = pe.Node(niu.Merge(len(standard_specs)), name='merge_std_reports')
        # The grid each space's derivatives are resampled onto, in the same order.
        # init_anat_derivatives_wf selects by index, so slot N here must be the
        # template slot N of merge_std_forward_transforms was registered against.
        merge_std_template_lps = pe.Node(
            niu.Merge(len(standard_specs)), name='merge_std_template_lps'
        )
        for index, (_, norm_wf, std_lps_wf) in enumerate(per_spec, start=1):
            workflow.connect([
                (norm_wf, merge_std_forward_transforms, [
                    ('outputnode.to_template_nonlinear_transform', f'in{index}'),
                ]),
                (norm_wf, merge_std_reverse_transforms, [
                    ('outputnode.from_template_nonlinear_transform', f'in{index}'),
                ]),
                (norm_wf, merge_std_reports, [
                    ('outputnode.out_report', f'in{index}'),
                ]),
                (std_lps_wf, merge_std_template_lps, [
                    ('outputnode.template_lps', f'in{index}'),
                ]),
            ])  # fmt:skip
        workflow.connect([
            (merge_std_forward_transforms, outputnode, [('out', 'standard_forward_transforms')]),
            (merge_std_reverse_transforms, outputnode, [('out', 'standard_reverse_transforms')]),
            (merge_std_template_lps, outputnode, [('out', 'standard_template_lps')]),
        ])  # fmt:skip

    in_lut = str(load_data('FreeSurferColorLUT.txt'))
    in_config = str(load_data('FreeSurfer2dseg.txt'))
    acpc_aseg_to_dseg = pe.Node(
        mrtrix3.LabelConvert(
            in_lut=in_lut,
            in_config=in_config,
            out_file='acpc_dseg.nii.gz',
        ),
        name='acpc_aseg_to_dseg',
    )

    if precomputed_dseg:
        rigid_acpc_resample_dseg = pe.Node(
            ants.ApplyTransforms(
                input_image_type=0,
                float=True,
                interpolation=_label_interpolation(),
            ),
            name='rigid_acpc_resample_dseg',
        )
        workflow.connect([
            (anat_reference_wf, rigid_acpc_resample_dseg, [('outputnode.dseg', 'input_image')]),
            (anchor_lps_wf, rigid_acpc_resample_dseg, [
                ('outputnode.template_lps', 'reference_image'),
            ]),
            (anat_normalization_wf, rigid_acpc_resample_dseg, [
                ('outputnode.to_template_rigid_transform', 'transforms'),
            ]),
            (rigid_acpc_resample_dseg, outputnode, [('output_image', 't1_seg')]),
        ])  # fmt:skip
    else:
        workflow.connect([
            (rigid_acpc_resample_aseg, acpc_aseg_to_dseg, [('output_image', 'in_file')]),
            (acpc_aseg_to_dseg, outputnode, [('out_file', 't1_seg')]),
        ])  # fmt:skip

    # What to do about T2ws?
    if anat_modality == 'T2w':
        workflow.connect([
            (synthstrip_anat_wf, rigid_acpc_resample_unfatsat, [
                ('outputnode.unfatsat', 'input_image'),
            ]),
            (anat_normalization_wf, rigid_acpc_resample_unfatsat, [
                ('outputnode.to_template_rigid_transform', 'transforms'),
            ]),
            (anchor_lps_wf, rigid_acpc_resample_unfatsat, [
                ('outputnode.template_lps', 'reference_image'),
            ]),
            (rigid_acpc_resample_unfatsat, outputnode, [('output_image', 't2w_unfatsat')]),
            (rigid_acpc_resample_head, outputnode, [('output_image', 't2_preproc')]),
        ])  # fmt:skip
    elif num_additional_t2ws > 0:
        t2w_preproc_wf = init_t2w_preproc_wf(
            num_t2ws=num_additional_t2ws,
            t2w_anchors=t2w_anchors,
            do_biascorr=t2w_do_biascorr,
            name='t2w_preproc_wf',
        )
        workflow.connect([
            (rigid_acpc_resample_brain, t2w_preproc_wf, [
                ('output_image', 'inputnode.t1_brain'),
            ]),
            (rigid_acpc_resample_mask, t2w_preproc_wf, [('output_image', 'inputnode.t1_mask')]),
            (anat_reference_wf, t2w_preproc_wf, [
                ('outputnode.valid_list', 'inputnode.anat_valid_list'),
                ('outputnode.template_transforms', 'inputnode.anat_template_transforms'),
            ]),
            (anat_normalization_wf, t2w_preproc_wf, [
                ('outputnode.to_template_rigid_transform', 'inputnode.acpc_transform'),
            ]),
            (inputnode, t2w_preproc_wf, [('t2w', 'inputnode.t2w_images')]),
            (t2w_preproc_wf, outputnode, [
                ('outputnode.t2_preproc', 't2_preproc'),
                ('outputnode.t2w_unfatsat', 't2w_unfatsat'),
            ]),
        ])  # fmt:skip

    seg2msks = pe.Node(niu.Function(function=_seg2msks), name='seg2msks')
    seg_rpt = pe.Node(ROIsPlot(colors=['r', 'magenta', 'b', 'g']), name='seg_rpt')
    anat_reports_wf = init_anat_reports_wf(output_spaces=output_spaces)

    workflow.connect([
        (inputnode, anat_reference_wf, [
            (anat_modality.lower(), 'inputnode.images'),
        ]),

        (anat_reference_wf, outputnode, [
            ('outputnode.template_transforms', 'anat_template_transforms'),
        ]),

        # Make AC-PC transform, do nonlinear registration if requested
        (inputnode, anat_normalization_wf, [('roi', 'inputnode.roi')]),
        (synthstrip_anat_wf, anat_normalization_wf, [
            ('outputnode.brain_mask', 'inputnode.brain_mask'),
        ]),
        (normalization_mask_buffer, anat_normalization_wf, [
            ('brain_mask', 'inputnode.nonlinear_brain_mask'),
        ]),
        (anat_reference_wf, anat_normalization_wf, [
            ('outputnode.bias_corrected', 'inputnode.anatomical_reference'),
        ]),
        (anchor_lps_wf, anat_normalization_wf, [
            ('outputnode.template_lps', 'inputnode.template_image'),
            ('outputnode.mask_lps', 'inputnode.template_mask'),
        ]),
        (anat_normalization_wf, outputnode, [
            ('outputnode.to_template_rigid_transform', 'acpc_transform'),
            ('outputnode.from_template_rigid_transform', 'acpc_inv_transform'),
            ('outputnode.to_template_affine_transform', 'to_template_affine_transform'),
            ('outputnode.to_template_nonlinear_transform', 't1_2_mni_forward_transform'),
            ('outputnode.from_template_nonlinear_transform', 't1_2_mni_reverse_transform'),
        ]),

        # Resampling
        (synthstrip_anat_wf, rigid_acpc_resample_brain, [
            ('outputnode.brain_image', 'input_image'),
        ]),
        (synthstrip_anat_wf, rigid_acpc_resample_mask, [('outputnode.brain_mask', 'input_image')]),
        (anat_reference_wf, rigid_acpc_resample_head, [
            ('outputnode.bias_corrected', 'input_image'),
        ]),
        (synthseg_anat_wf, rigid_acpc_resample_aseg, [('outputnode.aparc_image', 'input_image')]),
        (anchor_lps_wf, rigid_acpc_resample_brain, [
            ('outputnode.template_lps', 'reference_image'),
        ]),
        (anchor_lps_wf, rigid_acpc_resample_mask, [
            ('outputnode.template_lps', 'reference_image'),
        ]),
        (anchor_lps_wf, rigid_acpc_resample_head, [
            ('outputnode.template_lps', 'reference_image'),
        ]),
        (anchor_lps_wf, rigid_acpc_resample_aseg, [
            ('outputnode.template_lps', 'reference_image'),
        ]),
        (anat_normalization_wf, rigid_acpc_resample_brain, [
            ('outputnode.to_template_rigid_transform', 'transforms'),
        ]),
        (anat_normalization_wf, rigid_acpc_resample_mask, [
            ('outputnode.to_template_rigid_transform', 'transforms'),
        ]),
        (anat_normalization_wf, rigid_acpc_resample_head, [
            ('outputnode.to_template_rigid_transform', 'transforms'),
        ]),
        (anat_normalization_wf, rigid_acpc_resample_aseg, [
            ('outputnode.to_template_rigid_transform', 'transforms'),
        ]),
        (rigid_acpc_resample_brain, outputnode, [('output_image', 't1_brain')]),
        (rigid_acpc_resample_mask, outputnode, [('output_image', 't1_mask')]),
        (rigid_acpc_resample_head, outputnode, [('output_image', 't1_preproc')]),
        (rigid_acpc_resample_aseg, outputnode, [('output_image', 't1_aseg')]),

        # Reports
        (outputnode, seg2msks, [('t1_seg', 'in_file')]),
        (seg2msks, seg_rpt, [('out', 'in_rois')]),
        (outputnode, seg_rpt, [
            ('t1_mask', 'in_mask'),
            ('t1_preproc', 'in_file'),
        ]),
        (inputnode, anat_reports_wf, [
            ((anat_modality.lower(), fix_multi_source_name,
              config.workflow.subject_anatomical_reference == 'sessionwise',
              anat_modality),
             'inputnode.source_file'),
            (anat_modality.lower(), 'inputnode.anat_list'),
        ]),
        (anat_reference_wf, anat_reports_wf, [
            ('outputnode.valid_list', 'inputnode.valid_list'),
        ]),
        (anchor_lps_wf, anat_reports_wf, [
            ('outputnode.template_lps', 'inputnode.reference_image'),
        ]),
        (seg_rpt, anat_reports_wf, [('out_report', 'inputnode.seg_report')]),
    ])  # fmt:skip

    if standard_specs:
        workflow.connect([
            (merge_std_reports, anat_reports_wf, [('out', 'inputnode.t1_2_mni_reports')]),
        ])  # fmt:skip

    # The anatomical frame before AC-PC alignment, for anat and dwiref outputs
    workflow.connect([
        (anat_reference_wf, outputnode, [('outputnode.bias_corrected', 'anat_preproc')]),
        (synthstrip_anat_wf, outputnode, [
            ('outputnode.brain_image', 'anat_brain'),
            ('outputnode.brain_mask', 'anat_mask'),
        ]),
    ])  # fmt:skip
    write_native_anat = any(spec.space in NATIVE_FRAMES for spec in output_spaces)
    if write_native_anat and precomputed_dseg:
        workflow.connect([(anat_reference_wf, outputnode, [('outputnode.dseg', 'anat_dseg')])])
    elif write_native_anat:
        anat_aseg_to_dseg = pe.Node(
            mrtrix3.LabelConvert(
                in_lut=in_lut,
                in_config=in_config,
                out_file='anat_dseg.nii.gz',
            ),
            name='anat_aseg_to_dseg',
        )
        workflow.connect([
            (synthseg_anat_wf, anat_aseg_to_dseg, [('outputnode.aparc_image', 'in_file')]),
            (anat_aseg_to_dseg, outputnode, [('out_file', 'anat_dseg')]),
        ])  # fmt:skip

    # The written ACPC anatomicals are at the anatomical's own voxel size, on the
    # anchor template's field of view (D9). They are resampled from the anatomical
    # frame in one step. The ACPC anatomicals on the outputnode, which DWI
    # processing registers to, stay on the anchor template's grid, so estimation
    # is unchanged.
    acpc_anat_grid = pe.Node(SamplingGrid(), name='acpc_anat_grid')
    written_acpc_preproc = pe.Node(
        ants.ApplyTransforms(
            input_image_type=0, float=True, interpolation=_resample_interpolation()
        ),
        name='written_acpc_preproc',
    )
    written_acpc_mask = pe.Node(
        ants.ApplyTransforms(input_image_type=0, float=True, interpolation=_label_interpolation()),
        name='written_acpc_mask',
    )
    written_acpc_aseg = pe.Node(
        ants.ApplyTransforms(input_image_type=0, float=True, interpolation=_label_interpolation()),
        name='written_acpc_aseg',
    )
    if precomputed_dseg:
        written_acpc_dseg = pe.Node(
            ants.ApplyTransforms(
                input_image_type=0,
                float=True,
                interpolation=_label_interpolation(),
            ),
            name='written_acpc_dseg',
        )
        written_dseg_port = 'output_image'
        workflow.connect([
            (anat_reference_wf, written_acpc_dseg, [('outputnode.dseg', 'input_image')]),
        ])  # fmt:skip
    else:
        written_acpc_dseg = pe.Node(
            mrtrix3.LabelConvert(
                in_lut=in_lut,
                in_config=in_config,
                out_file='acpc_dseg.nii.gz',
            ),
            name='written_acpc_dseg',
        )
        written_dseg_port = 'out_file'
        workflow.connect([
            (written_acpc_aseg, written_acpc_dseg, [('output_image', 'in_file')]),
        ])  # fmt:skip

    workflow.connect([
        (anchor_lps_wf, acpc_anat_grid, [('outputnode.template_lps', 'fixed_image')]),
        (anat_reference_wf, acpc_anat_grid, [('outputnode.bias_corrected', 'zooms_image')]),
        (acpc_anat_grid, outputnode, [('out_file', 'acpc_anat_grid')]),
        (anat_reference_wf, written_acpc_preproc, [('outputnode.bias_corrected', 'input_image')]),
        (synthstrip_anat_wf, written_acpc_mask, [('outputnode.brain_mask', 'input_image')]),
        (synthseg_anat_wf, written_acpc_aseg, [('outputnode.aparc_image', 'input_image')]),
    ])  # fmt:skip
    resampled_written = [written_acpc_preproc, written_acpc_mask, written_acpc_aseg]
    if precomputed_dseg:
        resampled_written.append(written_acpc_dseg)

    for node in resampled_written:
        workflow.connect([
            (acpc_anat_grid, node, [('out_file', 'reference_image')]),
            (anat_normalization_wf, node, [
                ('outputnode.to_template_rigid_transform', 'transforms'),
            ]),
        ])  # fmt:skip

    anat_derivatives_wf = init_anat_derivatives_wf(
        output_spaces=output_spaces,
        has_t2w=num_additional_t2ws > 0,
    )

    workflow.connect([
        (anat_reference_wf, anat_derivatives_wf, [
            ('outputnode.valid_list', 'inputnode.source_files'),
            ('outputnode.bias_corrected', 'inputnode.anat_reference'),
        ]),
        (outputnode, anat_derivatives_wf, [
            ('anat_template_transforms', 'inputnode.t1_template_transforms'),
            ('acpc_transform', 'inputnode.t1_acpc_transform'),
            ('acpc_inv_transform', 'inputnode.t1_acpc_inv_transform'),
            ('standard_forward_transforms', 'inputnode.t1_std_forward_transforms'),
            ('standard_template_lps', 'inputnode.t1_std_template_lps'),
            ('standard_reverse_transforms', 'inputnode.t1_std_reverse_transforms'),
        ]),
        (written_acpc_preproc, anat_derivatives_wf, [('output_image', 'inputnode.t1_preproc')]),
        (written_acpc_mask, anat_derivatives_wf, [('output_image', 'inputnode.t1_mask')]),
        (written_acpc_dseg, anat_derivatives_wf, [(written_dseg_port, 'inputnode.t1_seg')]),
        (written_acpc_aseg, anat_derivatives_wf, [('output_image', 'inputnode.t1_aseg')]),
    ])  # fmt:skip

    if write_native_anat:
        workflow.connect([
            (outputnode, anat_derivatives_wf, [
                ('anat_preproc', 'inputnode.anat_preproc'),
                ('anat_mask', 'inputnode.anat_mask'),
                ('anat_dseg', 'inputnode.anat_dseg'),
            ]),
        ])  # fmt:skip

    if num_additional_t2ws > 0:
        # t2_preproc is the T2w (averaged when there are several) in ACPC; t2w_unfatsat
        # is the image DRBUDDI and unpile actually register to. They
        # are different images, so both are written. They exist only in ACPC, so
        # the written copies are moved onto the anatomical-resolution grid as is.
        written_t2_preproc = pe.Node(
            ants.ApplyTransforms(
                input_image_type=0,
                float=True,
                interpolation=_resample_interpolation(),
                transforms=['identity'],
            ),
            name='written_t2_preproc',
        )
        written_t2w_unfatsat = pe.Node(
            ants.ApplyTransforms(
                input_image_type=0,
                float=True,
                interpolation=_resample_interpolation(),
                transforms=['identity'],
            ),
            name='written_t2w_unfatsat',
        )
        workflow.connect([
            (inputnode, anat_derivatives_wf, [('t2w', 'inputnode.t2w_source_files')]),
            # From outputnode, not t2w_preproc_wf: with --anat-modality T2w the
            # T2w is the primary anatomical and t2w_preproc_wf does not exist.
            (outputnode, written_t2_preproc, [('t2_preproc', 'input_image')]),
            (outputnode, written_t2w_unfatsat, [('t2w_unfatsat', 'input_image')]),
            (acpc_anat_grid, written_t2_preproc, [('out_file', 'reference_image')]),
            (acpc_anat_grid, written_t2w_unfatsat, [('out_file', 'reference_image')]),
            (written_t2_preproc, anat_derivatives_wf, [
                ('output_image', 'inputnode.t2_preproc'),
            ]),
            (written_t2w_unfatsat, anat_derivatives_wf, [
                ('output_image', 'inputnode.t2w_unfatsat'),
            ]),
        ])  # fmt:skip

    workflow.__desc__ = desc
    return workflow


def init_t2w_preproc_wf(num_t2ws, t2w_anchors=None, do_biascorr=True, name='t2w_preproc_wf'):
    """Build a workflow that brings the T2w images into ACPC alongside a T1w reference.

    DRBUDDI and unpile use the result as their structural target. Several T2ws
    are first merged into one T2w reference the way the T1w images are (see
    :func:`init_anat_template_wf`, which follows
    ``--subject-anatomical-reference``): images of one contrast align with each
    other more closely than each of them does with the T1w. The T2w reference is
    then registered to the ACPC T1w brain. Each T2w is resampled into ACPC once,
    through its merge transform and that registration together, and the results
    are averaged there: resampling the merged reference instead would
    interpolate the T2ws a second time.

    A T1w and a T2w acquired in the same session share the head position, and
    the T1w merge has already found where that session's head is. When a T2w
    has a T1w from its own session (an anchor), the registration therefore
    starts from that T1w's transforms into ACPC, carried to the T2w reference
    by the T2w's own merge transform, so it only has to remove the motion
    between the two scans. Without an anchor it starts from an ``antsAI``
    search over rotations.

    The run stops if the result does not cover the T1w brain (see
    :class:`~qsiprep.interfaces.anatomical.CheckT2wPlacement`).

    .. workflow::
        :graph2use: orig
        :simple_form: yes

        from qsiprep.workflows.anatomical.volume import init_t2w_preproc_wf

        wf = init_t2w_preproc_wf(
            num_t2ws=2,
            t2w_anchors=[('sub-01_ses-01_T1w.nii.gz',), ()],
        )

    Parameters
    ----------
    num_t2ws : int
        Number of T2w images.
    t2w_anchors : list of tuple of str, optional
        For each T2w, in input order, the T1w images of its session (see
        :func:`qsiprep.utils.bids.same_session_images`). The first T2w the T2w
        reference kept that has a T1w the T1w template kept anchors the
        registration. ``None`` leaves it unanchored.
    do_biascorr : bool, optional
        Whether to apply N4 bias correction to the T2ws. Default is True.

    Inputs
    ------
    t2w_images
        List of T2w images
    t1_brain, t1_mask
        The skull-stripped ACPC T1w and its brain mask
    anat_valid_list, anat_template_transforms
        The T1w images the T1w template kept, and each one's transform from the
        template, in the same order
    acpc_transform
        The transform from ACPC to the T1w template

    Outputs
    -------
    t2_preproc
        The T2w, bias corrected, in ACPC (the average when there are several)
    t2w_unfatsat
        The T2w with the non-brain signal desaturated, in ACPC. A single T2w
        is desaturated before bias correction; the average of several is made
        of bias-corrected images.

    """
    if t2w_anchors is None:
        t2w_anchors = [()] * num_t2ws
    if len(t2w_anchors) != num_t2ws:
        raise ValueError(f'Got {len(t2w_anchors)} sets of T2w anchors for {num_t2ws} T2w images')
    anchored = any(t2w_anchors)

    workflow = Workflow(name=name)
    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                't2w_images',
                't1_brain',
                't1_mask',
                'anat_valid_list',
                'anat_template_transforms',
                'acpc_transform',
            ]
        ),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(fields=['t2_preproc', 't2w_unfatsat']),
        name='outputnode',
    )

    # One T2w reference, merged like the T1w images. It also provides boilerplate.
    t2w_template_wf = init_anat_template_wf(
        num_images=num_t2ws, do_biascorr=do_biascorr, contrast='T2w', name='t2w_template_wf'
    )
    workflow.__postdesc__ = (
        f'The T2w {"image" if num_t2ws == 1 else "reference"} was registered to the '
        'AC-PC-aligned T1w reference with an affine transform estimated by `antsRegistration`, '
    )
    if anchored:
        workflow.__postdesc__ += (
            'initialized by the transform of the T1w image from the same session.\n'
        )
    else:
        workflow.__postdesc__ += 'initialized by a global search over rotations with `antsAI`.\n'

    synthstrip_anat_wf = init_synthstrip_wf(
        do_padding=True, unfatsat=True, name='synthstrip_anat_wf'
    )

    settings = str(load_data('affine.json'))
    t2_brain_to_t1_brain = pe.Node(
        ants.Registration(from_file=settings),
        name='t2_brain_to_t1_brain',
        n_procs=config.nipype.omp_nthreads,
    )
    # The initialization below replaces the center-of-mass one from affine.json,
    # which the SyN fieldmap workflow still relies on
    t2_brain_to_t1_brain.inputs.initial_moving_transform_com = traits.Undefined

    if anchored:
        anchor_transforms = pe.Node(
            niu.Function(
                function=_anchor_transforms,
                input_names=[
                    't2w_images',
                    't2w_anchors',
                    't2w_valid_list',
                    't2w_template_transforms',
                    'anat_valid_list',
                    'anat_template_transforms',
                ],
                output_names=['session_transform', 't2w_transform'],
            ),
            name='anchor_transforms',
        )
        anchor_transforms.inputs.t2w_anchors = [list(anchors) for anchors in t2w_anchors]
        # antsRegistration applies the first-listed initial transform to an ACPC
        # point first: ACPC -> T1w template, then T1w template -> session T1w.
        # The T2w of that session shares the T1w's head position. With several
        # T2ws the moving image is their merge, so a third transform, inverted,
        # carries the point on: session T2w -> T2w reference.
        initial_transforms = pe.Node(
            niu.Merge(2 if num_t2ws == 1 else 3, ravel_inputs=True), name='initial_transforms'
        )
        workflow.connect([
            (inputnode, anchor_transforms, [
                ('t2w_images', 't2w_images'),
                ('anat_valid_list', 'anat_valid_list'),
                ('anat_template_transforms', 'anat_template_transforms'),
            ]),
            (t2w_template_wf, anchor_transforms, [
                ('outputnode.valid_list', 't2w_valid_list'),
                ('outputnode.template_transforms', 't2w_template_transforms'),
            ]),
            (inputnode, initial_transforms, [('acpc_transform', 'in1')]),
            (anchor_transforms, initial_transforms, [('session_transform', 'in2')]),
            (initial_transforms, t2_brain_to_t1_brain, [('out', 'initial_moving_transform')]),
        ])  # fmt:skip
        if num_t2ws > 1:
            t2_brain_to_t1_brain.inputs.invert_initial_moving_transform = [False, False, True]
            workflow.connect([
                (anchor_transforms, initial_transforms, [('t2w_transform', 'in3')]),
            ])  # fmt:skip
    else:
        rotation_search_wf = init_rotation_search_wf(transform='Rigid')
        workflow.connect([
            (synthstrip_anat_wf, rotation_search_wf, [
                ('outputnode.brain_image', 'inputnode.moving_image'),
            ]),
            (inputnode, rotation_search_wf, [('t1_brain', 'inputnode.fixed_image')]),
            (rotation_search_wf, t2_brain_to_t1_brain, [
                ('outputnode.initial_transform', 'initial_moving_transform'),
            ]),
        ])  # fmt:skip

    rigid_resample_mask = pe.Node(
        ants.ApplyTransforms(input_image_type=0, float=True, interpolation=_label_interpolation()),
        name='rigid_resample_mask',
    )
    check_placement = pe.Node(CheckT2wPlacement(), name='check_placement')

    workflow.connect([
        (inputnode, t2w_template_wf, [('t2w_images', 'inputnode.images')]),
        (t2w_template_wf, synthstrip_anat_wf, [
            ('outputnode.template', 'inputnode.original_image'),
        ]),
        (synthstrip_anat_wf, t2_brain_to_t1_brain, [('outputnode.brain_image', 'moving_image')]),
        (inputnode, t2_brain_to_t1_brain, [('t1_brain', 'fixed_image')]),
        (synthstrip_anat_wf, rigid_resample_mask, [('outputnode.brain_mask', 'input_image')]),
        (inputnode, rigid_resample_mask, [('t1_brain', 'reference_image')]),
        (t2_brain_to_t1_brain, rigid_resample_mask, [('forward_transforms', 'transforms')]),
        (inputnode, check_placement, [('t1_mask', 'anat_mask')]),
        (rigid_resample_mask, check_placement, [('output_image', 't2w_mask')]),
        (check_placement, outputnode, [
            ('out_file', 't2_preproc'),
            ('out_unfatsat', 't2w_unfatsat'),
        ]),
    ])  # fmt:skip

    if num_t2ws == 1:
        rigid_resample_t2w = pe.Node(
            ants.ApplyTransforms(
                input_image_type=0, float=True, interpolation=_resample_interpolation()
            ),
            name='rigid_resample_t2w',
        )
        rigid_resample_unfatsat = pe.Node(
            ants.ApplyTransforms(
                input_image_type=0, float=True, interpolation=_resample_interpolation()
            ),
            name='rigid_resample_unfatsat',
        )
        # nipype refuses two inline connection functions in series once it removes
        # the identity nodes between them, so _pick is the only one on this path
        workflow.connect([
            (inputnode, check_placement, [(('t2w_images', _pick, 0), 'source_file')]),
            (t2w_template_wf, rigid_resample_t2w, [
                ('outputnode.bias_corrected', 'input_image'),
            ]),
            (synthstrip_anat_wf, rigid_resample_unfatsat, [
                ('outputnode.unfatsat', 'input_image'),
            ]),
            (rigid_resample_t2w, check_placement, [('output_image', 'in_file')]),
            (rigid_resample_unfatsat, check_placement, [('output_image', 'in_unfatsat')]),
        ])  # fmt:skip
        for node in (rigid_resample_t2w, rigid_resample_unfatsat):
            workflow.connect([
                (inputnode, node, [('t1_brain', 'reference_image')]),
                (t2_brain_to_t1_brain, node, [('forward_transforms', 'transforms')]),
            ])  # fmt:skip
        return workflow

    check_placement.inputs.source_file = f'The reference of the {num_t2ws} T2w images'
    workflow.__postdesc__ += (
        'Each T2w image was resampled into AC-PC space in a single interpolation, through the '
        'transforms of both registrations, and the resampled images were averaged after '
        'each was divided by its mean.\n'
    )
    # antsApplyTransforms applies the last-listed transform to the image first:
    # the T2w's merge transform, then the reference's registration to ACPC
    t2w_to_acpc_transforms = pe.MapNode(
        niu.Merge(2, ravel_inputs=True), iterfield=['in2'], name='t2w_to_acpc_transforms'
    )
    rigid_resample_t2w = pe.MapNode(
        ants.ApplyTransforms(
            input_image_type=0, float=True, interpolation=_resample_interpolation()
        ),
        iterfield=['input_image', 'transforms'],
        name='rigid_resample_t2w',
    )
    # Each image is divided by its mean, as in the merge's own average, but the average is
    # not sharpened: this is the T2w that is written out and handed to distortion correction
    average_t2w = pe.Node(AverageNormalizedImages(dimension=3, normalize=2), name='average_t2w')
    desaturate_acpc_t2w = pe.Node(DesaturateSkull(), name='desaturate_acpc_t2w')
    workflow.connect([
        (t2_brain_to_t1_brain, t2w_to_acpc_transforms, [('forward_transforms', 'in1')]),
        (t2w_template_wf, t2w_to_acpc_transforms, [('outputnode.template_transforms', 'in2')]),
        (t2w_template_wf, rigid_resample_t2w, [('outputnode.merged_images', 'input_image')]),
        (t2w_to_acpc_transforms, rigid_resample_t2w, [('out', 'transforms')]),
        (inputnode, rigid_resample_t2w, [('t1_brain', 'reference_image')]),
        (rigid_resample_t2w, average_t2w, [('output_image', 'images')]),
        (average_t2w, desaturate_acpc_t2w, [('output_average_image', 'skulled_t2w_image')]),
        (rigid_resample_mask, desaturate_acpc_t2w, [('output_image', 'brain_mask_image')]),
        (average_t2w, check_placement, [('output_average_image', 'in_file')]),
        (desaturate_acpc_t2w, check_placement, [('desaturated_t2w', 'in_unfatsat')]),
    ])  # fmt:skip

    return workflow


def _pick(in_list, index):
    # nipype hands a one-item list over as the item itself
    if isinstance(in_list, str):
        in_list = [in_list]
    return in_list[index]


def _session_transform(anchors, valid_list, template_transforms):
    """Return the transform from the T1w template to the first anchor the template kept."""
    import os

    # nipype hands a one-item list over as the item itself
    if isinstance(valid_list, str):
        valid_list, template_transforms = [valid_list], [template_transforms]
    kept = [os.path.abspath(path) for path in valid_list]
    for anchor in anchors:
        if os.path.abspath(anchor) in kept:
            transform = template_transforms[kept.index(os.path.abspath(anchor))]
            return transform[0] if isinstance(transform, list | tuple) else transform
    raise RuntimeError(
        'None of the T1w images from this T2w session were kept for the T1w template: '
        + ', '.join(os.path.basename(anchor) for anchor in anchors)
    )


def _anchor_transforms(
    t2w_images,
    t2w_anchors,
    t2w_valid_list,
    t2w_template_transforms,
    anat_valid_list,
    anat_template_transforms,
):
    """Return the transforms that lead from the T1w template to the T2w reference.

    They pass through one session: the first T2w the T2w reference kept whose
    session has a T1w the T1w template kept. ``session_transform`` goes from the
    T1w template to that T1w, and ``t2w_transform`` from the T2w reference to
    that T2w, so it is applied inverted.
    """
    import os

    from qsiprep.workflows.anatomical.volume import _session_transform

    # nipype hands a one-item list over as the item itself
    if isinstance(t2w_images, str):
        t2w_images = [t2w_images]
    if isinstance(t2w_valid_list, str):
        t2w_valid_list, t2w_template_transforms = [t2w_valid_list], [t2w_template_transforms]
    anchors_of = {
        os.path.abspath(t2w): anchors for t2w, anchors in zip(t2w_images, t2w_anchors, strict=True)
    }
    for t2w, t2w_transform in zip(t2w_valid_list, t2w_template_transforms, strict=True):
        anchors = anchors_of.get(os.path.abspath(t2w))
        if not anchors:
            continue
        try:
            session_transform = _session_transform(
                anchors, anat_valid_list, anat_template_transforms
            )
        except RuntimeError:
            continue
        if isinstance(t2w_transform, list | tuple):
            t2w_transform = t2w_transform[0]
        return session_transform, t2w_transform
    raise RuntimeError(
        'No T2w image kept for the T2w reference has a T1w image from its session in the T1w '
        'template: ' + ', '.join(os.path.basename(t2w) for t2w in t2w_valid_list)
    )


def _dilate_mask(in_file, iterations=8):
    """Dilate a binary mask so it bounds the brain with slack.

    The mask is generated on one image but used as the fixed-image mask for
    registering every image to the template, so it has to tolerate the very
    between-image motion the registration exists to remove. Dilating is the cheap
    way to buy that tolerance: the goal is only to exclude face, jaw and neck, not
    to delineate the brain precisely.
    """
    from pathlib import Path

    import nibabel as nb
    import numpy as np
    from scipy import ndimage

    img = nb.load(in_file)
    data = np.asanyarray(img.dataobj) > 0
    dilated = ndimage.binary_dilation(data, iterations=int(iterations))
    out_file = str(Path.cwd() / 'dilated_mask.nii.gz')
    out = nb.Nifti1Image(dilated.astype('uint8'), img.affine, img.header)
    out.set_data_dtype('uint8')
    out.to_filename(out_file)
    return out_file


def anat_biascorrect_enabled(image_files=None):
    """Decide whether N4 bias correction should run on these anatomical images.

    ``--anat-biascorrect`` governs anatomicals only; ``--dwi-biascorrect``
    governs the DWIs and never reaches this path.

    ``auto`` inspects the ``ImageType`` and ``ImageTypeText`` metadata for ``NORM``,
    which is how Siemens (among others) flags that intensity normalization was
    already applied on the console. Console normalization does not necessarily
    remove the need for N4, which is why ``n4`` stays the default; ``auto`` and
    ``none`` are for deliberately skipping it.

    N4 is skipped only when EVERY input image is marked normalized. A mixed set
    still needs correction to be merged sensibly, and an image whose metadata is
    missing is treated as un-normalized -- the conservative direction, since
    running N4 unnecessarily is milder than skipping it when it was needed.
    """
    mode = config.workflow.anat_biascorrect or 'n4'
    if mode == 'n4':
        return True
    if mode == 'none':
        return False

    if not image_files:
        config.loggers.workflow.warning(
            '--anat-biascorrect auto: no anatomical files to inspect; running N4.'
        )
        return True
    layout = config.execution.layout
    if layout is None:
        config.loggers.workflow.warning(
            '--anat-biascorrect auto: no BIDS layout available; running N4.'
        )
        return True

    normalized = []
    for img in image_files:
        try:
            tags = image_type_tags(layout.get_metadata(img))
        except (OSError, ValueError, KeyError):
            tags = set()
        normalized.append('NORM' in tags)

    if all(normalized):
        config.loggers.workflow.info(
            '--anat-biascorrect auto: all %d anatomical image(s) are marked NORM in '
            'ImageType; skipping N4.',
            len(normalized),
        )
        return False
    if any(normalized):
        config.loggers.workflow.warning(
            '--anat-biascorrect auto: %d of %d anatomical images are marked NORM. '
            'Running N4 on all of them, since a mixed set cannot be merged '
            'consistently otherwise.',
            sum(normalized),
            len(normalized),
        )
    return True


def init_anat_template_wf(
    num_images, do_biascorr=True, contrast=None, name='anat_template_wf'
) -> Workflow:
    r"""Build a workflow that generates a canonically oriented structural template.

    This workflow generates a canonically oriented structural template from
    input anatomical images.

    .. workflow::
        :graph2use: orig
        :simple_form: yes

        from qsiprep.workflows.anatomical import init_anat_template_wf
        wf = init_anat_template_wf(num_images=1)

    Parameters
    ----------
    num_images : int
        Number of anatomical images
    do_biascorr : bool, optional
        Whether or not to apply N4 bias correction. Default is True.
    contrast : str, optional
        The contrast of the images, for the boilerplate. Default is
        ``--anat-modality``.

    Inputs
    ------
    anatomical_images
        List of structural images

    Outputs
    -------
    template
        Structural template, defining T1w space
    template_transforms
        List of affine transforms from ``template`` to original images
    merged_images
        The images that entered the merge (conformed, and bias corrected if
        requested), in the order of ``template_transforms``. Only with several
        images.
    out_report
        Conformation report
    """
    from ..dwi.hmc import init_b0_hmc_wf

    workflow = Workflow(name=name)
    contrast = contrast or config.workflow.anat_modality

    if num_images > 1:
        workflow.__desc__ = f"""\
A {contrast} reference was computed from the {num_images} {contrast} images, after
intensity nonuniformity correction, by registering them with `antsRegistration`
(*ANTs* {ANTS_VERSION}) [@ants], starting from an alignment of their centers of mass.
""".format(
            contrast=contrast,
            num_images=num_images,
            ants_ver=BrainExtraction().version or '<ver>',
        )

    inputnode = pe.Node(niu.IdentityInterface(fields=['images']), name='inputnode')
    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'template',
                'bias_corrected',
                'valid_list',
                'template_transforms',
                'merged_images',
                'out_report',
            ]
        ),
        name='outputnode',
    )

    omp_nthreads = config.nipype.omp_nthreads

    # 0. Prepare anatomical image(s)
    # Determine which anatomical images are close enough in resolution to be merged
    template_dimensions = pe.Node(TemplateDimensions(), name='template_dimensions')

    # Conform to LPS and resample to common voxel space
    anat_conform = pe.MapNode(
        Conform(deoblique_header=True),
        iterfield='in_file',
        name='anat_conform',
    )

    workflow.connect([
        (inputnode, template_dimensions, [('images', 't1w_list')]),
        (template_dimensions, anat_conform, [
            ('t1w_valid_list', 'in_file'),
            ('target_zooms', 'target_zooms'),
            ('target_shape', 'target_shape'),
        ]),
        (template_dimensions, outputnode, [('t1w_valid_list', 'valid_list')]),
    ])  # fmt:skip

    # N4 fits its field by least squares in the log domain, where near-zero
    # voxels are enormous negative outliers that can drag the whole field.
    # Clipping the tails first is what niworkflows does ahead of every N4 call
    # (niworkflows/anat/ants.py). See init_finalize_denoising_wf for the
    # DWI-side counterpart.
    truncate_interface = ImageMath(
        dimension=3,
        operation='TruncateImageIntensity',
        secondary_arg='0.01 0.999 256',
    )

    # The truncated image is for ESTIMATING the field only; dividing the
    # original by that field keeps the clipping out of the data. Otherwise the
    # flattened intensity ceiling would be baked into desc-preproc_T1w and the
    # merge template.
    apply_bias_interface = ImageMath(
        dimension=3,
        operation='/',
        out_file='inu_corrected.nii.gz',
    )

    # To match what was done in antsBrainExtraction.sh
    # -c "[ 50x50x50x50,0.0000001 ]"
    # -s 4
    # -b [ 200 ]
    n4_interface = N4BiasFieldCorrection(
        dimension=3,
        copy_header=True,
        save_bias=True,
        n_iterations=[50, 50, 50, 50],
        convergence_threshold=0.0000001,
        shrink_factor=4,
        bspline_fitting_distance=200.0,
        num_threads=omp_nthreads,
    )

    if num_images == 1:
        outputnode.inputs.template_transforms = [str(load_data('itkIdentityTransform.txt'))]

        workflow.connect([
            (anat_conform, outputnode, [(('out_file', _get_first), 'template')]),
        ])  # fmt:skip

        if do_biascorr:
            truncate_intensity = pe.Node(truncate_interface, name='truncate_intensity')
            n4_correct = pe.Node(n4_interface, name='n4_correct', n_procs=omp_nthreads)
            apply_bias = pe.Node(apply_bias_interface, name='apply_bias')
            workflow.connect([
                (anat_conform, truncate_intensity, [(('out_file', _get_first), 'in_file')]),
                (truncate_intensity, n4_correct, [('out_file', 'input_image')]),
                (anat_conform, apply_bias, [(('out_file', _get_first), 'in_file')]),
                (n4_correct, apply_bias, [('bias_image', 'secondary_file')]),
                (apply_bias, outputnode, [('out_file', 'bias_corrected')]),
            ])  # fmt:skip
        else:
            # `bias_corrected` is the name of the port, not a promise; downstream
            # consumers just need the conformed image.
            workflow.connect([
                (anat_conform, outputnode, [(('out_file', _get_first), 'bias_corrected')]),
            ])  # fmt:skip

        return workflow

    # 1. Template (only if several images)
    # 1a. Correct for bias field: the bias field is an additive factor
    #     in log-transformed intensity units. Therefore, it is not a linear
    #     combination of fields and N4 fails with merged images.
    # 1b. Align and merge if several T1w images are provided
    if do_biascorr:
        truncate_intensity = pe.MapNode(
            truncate_interface, iterfield='in_file', name='truncate_intensity'
        )
        n4_correct = pe.MapNode(
            n4_interface, iterfield='input_image', name='n4_correct', n_procs=omp_nthreads
        )
        apply_bias = pe.MapNode(
            apply_bias_interface, iterfield=['in_file', 'secondary_file'], name='apply_bias'
        )

    # Make an unbiased template, same as used for b=0 registration. The merge
    # registration is masked: unmasked, face/jaw/neck -- which move relative to
    # the brain between sessions -- can pull the brains out of alignment. The
    # mask is built from the first conformed image, which the first round
    # registers to, and dilated for slack; it moves with the template after that.
    # Sessions can place the head centimeters apart in scanner coordinates, which
    # a Rigid registration from the headers alone does not reliably recover.
    align_to = config.workflow.subject_anatomical_reference
    anat_merge_wf = init_b0_hmc_wf(
        align_to='first' if (align_to == 'first-lex') else 'iterative',
        transform='Rigid',
        name='anat_merge_wf',
        boilerplate=False,
        prioritize_omp=True,
        use_masks=True,
        initialize_com=True,
        settings='unbiased_template',
    )

    merge_mask_prep_wf = init_dl_prep_wf(name='merge_mask_prep_wf')
    merge_mask_wf = init_synthstrip_wf(do_padding=True, name='merge_mask_wf')
    dilate_merge_mask = pe.Node(
        niu.Function(
            input_names=['in_file', 'iterations'],
            output_names=['out_file'],
            function=_dilate_mask,
        ),
        name='dilate_merge_mask',
    )
    dilate_merge_mask.inputs.iterations = 8

    workflow.connect([
        (anat_conform, merge_mask_prep_wf, [(('out_file', _get_first), 'inputnode.image')]),
        (
            merge_mask_prep_wf,
            merge_mask_wf,
            [('outputnode.padded_image', 'inputnode.padded_image')],
        ),
        (anat_conform, merge_mask_wf, [(('out_file', _get_first), 'inputnode.original_image')]),
        (merge_mask_wf, dilate_merge_mask, [('outputnode.brain_mask', 'in_file')]),
        (dilate_merge_mask, anat_merge_wf, [('out_file', 'inputnode.template_mask')]),
    ])  # fmt:skip

    if do_biascorr:
        workflow.connect([
            (anat_conform, truncate_intensity, [('out_file', 'in_file')]),
            (truncate_intensity, n4_correct, [('out_file', 'input_image')]),
            (anat_conform, apply_bias, [('out_file', 'in_file')]),
            (n4_correct, apply_bias, [('bias_image', 'secondary_file')]),
            (apply_bias, anat_merge_wf, [('out_file', 'inputnode.b0_images')]),
            (apply_bias, outputnode, [('out_file', 'merged_images')]),
        ])  # fmt:skip
    else:
        workflow.connect([
            (anat_conform, anat_merge_wf, [('out_file', 'inputnode.b0_images')]),
            (anat_conform, outputnode, [('out_file', 'merged_images')]),
        ])  # fmt:skip

    # Nothing downstream sees the template until every image landed on the first
    check_merge = pe.Node(CheckMergeAlignment(), name='check_merge')
    workflow.connect([
        (anat_merge_wf, check_merge, [
            ('outputnode.final_template', 'in_file'),
            ('outputnode.aligned_images', 'aligned_images'),
            ('outputnode.final_template_mask', 'mask'),
        ]),
        (template_dimensions, check_merge, [('t1w_valid_list', 'source_files')]),
        (check_merge, outputnode, [
            ('out_file', 'template'),
            ('out_file', 'bias_corrected'),
        ]),
        (anat_merge_wf, outputnode, [('outputnode.forward_transforms', 'template_transforms')]),
    ])  # fmt:skip

    return workflow


def init_anat_normalization_wf(
    spec, has_rois=False, nonlinear=True, moving_is_acpc=False, name='anat_normalization_wf'
) -> Workflow:
    r"""Build a workflow that registers the anatomical reference to the template.

    This workflow performs registration from the original anatomical reference to the
    template anatomical reference.

    .. workflow::
        :graph2use: orig
        :simple_form: yes

        from qsiprep.utils.spaces import SpaceSpec
        from qsiprep.workflows.anatomical import init_anat_normalization_wf
        wf = init_anat_normalization_wf(SpaceSpec(space='MNI152NLin2009cAsym'), has_rois=False)

    Parameters
    ----------
    spec : :class:`~qsiprep.utils.spaces.SpaceSpec`
        The standard space being registered to.
    has_rois : bool, optional
        Whether Registration should account for regions to exclude
    nonlinear : bool
        Also estimate the full nonlinear (SyN) registration to the template. When
        ``False`` only the rigid AC-PC transform is produced, and the
        ``*_nonlinear_transform`` outputs stay undefined.

    Inputs
    ------
    anatomical_reference
        Bias-corrected anatomical reference image (head)
    brain_mask
        Brain mask restricting the affine registration that the AC-PC
        transform is extracted from
    nonlinear_brain_mask
        Brain mask restricting the nonlinear registration to the template.
        The same as ``brain_mask`` unless ``--force no-csf-synthstrip`` is set.
    roi
        A mask to exclude regions during standardization (as list)

    Outputs
    -------
    to_template_nonlinear_transform
        Composite transform (SyN warp and affine) to the template
    to_template_rigid_transform
        Rigid (AC-PC) component of the full affine to the template
    to_template_affine_transform
        The full affine to the template that the AC-PC transform was
        extracted from (maps the pre-AC-PC anatomical reference; compose
        with ``from_template_rigid_transform`` to map AC-PC space linearly
        into the template space)
    from_template_nonlinear_transform
        Inverse of ``to_template_nonlinear_transform``
    from_template_rigid_transform
        Inverse of ``to_template_rigid_transform``
    out_report
        Reportlet visualizing the spatial normalization
    """
    workflow = Workflow(name=name)
    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'template_image',
                'template_mask',
                'anatomical_reference',
                'brain_mask',
                'nonlinear_brain_mask',
                'roi',
            ]
        ),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'to_template_nonlinear_transform',
                'to_template_rigid_transform',
                'to_template_affine_transform',
                'from_template_nonlinear_transform',
                'from_template_rigid_transform',
                'out_report',
            ]
        ),
        name='outputnode',
    )
    omp_nthreads = config.nipype.omp_nthreads

    if moving_is_acpc and not nonlinear:
        raise ValueError(
            'moving_is_acpc=True has nothing to do without the nonlinear stage: the '
            "rigid ACPC transform it would return is the caller's own input."
        )

    if moving_is_acpc:
        # The caller hands this workflow images already in the anchor's ACPC frame,
        # so there is no ACPC transform to estimate here and the composite below
        # genuinely maps from-ACPC. Estimating a second rigid alignment would put
        # the transform in this template's own frame while the images it is applied
        # to stay in the anchor's -- off by rigid_B**-1 . rigid_A.
        desc = ''
    else:
        # get a good ACPC transform
        template_ref = _TEMPLATE_CITATIONS.get(spec.space, '')
        cohort_note = (
            " (cohort selected from the participant's age)" if spec.cohort_from_age else ''
        )
        desc = f"""\
The anatomical reference was reoriented into AC-PC alignment with the rigid
(6-degree-of-freedom) component of an affine registration to the
{spec.fullname} template{template_ref}{cohort_note}. """

    if not moving_is_acpc:
        acpc_json = (
            'intramodal_ACPC.json'
            if not config.execution.sloppy
            else 'intramodal_ACPC_sloppy.json'
        )
        acpc_settings = str(load_data(acpc_json))
        acpc_reg = pe.Node(
            RobustMNINormalizationRPT(
                float=True,
                generate_report=False,
                settings=[acpc_settings],
            ),
            name='acpc_reg',
            n_procs=omp_nthreads,
        )
        # Without an initial_moving_transform, RobustMNINormalization starts from niworkflows'
        # AffineInitializer: antsAI's rotation search (~47 s), which a strongly tilted head can
        # need. --sloppy trades that robustness for niimath's 1-2 s affine.
        if config.execution.sloppy:
            acpc_init = pe.Node(
                Allineate(num_threads=omp_nthreads), name='acpc_init', n_procs=omp_nthreads
            )
            workflow.connect([
                (inputnode, acpc_init, [
                    ('template_image', 'reference'),
                    ('anatomical_reference', 'in_file'),
                ]),
                (acpc_init, acpc_reg, [('out_transform', 'initial_moving_transform')]),
            ])  # fmt:skip

        disassemble_transform = pe.Node(
            DisassembleTransform(),
            name='disassemble_transform',
        )
        extract_rigid_transform = pe.Node(AffineToRigid(), name='extract_rigid_transform')

        workflow.connect([
            (inputnode, acpc_reg, [
                ('template_image', 'reference_image'),
                ('template_mask', 'reference_mask'),
                ('anatomical_reference', 'moving_image'),
                ('roi', 'lesion_mask'),
                ('brain_mask', 'moving_mask'),
            ]),
            (acpc_reg, disassemble_transform, [('composite_transform', 'in_file')]),
            (disassemble_transform, extract_rigid_transform, [
                (('out_transforms', _get_affine_component), 'affine_transform')]),
            (disassemble_transform, outputnode, [
                (('out_transforms', _get_affine_component), 'to_template_affine_transform')]),
            (extract_rigid_transform, outputnode, [
                ('rigid_transform', 'to_template_rigid_transform'),
                ('rigid_transform_inverse', 'from_template_rigid_transform'),
            ]),
        ])  # fmt:skip

    # The rigid ACPC transform is always needed. The nonlinear one is not, so when
    # nothing consumes it the caller asks for the rigid part alone.
    if not nonlinear:
        workflow.__desc__ = desc
        return workflow

    desc += """\
A nonlinear registration from AC-PC space to the template was then estimated
with symmetric normalization (SyN) in `antsRegistration` [@ants]. """
    config.loggers.workflow.info('Running nonlinear normalization to template')
    if not moving_is_acpc:
        rigid_acpc_resample_anat = pe.Node(
            ants.ApplyTransforms(
                input_image_type=0, float=True, interpolation=_resample_interpolation()
            ),
            name='rigid_acpc_resample_anat',
        )
        rigid_acpc_resample_mask = pe.Node(
            ants.ApplyTransforms(
                input_image_type=0, float=True, interpolation=_label_interpolation()
            ),
            name='rigid_acpc_resample_mask',
        )

    if config.execution.sloppy:
        config.loggers.workflow.info('Using QuickSyN')
        # Requires a warp file: make an inaccurate one
        settings = str(load_data('quick_syn.json'))
        anat_norm_interface = RobustMNINormalizationRPT(
            float=True, generate_report=True, settings=[settings]
        )
    else:
        anat_norm_interface = RobustMNINormalizationRPT(
            float=True, generate_report=True, flavor='precise'
        )

    anat_nlin_normalization = pe.Node(
        anat_norm_interface, name='anat_nlin_normalization', n_procs=omp_nthreads
    )
    anat_nlin_normalization.inputs.template = spec.fullname
    anat_nlin_normalization.inputs.orientation = 'LPS'
    # Its moving image is the ACPC-resampled anatomical, already on the template frame, so
    # identity is the right start; this skips the same ~47 s AffineInitializer (identity vs
    # antsAI start on a TRXScan fixture: 0.17 deg / 0.08 mm in the resulting affine).
    anat_nlin_normalization.inputs.initial_moving_transform = str(
        load_data('itkIdentityTransform.txt')
    )

    workflow.connect([
        (inputnode, anat_nlin_normalization, [
            ('template_image', 'reference_image'),
            ('template_mask', 'reference_mask'),
        ]),
        (anat_nlin_normalization, outputnode, [
            ('composite_transform', 'to_template_nonlinear_transform'),
            ('inverse_composite_transform', 'from_template_nonlinear_transform'),
            ('out_report', 'out_report'),
        ]),
    ])  # fmt:skip

    if moving_is_acpc:
        workflow.connect([
            (inputnode, anat_nlin_normalization, [
                ('anatomical_reference', 'moving_image'),
                ('nonlinear_brain_mask', 'moving_mask'),
            ]),
        ])  # fmt:skip
    else:
        workflow.connect([
            (inputnode, rigid_acpc_resample_mask, [
                ('template_image', 'reference_image'),
                ('nonlinear_brain_mask', 'input_image'),
            ]),
            (inputnode, rigid_acpc_resample_anat, [
                ('template_image', 'reference_image'),
                ('anatomical_reference', 'input_image'),
            ]),
            (extract_rigid_transform, rigid_acpc_resample_anat, [
                ('rigid_transform', 'transforms'),
            ]),
            (extract_rigid_transform, rigid_acpc_resample_mask, [
                ('rigid_transform', 'transforms'),
            ]),
            (rigid_acpc_resample_anat, anat_nlin_normalization, [
                ('output_image', 'moving_image'),
            ]),
            (rigid_acpc_resample_mask, anat_nlin_normalization, [
                ('output_image', 'moving_mask'),
            ]),
        ])  # fmt:skip

    if has_rois:
        desc += 'ROI masks of abnormal tissue were incorporated into the registration. '
        if moving_is_acpc:
            # moving_is_acpc means the caller resampled the ROI too. Resampling it
            # again here would apply a rigid transform this branch never estimated;
            # passing the raw ROI through would mask the wrong anatomy.
            workflow.connect([
                (inputnode, anat_nlin_normalization, [('roi', 'lesion_mask')]),
            ])  # fmt:skip
        else:
            rigid_acpc_resample_roi = pe.Node(
                ants.ApplyTransforms(
                    input_image_type=0, float=True, interpolation=_label_interpolation()
                ),
                name='rigid_acpc_resample_roi',
            )
            workflow.connect([
                (rigid_acpc_resample_roi, anat_nlin_normalization, [
                    ('output_image', 'lesion_mask'),
                ]),
                (extract_rigid_transform, rigid_acpc_resample_roi, [
                    ('rigid_transform', 'transforms'),
                ]),
                (inputnode, rigid_acpc_resample_roi, [
                    ('template_image', 'reference_image'),
                    ('roi', 'input_image'),
                ]),
            ])  # fmt:skip

    workflow.__desc__ = desc
    return workflow


def init_precomputed_anat_wf(precomputed, name='precomputed_anat_wf') -> Workflow:
    """Provide a precomputed anatomical reference in place of QSIPrep's own.

    Stands in for both :func:`init_anat_template_wf` and the anatomical
    :func:`init_synthstrip_wf`, and for :func:`init_synthseg_wf` when the
    derivatives have a FreeSurfer segmentation: its outputnode has the ports of
    all three, so it can be connected wherever any of them is. The reference is
    used as it is, in the frame the derivatives define, so the derivatives'
    transforms to templates stay valid for it.

    .. workflow::
        :graph2use: orig
        :simple_form: yes

        from qsiprep.workflows.anatomical.volume import init_precomputed_anat_wf

        wf = init_precomputed_anat_wf(
            {
                'anat_preproc': 'sub-01_desc-preproc_T1w.nii.gz',
                'anat_mask': 'sub-01_desc-brain_mask.nii.gz',
                'template_transforms': ['identity.txt'],
            }
        )

    Parameters
    ----------
    precomputed : dict
        The precomputed reference, as returned by
        :func:`~qsiprep.utils.bids.collect_anatomical_derivatives`.

    Inputs
    ------
    images
        The raw anatomical images the reference was computed from

    Outputs
    -------
    template, bias_corrected
        The precomputed reference
    valid_list
        The raw anatomical images
    template_transforms
        The transform from each raw image to the reference, in order
    brain_mask
        The precomputed brain mask
    brain_image
        The reference, masked
    aparc_image
        The precomputed FreeSurfer ``aseg`` on the reference's grid, if there is one
    dseg
        The precomputed tissue classes, relabeled to *QSIPrep*'s (1 CSF, 2 gray
        matter, 3 white matter), if there are any
    """
    workflow = Workflow(name=name)
    inputnode = pe.Node(niu.IdentityInterface(fields=['images']), name='inputnode')
    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'template',
                'bias_corrected',
                'valid_list',
                'template_transforms',
                'brain_image',
                'brain_mask',
                'aparc_image',
                'dseg',
            ]
        ),
        name='outputnode',
    )
    precomputed_files = pe.Node(
        niu.IdentityInterface(
            fields=[
                'anat_preproc',
                'anat_mask',
                'anat_aseg',
                'anat_dseg',
                'template_transforms',
            ],
        ),
        name='precomputed_files',
    )
    precomputed_files.inputs.anat_preproc = precomputed['anat_preproc']
    precomputed_files.inputs.anat_mask = precomputed['anat_mask']
    precomputed_files.inputs.template_transforms = precomputed['template_transforms']
    if precomputed.get('anat_aseg'):
        precomputed_files.inputs.anat_aseg = precomputed['anat_aseg']
        workflow.connect([(precomputed_files, outputnode, [('anat_aseg', 'aparc_image')])])

    if precomputed.get('anat_dseg'):
        precomputed_files.inputs.anat_dseg = precomputed['anat_dseg']
        relabel_dseg = pe.Node(
            niu.Function(function=_relabel_tissue_dseg),
            name='relabel_dseg',
        )
        workflow.connect([
            (precomputed_files, relabel_dseg, [('anat_dseg', 'in_file')]),
            (relabel_dseg, outputnode, [('out', 'dseg')]),
        ])  # fmt:skip

    apply_mask = pe.Node(ApplyMask(), name='apply_mask')
    workflow.connect([
        (inputnode, outputnode, [('images', 'valid_list')]),
        (precomputed_files, apply_mask, [
            ('anat_preproc', 'in_file'),
            ('anat_mask', 'in_mask'),
        ]),
        (precomputed_files, outputnode, [
            ('anat_preproc', 'template'),
            ('anat_preproc', 'bias_corrected'),
            ('template_transforms', 'template_transforms'),
            ('anat_mask', 'brain_mask'),
        ]),
        (apply_mask, outputnode, [('out_file', 'brain_image')]),
    ])  # fmt:skip
    return workflow


def init_precomputed_normalization_wf(
    spec,
    transforms,
    nonlinear=True,
    moving_is_acpc=False,
    generated_by=None,
    name='anat_normalization_wf',
) -> Workflow:
    """Derive the ACPC transforms from a precomputed registration to a template.

    A drop-in replacement for :func:`init_anat_normalization_wf`, with the same
    inputs and outputs, for a template the derivatives already registered the
    anatomical reference to. sMRIPrep writes that registration as an ITK
    composite of an affine followed by a SyN warp (the ``precise`` flavor of
    niworkflows' ``RobustMNINormalization``, which QSIPrep's own registration
    also uses).

    For the template that anchors AC-PC alignment (``moving_is_acpc=False``),
    the AC-PC transform is the rigid component of that affine, extracted as
    QSIPrep does from its own registration. For every template, the transforms
    between AC-PC space and the template are the precomputed transform chained
    with the AC-PC rigid transform, written as one composite.

    .. workflow::
        :graph2use: orig
        :simple_form: yes

        from qsiprep.utils.spaces import SpaceSpec
        from qsiprep.workflows.anatomical.volume import init_precomputed_normalization_wf

        wf = init_precomputed_normalization_wf(
            SpaceSpec(space='MNI152NLin2009cAsym'),
            {
                'forward': 'sub-01_from-T1w_to-MNI152NLin2009cAsym_mode-image_xfm.h5',
                'reverse': 'sub-01_from-MNI152NLin2009cAsym_to-T1w_mode-image_xfm.h5',
            },
        )

    Parameters
    ----------
    spec : :class:`~qsiprep.utils.spaces.SpaceSpec`
        The template.
    transforms : dict
        The precomputed ``forward`` (anatomical reference to template) and
        ``reverse`` composite transforms.
    nonlinear : bool, optional
        Also produce the transforms between AC-PC space and the template. With
        ``False`` only the AC-PC transform is produced.
    moving_is_acpc : bool, optional
        Take the AC-PC transforms from ``inputnode`` (another template anchors
        AC-PC alignment) instead of extracting them here.
    generated_by : str, optional
        The pipeline that wrote the derivatives, for the boilerplate.

    Inputs
    ------
    template_image, template_mask
        The template and its brain mask, in LPS orientation
    anatomical_reference
        The anatomical reference: in its own frame for the anchor, or in AC-PC
        space with ``moving_is_acpc``. Only used for the report.
    acpc_transform, acpc_inv_transform
        The AC-PC transform and its inverse. Only used with ``moving_is_acpc``.
    brain_mask, nonlinear_brain_mask, roi
        Unused; present so this workflow connects like
        :func:`init_anat_normalization_wf`.

    Outputs
    -------
    to_template_nonlinear_transform, from_template_nonlinear_transform
        Composite transforms from AC-PC space to the template and back
    to_template_rigid_transform, from_template_rigid_transform
        The AC-PC transform and its inverse (anchor only)
    to_template_affine_transform
        The affine component of the precomputed registration (anchor only)
    out_report
        Reportlet of the anatomical reference resampled into the template
    """
    if moving_is_acpc and not nonlinear:
        raise ValueError(
            'moving_is_acpc=True has nothing to do without the nonlinear transforms.',
        )

    workflow = Workflow(name=name)
    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'template_image',
                'template_mask',
                'anatomical_reference',
                'brain_mask',
                'nonlinear_brain_mask',
                'roi',
                'acpc_transform',
                'acpc_inv_transform',
            ]
        ),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'to_template_nonlinear_transform',
                'to_template_rigid_transform',
                'to_template_affine_transform',
                'from_template_nonlinear_transform',
                'from_template_rigid_transform',
                'out_report',
            ]
        ),
        name='outputnode',
    )
    source = f'*{generated_by}*' if generated_by else 'the precomputed derivatives'
    precomputed_files = pe.Node(
        niu.IdentityInterface(fields=['forward', 'reverse']),
        name='precomputed_files',
    )
    precomputed_files.inputs.forward = transforms['forward']
    precomputed_files.inputs.reverse = transforms['reverse']

    # Both branches feed the AC-PC transforms through this node
    acpc_buffer = pe.Node(
        niu.IdentityInterface(fields=['acpc_transform', 'acpc_inv_transform']),
        name='acpc_buffer',
    )
    if moving_is_acpc:
        desc = ''
        workflow.connect([
            (inputnode, acpc_buffer, [
                ('acpc_transform', 'acpc_transform'),
                ('acpc_inv_transform', 'acpc_inv_transform'),
            ]),
        ])  # fmt:skip
    else:
        template_ref = _TEMPLATE_CITATIONS.get(spec.space, '')
        desc = f"""\
The anatomical reference was reoriented into AC-PC alignment with the rigid
(6-degree-of-freedom) component of the affine part of the registration to the
{spec.fullname} template{template_ref} computed by {source}. """
        disassemble_transform = pe.Node(DisassembleTransform(), name='disassemble_transform')
        extract_rigid_transform = pe.Node(AffineToRigid(), name='extract_rigid_transform')
        workflow.connect([
            (precomputed_files, disassemble_transform, [('forward', 'in_file')]),
            (disassemble_transform, extract_rigid_transform, [
                (('out_transforms', _get_affine_component), 'affine_transform'),
            ]),
            (disassemble_transform, outputnode, [
                (('out_transforms', _get_affine_component), 'to_template_affine_transform'),
            ]),
            (extract_rigid_transform, acpc_buffer, [
                ('rigid_transform', 'acpc_transform'),
                ('rigid_transform_inverse', 'acpc_inv_transform'),
            ]),
            (acpc_buffer, outputnode, [
                ('acpc_transform', 'to_template_rigid_transform'),
                ('acpc_inv_transform', 'from_template_rigid_transform'),
            ]),
        ])  # fmt:skip

    if not nonlinear:
        workflow.__desc__ = desc
        return workflow

    desc += f"""\
The transforms between AC-PC space and the {spec.fullname} template were obtained by
composing the AC-PC transform with the nonlinear registration to the template
computed by {source}. """

    # In antsApplyTransforms order. From AC-PC space to the template: undo the AC-PC
    # rigid, then the precomputed registration. Back: the precomputed inverse, then
    # the AC-PC rigid.
    forward_chain = pe.Node(niu.Merge(2), name='forward_chain')
    reverse_chain = pe.Node(niu.Merge(2), name='reverse_chain')
    compose_forward = pe.Node(
        AssembleCompositeTransform(out_file='to_template_xfm.h5'),
        name='compose_forward',
    )
    compose_reverse = pe.Node(
        AssembleCompositeTransform(out_file='from_template_xfm.h5'),
        name='compose_reverse',
    )

    # The report resamples the reference through the composed transform, so it
    # shows the transform QSIPrep writes rather than the one it was built from.
    report_chain = pe.Node(niu.Merge(1 if moving_is_acpc else 2), name='report_chain')
    resample_report = pe.Node(
        ants.ApplyTransforms(input_image_type=0, float=True, interpolation='Linear'),
        name='resample_report',
    )
    normalization_report = pe.Node(
        SimpleBeforeAfterRPT(
            before_label=config.workflow.anat_modality,
            after_label=spec.fullname,
        ),
        name='normalization_report',
    )
    workflow.connect([
        (precomputed_files, forward_chain, [('forward', 'in1')]),
        (acpc_buffer, forward_chain, [('acpc_inv_transform', 'in2')]),
        (acpc_buffer, reverse_chain, [('acpc_transform', 'in1')]),
        (precomputed_files, reverse_chain, [('reverse', 'in2')]),
        (forward_chain, compose_forward, [('out', 'transforms')]),
        (reverse_chain, compose_reverse, [('out', 'transforms')]),
        (compose_forward, outputnode, [('out_file', 'to_template_nonlinear_transform')]),
        (compose_reverse, outputnode, [('out_file', 'from_template_nonlinear_transform')]),
        (compose_forward, report_chain, [('out_file', 'in1')]),
        (inputnode, resample_report, [
            ('anatomical_reference', 'input_image'),
            ('template_image', 'reference_image'),
        ]),
        (report_chain, resample_report, [('out', 'transforms')]),
        (resample_report, normalization_report, [('output_image', 'before')]),
        (inputnode, normalization_report, [
            ('template_image', 'after'),
            ('template_mask', 'wm_seg'),
        ]),
        (normalization_report, outputnode, [('out_report', 'out_report')]),
    ])  # fmt:skip
    if not moving_is_acpc:
        # The anchor's reference is in its own frame: into AC-PC space first
        workflow.connect([(acpc_buffer, report_chain, [('acpc_transform', 'in2')])])

    workflow.__desc__ = desc
    return workflow


def init_dl_prep_wf(name='dl_prep_wf') -> Workflow:
    """Prepare images for use in the FreeSurfer deep learning functions."""
    workflow = Workflow(name=name)
    inputnode = pe.Node(niu.IdentityInterface(fields=['image']), name='inputnode')
    outputnode = pe.Node(
        niu.IdentityInterface(fields=['padded_image']),
        name='outputnode',
    )
    skulled_1mm_resample = pe.Node(
        afni.Resample(outputtype='NIFTI_GZ', voxel_size=(1.0, 1.0, 1.0)),
        name='skulled_1mm_resample',
    )
    skulled_autobox = pe.Node(
        afni.Autobox(outputtype='NIFTI_GZ', padding=3),
        name='skulled_autobox',
    )
    prepare_synthstrip_reference = pe.Node(
        PrepareSynthStripGrid(),
        name='prepare_synthstrip_reference',
    )
    resample_skulled_to_reference = pe.Node(
        ants.ApplyTransforms(
            dimension=3,
            interpolation='BSpline',
            transforms=['identity'],
            float=True,
        ),
        name='resample_skulled_to_reference',
    )

    workflow.connect([
        (inputnode, skulled_1mm_resample, [('image', 'in_file')]),
        (skulled_1mm_resample, skulled_autobox, [('out_file', 'in_file')]),
        (skulled_autobox, prepare_synthstrip_reference, [('out_file', 'input_image')]),
        (prepare_synthstrip_reference, resample_skulled_to_reference, [
            ('prepared_image', 'reference_image'),
        ]),
        (inputnode, resample_skulled_to_reference, [('image', 'input_image')]),
        (resample_skulled_to_reference, outputnode, [('output_image', 'padded_image')]),
    ])  # fmt:skip
    return workflow


def init_synthstrip_wf(
    do_padding=False, unfatsat=False, no_csf=False, name='synthstrip_wf'
) -> Workflow:
    """Skull strip an image with SynthStrip, or with niimath's surface stripper under --sloppy.

    ``no_csf`` selects SynthStrip's ``--no-csf`` model, which trims CSF and dura
    from the brain border. Ventricular CSF stays inside the mask either way.

    Under ``--sloppy`` the node is ``niimath -skullstrip`` (AFNI's surface method,
    1.5 s, 90 MB, Dice 0.96 against SynthStrip on a 1 mm T2w) instead of the
    torch runtime; ``no_csf`` has no counterpart there and is ignored.
    """
    workflow = Workflow(name=name)
    inputnode = pe.Node(
        niu.IdentityInterface(fields=['padded_image', 'original_image']),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(fields=['brain_image', 'brain_mask', 'unfatsat']),
        name='outputnode',
    )

    if not config.execution.sloppy:
        synthstrip = pe.Node(
            # Threads are always fixed to 1 in the run.
            # use_gpu mirrors gpu so nipype's scheduler counts this node
            # against the GPU budget (see the trait in interfaces/freesurfer.py).
            FixHeaderSynthStrip(
                gpu=gpu_enabled('synthstrip'),
                use_gpu=gpu_enabled('synthstrip'),
                no_csf=no_csf,
            ),
            name='synthstrip',
            n_procs=config.nipype.omp_nthreads,
        )
    else:
        synthstrip = pe.Node(
            SkullStrip(num_threads=config.nipype.omp_nthreads),
            name='niimath_skullstrip',
            n_procs=config.nipype.omp_nthreads,
        )
    mask_output = 'out_brain_mask' if not config.execution.sloppy else 'mask_file'
    image_input = 'input_image' if not config.execution.sloppy else 'in_file'

    mask_to_original_grid = pe.Node(
        ants.ApplyTransforms(
            dimension=3, transforms=['identity'], interpolation='NearestNeighbor', float=True
        ),
        name='mask_to_original_grid',
    )
    mask_brain = pe.Node(
        ants.MultiplyImages(dimension=3, output_product_image='masked_brain.nii'),
        name='mask_brain',
    )

    # For T2w images, create an artificially skull-downweighted image
    if unfatsat:
        desaturate_skull = pe.Node(DesaturateSkull(), name='desaturate_skull')
        workflow.connect([
            (mask_brain, desaturate_skull, [('output_product_image', 'brain_mask_image')]),
            (inputnode, desaturate_skull, [('original_image', 'skulled_t2w_image')]),
            (desaturate_skull, outputnode, [('desaturated_t2w', 'unfatsat')]),
        ])  # fmt:skip

    # If the input image isn't already padded, do it here
    if do_padding:
        padding_wf = init_dl_prep_wf(name='pad_before_' + name)
        workflow.connect([
            (inputnode, padding_wf, [('original_image', 'inputnode.image')]),
            (padding_wf, synthstrip, [('outputnode.padded_image', image_input)]),
        ])  # fmt:skip
    else:
        workflow.connect([(inputnode, synthstrip, [('padded_image', image_input)])])

    workflow.connect([
        (synthstrip, mask_to_original_grid, [(mask_output, 'input_image')]),
        (inputnode, mask_to_original_grid, [('original_image', 'reference_image')]),
        (mask_to_original_grid, outputnode, [('output_image', 'brain_mask')]),
        (inputnode, mask_brain, [('original_image', 'first_input')]),
        (mask_to_original_grid, mask_brain, [('output_image', 'second_input')]),
        (mask_brain, outputnode, [('output_product_image', 'brain_image')]),
    ])  # fmt:skip

    return workflow


def init_synthseg_wf() -> Workflow:
    workflow = Workflow(name='synthseg_wf')
    inputnode = pe.Node(
        niu.IdentityInterface(fields=['padded_image', 'original_image']),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(fields=['aparc_image', 'posterior_image', 'qc_file']),
        name='outputnode',
    )

    if not config.execution.sloppy:
        synthseg = pe.Node(
            # Inverted polarity: SynthSeg takes an opt-out --cpu flag, unlike
            # every other GPU-capable tool here.
            SynthSeg(
                fast=config.execution.sloppy,
                num_threads=1,  # Hard code to 1
                cpu=not gpu_enabled('synthseg'),
                use_gpu=gpu_enabled('synthseg'),
            ),
            n_procs=config.nipype.omp_nthreads,
            name='synthseg',
        )
    else:
        synthseg = pe.Node(
            MockSynthSeg(fast=config.execution.sloppy, num_threads=1),  # Hard code to 1
            n_procs=config.nipype.omp_nthreads,
            name='mocksynthseg',
        )

    workflow.connect([
        (inputnode, synthseg, [('padded_image', 'input_image')]),
        (synthseg, outputnode, [
            ('out_seg', 'aparc_image'),
            ('out_post', 'posterior_image'),
            ('out_qc', 'qc_file'),
        ]),
    ])  # fmt:skip
    return workflow


def init_template_lps_wf(name='template_lps_wf') -> Workflow:
    """Mask a template and reorient it and its mask to LPS+ (AFNI's ``RAI``).

    QSIPrep writes every anatomical image in LPS+, so every template it registers to
    or resamples into goes through here first.
    """
    workflow = Workflow(name=name)
    inputnode = pe.Node(
        niu.IdentityInterface(fields=['template_file', 'mask_file']), name='inputnode'
    )
    outputnode = pe.Node(
        niu.IdentityInterface(fields=['template_lps', 'mask_lps']), name='outputnode'
    )

    mask_template = pe.Node(afni.Calc(expr='a*b', outputtype='NIFTI_GZ'), name='mask_template')
    reorient_brain = pe.Node(
        afni.Resample(orientation='RAI', outputtype='NIFTI_GZ'), name='reorient_brain'
    )
    reorient_mask = pe.Node(
        afni.Resample(orientation='RAI', outputtype='NIFTI_GZ'), name='reorient_mask'
    )

    workflow.connect([
        (inputnode, mask_template, [
            ('template_file', 'in_file_a'),
            ('mask_file', 'in_file_b'),
        ]),
        (inputnode, reorient_mask, [('mask_file', 'in_file')]),
        (mask_template, reorient_brain, [('out_file', 'in_file')]),
        (reorient_brain, outputnode, [('out_file', 'template_lps')]),
        (reorient_mask, outputnode, [('out_file', 'mask_lps')]),
    ])  # fmt:skip

    return workflow


def init_output_grid_wf(zooms, name='output_grid_wf') -> Workflow:
    """Generate a non-oblique ACPC grid around the anchor template.

    Parameters
    ----------
    zooms : tuple of float
        The voxel size along the world x, y and z axes, in mm. The template is LPS,
        so its axes are the world axes. A native resolution is resolved to a size
        before the workflow is built (see :func:`~qsiprep.utils.spaces.resolved_zooms`).
    """
    workflow = Workflow(name=name)
    inputnode = pe.Node(niu.IdentityInterface(fields=['template_image']), name='inputnode')
    outputnode = pe.Node(niu.IdentityInterface(fields=['grid_image']), name='outputnode')

    padding = 4 if config.workflow.infant else 8

    autobox_template = pe.Node(
        afni.Autobox(outputtype='NIFTI_GZ', padding=padding), name='autobox_template'
    )
    deoblique_autobox = pe.Node(
        afni.Warp(outputtype='NIFTI_GZ', deoblique=True), name='deoblique_autobox'
    )
    resample_to_voxel_size = pe.Node(
        afni.Resample(outputtype='NIFTI_GZ', voxel_size=tuple(float(zoom) for zoom in zooms)),
        name='resample_to_voxel_size',
    )

    workflow.connect([
        (inputnode, autobox_template, [('template_image', 'in_file')]),
        (autobox_template, deoblique_autobox, [('out_file', 'in_file')]),
        (deoblique_autobox, resample_to_voxel_size, [('out_file', 'in_file')]),
        (resample_to_voxel_size, outputnode, [('out_file', 'grid_image')]),
    ])  # fmt:skip

    return workflow


def init_anat_reports_wf(output_spaces) -> Workflow:
    """Set up a battery of datasinks to store reports in the right location.

    Parameters
    ----------
    output_spaces : :obj:`list` of :class:`~qsiprep.utils.spaces.SpaceSpec`
        Every requested output space. Every standard (non-ACPC) space among
        these gets its own normalization reportlet and ``ds_report_t1_2_*``
        sink, in the same order ``standard_specs`` is filtered here -- callers
        must feed ``inputnode.t1_2_mni_reports`` a list in that same order.
    """
    anat_modality = config.workflow.anat_modality
    standard_specs = [spec for spec in output_spaces if spec.is_template]

    workflow = Workflow(name='anat_reports_wf')

    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'source_file',
                't1_conform_report',
                'seg_report',
                't1_2_mni_reports',
                'recon_report',
                'anat_list',
                'valid_list',
                'reference_image',
            ],
        ),
        name='inputnode',
    )

    anat_reportlet = pe.Node(
        AnatomicalReportlet(anat_type=anat_modality),
        name='anat_reportlet',
    )
    workflow.connect([
        (inputnode, anat_reportlet, [
            ('anat_list', 'anat_list'),
            ('valid_list', 'valid_list'),
            ('reference_image', 'reference_image'),
        ]),
    ])  # fmt:skip

    ds_report_anat_conform = pe.Node(
        DerivativesDataSink(
            base_directory=config.execution.output_dir,
            datatype='figures',
            desc='conform',
            suffix=config.workflow.anat_modality,
        ),
        name='ds_report_anat_conform',
        run_without_submitting=True,
    )
    workflow.connect([
        (inputnode, ds_report_anat_conform, [('source_file', 'source_file')]),
        (anat_reportlet, ds_report_anat_conform, [('out_report', 'in_file')]),
    ])  # fmt:skip

    ds_report_t1_seg_mask = pe.Node(
        DerivativesDataSink(
            base_directory=config.execution.output_dir,
            datatype='figures',
            suffix='dseg',
        ),
        name='ds_report_t1_seg_mask',
        run_without_submitting=True,
    )

    workflow.connect([
        (inputnode, ds_report_t1_seg_mask, [
            ('source_file', 'source_file'),
            ('seg_report', 'in_file'),
        ]),
    ])  # fmt:skip

    # A reportlet filename has no res- entity, so two resolutions of one template
    # would name the same figure. One reportlet per template/cohort is enough:
    # the registrations differ only in the grid the template was fetched on.
    reports_written = set()
    for index, spec in enumerate(standard_specs):
        entities = _spec_to_report_entities(spec)
        signature = tuple(sorted(entities.items()))
        if signature not in reports_written:
            reports_written.add(signature)
            # Same special-casing as the transform/derivative sinks: existing
            # node names are asserted elsewhere and appear in cached working
            # directories, so a bare MNI152NLin2009cAsym keeps the original name.
            label = _spec_node_label(spec)
            node_name = (
                'ds_report_t1_2_mni' if _is_default_mni(spec) else f'ds_report_t1_2_{label}'
            )
            select_report = pe.Node(niu.Select(index=index), name=f'select_{label}_report')
            ds_report_t1_2_std = pe.Node(
                DerivativesDataSink(
                    base_directory=config.execution.output_dir,
                    datatype='figures',
                    suffix=anat_modality,
                    **entities,
                ),
                name=node_name,
                run_without_submitting=True,
            )
            workflow.connect([
                (inputnode, select_report, [('t1_2_mni_reports', 'inlist')]),
                (inputnode, ds_report_t1_2_std, [('source_file', 'source_file')]),
                (select_report, ds_report_t1_2_std, [('out', 'in_file')]),
            ])  # fmt:skip

    return workflow


def _spec_to_report_entities(spec):
    """Convert a SpaceSpec to reportlet filename entities."""
    entities = {'space': spec.space}
    if spec.cohort not in (None, 'auto'):
        entities['cohort'] = spec.cohort
    return entities


def init_anat_derivatives_wf(output_spaces, has_t2w=False) -> Workflow:
    """Set up a battery of datasinks to store derivatives in the right location.

    Parameters
    ----------
    output_spaces : :obj:`list` of :class:`~qsiprep.utils.spaces.SpaceSpec`
        Every requested output space, with cohorts already resolved. Every
        template space among these gets its own from-ACPC/to-<space>
        transform pair and resampled ``desc-preproc`` anatomical, brain mask
        and dseg. A template space without a TemplateFlow ``res-`` label is
        written on the template's field of view at the anatomical's own voxel
        size. An ``anat`` or ``dwiref`` space also writes the anatomical, brain
        mask and dseg once in the anatomical frame, with no ``space-`` entity.
    has_t2w : bool, optional
        Whether a T2w template and its unfatsat variant are written.
    """
    workflow = Workflow(name='anat_derivatives_wf')
    standard_specs = [spec for spec in output_spaces if spec.is_template]
    write_native_anat = any(spec.space in NATIVE_FRAMES for spec in output_spaces)

    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'source_files',
                't1_template_transforms',
                't1_acpc_transform',
                't1_acpc_inv_transform',
                't1_preproc',
                't1_mask',
                't1_seg',
                't1_std_forward_transforms',
                't1_std_template_lps',
                't1_std_reverse_transforms',
                't1_aseg',
                # t2_preproc is the (averaged) T2w in ACPC; t2w_unfatsat
                # is the fat-suppressed variant that drives DRBUDDI and unpile.
                # Separate images -- see init_t2w_preproc_wf.
                't2w_source_files',
                't2_preproc',
                't2w_unfatsat',
                # The anatomical reference before AC-PC alignment: its voxel size
                # is the one the anatomicals are written at
                'anat_reference',
                # Written in the anatomical frame, for anat and dwiref outputs
                'anat_preproc',
                'anat_mask',
                'anat_dseg',
            ]
        ),
        name='inputnode',
    )

    t1_name = pe.Node(
        niu.Function(
            function=fix_multi_source_name,
            input_names=['in_files', 'include_session', 'anatomical_contrast'],
        ),
        name='t1_name',
    )
    t1_name.inputs.include_session = config.workflow.subject_anatomical_reference == 'sessionwise'
    t1_name.inputs.anatomical_contrast = config.workflow.anat_modality

    if has_t2w:
        # DerivativesDataSink takes the suffix from source_file, so the T2w sinks
        # need their own name node. Reusing t1_name would emit *_T1w.nii.gz and
        # clobber the real T1w derivative.
        t2_name = pe.Node(
            niu.Function(
                function=fix_multi_source_name,
                input_names=['in_files', 'include_session', 'anatomical_contrast'],
            ),
            name='t2_name',
        )
        t2_name.inputs.include_session = (
            config.workflow.subject_anatomical_reference == 'sessionwise'
        )
        t2_name.inputs.anatomical_contrast = 'T2w'

        ds_t2_preproc = pe.Node(
            DerivativesDataSink(
                compress=True,
                base_directory=config.execution.output_dir,
                space='ACPC',
                desc='preproc',
                keep_dtype=True,
            ),
            name='ds_t2_preproc',
            run_without_submitting=True,
        )

        ds_t2w_unfatsat = pe.Node(
            DerivativesDataSink(
                compress=True,
                base_directory=config.execution.output_dir,
                space='ACPC',
                desc='unfatsat',
                keep_dtype=True,
            ),
            name='ds_t2w_unfatsat',
            run_without_submitting=True,
        )

    ds_t1_preproc = pe.Node(
        DerivativesDataSink(
            compress=True,
            base_directory=config.execution.output_dir,
            space='ACPC',
            desc='preproc',
            keep_dtype=True,
        ),
        name='ds_t1_preproc',
        run_without_submitting=True,
    )

    ds_t1_mask = pe.Node(
        DerivativesDataSink(
            compress=True,
            base_directory=config.execution.output_dir,
            space='ACPC',
            desc='brain',
            suffix='mask',
        ),
        name='ds_t1_mask',
        run_without_submitting=True,
    )

    ds_t1_seg = pe.Node(
        DerivativesDataSink(
            compress=True,
            base_directory=config.execution.output_dir,
            space='ACPC',
            suffix='dseg',
        ),
        name='ds_t1_seg',
        run_without_submitting=True,
    )

    ds_t1_aseg = pe.Node(
        DerivativesDataSink(
            compress=True,
            base_directory=config.execution.output_dir,
            space='ACPC',
            desc='aseg',
            suffix='dseg',
        ),
        name='ds_t1_aseg',
        run_without_submitting=True,
    )

    # Transforms
    ds_t1_template_transforms = pe.MapNode(
        DerivativesDataSink(
            base_directory=config.execution.output_dir,
            to='anat',
            mode='image',
            suffix='xfm',
            **{'from': 'orig'},
        ),
        iterfield=['source_file', 'in_file'],
        name='ds_t1_template_transforms',
        run_without_submitting=True,
    )

    ds_t1_template_acpc_transform = pe.Node(
        DerivativesDataSink(
            base_directory=config.execution.output_dir,
            to='ACPC',
            mode='image',
            suffix='xfm',
            **{'from': 'anat'},
        ),
        name='ds_t1_template_acpc_transforms',
        run_without_submitting=True,
    )

    ds_t1_template_acpc_inv_transform = pe.Node(
        DerivativesDataSink(
            base_directory=config.execution.output_dir,
            to='anat',
            mode='image',
            suffix='xfm',
            **{'from': 'ACPC'},
        ),
        name='ds_t1_template_acpc_inv_transforms',
        run_without_submitting=True,
    )

    workflow.connect([
        (inputnode, t1_name, [('source_files', 'in_files')]),
        (inputnode, ds_t1_template_transforms, [
            ('source_files', 'source_file'),
            ('t1_template_transforms', 'in_file'),
        ]),
        (inputnode, ds_t1_template_acpc_transform, [('t1_acpc_transform', 'in_file')]),
        (inputnode, ds_t1_template_acpc_inv_transform, [('t1_acpc_inv_transform', 'in_file')]),
        (inputnode, ds_t1_preproc, [('t1_preproc', 'in_file')]),
        (inputnode, ds_t1_mask, [('t1_mask', 'in_file')]),
        (inputnode, ds_t1_seg, [('t1_seg', 'in_file')]),
        (inputnode, ds_t1_aseg, [('t1_aseg', 'in_file')]),
        (t1_name, ds_t1_preproc, [('out', 'source_file')]),
        (t1_name, ds_t1_template_acpc_transform, [('out', 'source_file')]),
        (t1_name, ds_t1_template_acpc_inv_transform, [('out', 'source_file')]),
        (t1_name, ds_t1_aseg, [('out', 'source_file')]),
        (t1_name, ds_t1_mask, [('out', 'source_file')]),
        (t1_name, ds_t1_seg, [('out', 'source_file')]),
    ])  # fmt:skip

    if has_t2w:
        workflow.connect([
            (inputnode, t2_name, [('t2w_source_files', 'in_files')]),
            (inputnode, ds_t2_preproc, [('t2_preproc', 'in_file')]),
            (inputnode, ds_t2w_unfatsat, [('t2w_unfatsat', 'in_file')]),
            (t2_name, ds_t2_preproc, [('out', 'source_file')]),
            (t2_name, ds_t2w_unfatsat, [('out', 'source_file')]),
        ])  # fmt:skip

    if write_native_anat:
        # The native anatomical frame is the anatomical itself, so it has no space-
        # entity, as in fMRIPrep: sub-01_desc-preproc_T1w.nii.gz
        for field, entities in (
            ('anat_preproc', {'desc': 'preproc', 'keep_dtype': True}),
            ('anat_mask', {'desc': 'brain', 'suffix': 'mask'}),
            ('anat_dseg', {'suffix': 'dseg'}),
        ):
            ds_native = pe.Node(
                DerivativesDataSink(
                    compress=True,
                    base_directory=config.execution.output_dir,
                    **entities,
                ),
                name=f'ds_{field}',
                run_without_submitting=True,
            )
            workflow.connect([
                (inputnode, ds_native, [(field, 'in_file')]),
                (t1_name, ds_native, [('out', 'source_file')]),
            ])  # fmt:skip

    if standard_specs:
        # A transform filename has no res- entity, so two resolutions of one
        # template would name the same file. Write it once.
        transforms_written = set()
        for index, spec in enumerate(standard_specs):
            label = _spec_node_label(spec)
            write_transforms = spec.fullname not in transforms_written
            transforms_written.add(spec.fullname)
            res_entities = (
                {'res': spec.resolution.label}
                if spec.resolution is not None and spec.resolution.kind == 'label'
                else {}
            )
            cohort_entities = {'cohort': spec.cohort} if spec.cohort not in (None, 'auto') else {}

            # from-/to- labels carry the cohort inline because a transform label has
            # nowhere else to put it; space- pairs with a separate cohort- entity.
            warp_name = 'ds_t1_mni_warp' if _is_default_mni(spec) else f'ds_t1_{label}_warp'
            inv_warp_name = (
                'ds_t1_mni_inv_warp' if _is_default_mni(spec) else f'ds_t1_{label}_inv_warp'
            )

            if write_transforms:
                ds_to_template = pe.Node(
                    DerivativesDataSink(
                        base_directory=config.execution.output_dir,
                        to=spec.fullname,
                        mode='image',
                        suffix='xfm',
                        **{'from': 'ACPC'},
                    ),
                    name=warp_name,
                    run_without_submitting=True,
                )
                ds_from_template = pe.Node(
                    DerivativesDataSink(
                        base_directory=config.execution.output_dir,
                        to='ACPC',
                        mode='image',
                        suffix='xfm',
                        **{'from': spec.fullname},
                    ),
                    name=inv_warp_name,
                    run_without_submitting=True,
                )
            ds_std_preproc = pe.Node(
                DerivativesDataSink(
                    base_directory=config.execution.output_dir,
                    compress=True,
                    space=spec.space,
                    desc='preproc',
                    **cohort_entities,
                    **res_entities,
                ),
                name=f'ds_t1_{label}_preproc',
                run_without_submitting=True,
            )
            ds_std_mask = pe.Node(
                DerivativesDataSink(
                    base_directory=config.execution.output_dir,
                    compress=True,
                    space=spec.space,
                    desc='brain',
                    suffix='mask',
                    **cohort_entities,
                    **res_entities,
                ),
                name=f'ds_t1_{label}_mask',
                run_without_submitting=True,
            )
            ds_std_dseg = pe.Node(
                DerivativesDataSink(
                    base_directory=config.execution.output_dir,
                    compress=True,
                    space=spec.space,
                    suffix='dseg',
                    **cohort_entities,
                    **res_entities,
                ),
                name=f'ds_t1_{label}_dseg',
                run_without_submitting=True,
            )

            select_forward = pe.Node(niu.Select(index=index), name=f'select_{label}_forward')
            select_reverse = pe.Node(niu.Select(index=index), name=f'select_{label}_reverse')

            # The grid comes from the chain init_anat_preproc_wf already built for
            # this spec, not a second fetch: deriving it independently would let the
            # image land on a different grid than the transform was estimated
            # against, and cost a TemplateFlow lookup plus three AFNI launches.
            select_template_lps = pe.Node(
                niu.Select(index=index), name=f'select_{label}_template_lps'
            )
            if res_entities:
                # A TemplateFlow res- label names the grid: TemplateFlow's own
                template_grid, template_grid_field = select_template_lps, 'out'
            else:
                # Without one, the template's field of view at the anatomical's
                # own voxel size (D9), so no res- entity means "native"
                template_grid = pe.Node(SamplingGrid(), name=f'{label}_anat_grid')
                template_grid_field = 'out_file'
                workflow.connect([
                    (select_template_lps, template_grid, [('out', 'fixed_image')]),
                    (inputnode, template_grid, [('anat_reference', 'zooms_image')]),
                ])  # fmt:skip

            resample_std_preproc = pe.Node(
                ants.ApplyTransforms(
                    input_image_type=0, float=True, interpolation=_resample_interpolation()
                ),
                name=f'resample_{label}_preproc',
            )
            resample_std_mask = pe.Node(
                ants.ApplyTransforms(
                    input_image_type=0, float=True, interpolation=_label_interpolation()
                ),
                name=f'resample_{label}_mask',
            )
            resample_std_dseg = pe.Node(
                ants.ApplyTransforms(
                    input_image_type=0, float=True, interpolation=_label_interpolation()
                ),
                name=f'resample_{label}_dseg',
            )

            if write_transforms:
                workflow.connect([
                    (select_forward, ds_to_template, [('out', 'in_file')]),
                    (select_reverse, ds_from_template, [('out', 'in_file')]),
                    (t1_name, ds_to_template, [('out', 'source_file')]),
                    (t1_name, ds_from_template, [('out', 'source_file')]),
                ])  # fmt:skip

            workflow.connect([
                (inputnode, select_forward, [('t1_std_forward_transforms', 'inlist')]),
                (inputnode, select_reverse, [('t1_std_reverse_transforms', 'inlist')]),
                (inputnode, select_template_lps, [('t1_std_template_lps', 'inlist')]),

                (inputnode, resample_std_preproc, [('t1_preproc', 'input_image')]),
                (template_grid, resample_std_preproc, [(template_grid_field, 'reference_image')]),
                (select_forward, resample_std_preproc, [('out', 'transforms')]),
                (resample_std_preproc, ds_std_preproc, [('output_image', 'in_file')]),
                (t1_name, ds_std_preproc, [('out', 'source_file')]),

                (inputnode, resample_std_mask, [('t1_mask', 'input_image')]),
                (template_grid, resample_std_mask, [(template_grid_field, 'reference_image')]),
                (select_forward, resample_std_mask, [('out', 'transforms')]),
                (resample_std_mask, ds_std_mask, [('output_image', 'in_file')]),
                (t1_name, ds_std_mask, [('out', 'source_file')]),

                (inputnode, resample_std_dseg, [('t1_seg', 'input_image')]),
                (template_grid, resample_std_dseg, [(template_grid_field, 'reference_image')]),
                (select_forward, resample_std_dseg, [('out', 'transforms')]),
                (resample_std_dseg, ds_std_dseg, [('output_image', 'in_file')]),
                (t1_name, ds_std_dseg, [('out', 'source_file')]),
            ])  # fmt:skip

    return workflow


def _relabel_tissue_dseg(in_file, newpath=None):
    """Relabel an fMRIPrep/sMRIPrep tissue dseg to QSIPrep's classes.

    fMRIPrep and sMRIPrep write 1 for gray matter, 2 for white matter and 3 for
    CSF; QSIPrep's dseg has 1 for CSF, 2 for gray matter and 3 for white matter.
    The output goes to ``newpath``, by default the working directory, never next
    to the input, which is in a derivatives dataset that may be read-only.
    """
    import os

    import nibabel as nb
    import numpy as np
    from nipype.utils.filemanip import fname_presuffix

    if newpath is None:
        newpath = os.getcwd()

    img = nb.load(in_file)
    labels = np.asanyarray(img.dataobj).astype(np.uint8)
    lut = np.zeros(256, dtype=np.uint8)
    lut[[1, 2, 3]] = [2, 3, 1]
    out_file = fname_presuffix(in_file, suffix='_qsiprep', newpath=newpath)
    out = nb.Nifti1Image(lut[labels], img.affine, img.header)
    out.set_data_dtype(np.uint8)
    out.to_filename(out_file)
    return out_file


def _seg2msks(in_file, newpath=None):
    """Convert labels to masks."""
    import nibabel as nb
    import numpy as np
    from nipype.utils.filemanip import fname_presuffix

    nii = nb.load(in_file)
    labels = nii.get_fdata()

    out_files = []
    for i in range(1, 4):
        ldata = np.zeros_like(labels)
        ldata[labels == i] = 1
        out_files.append(fname_presuffix(in_file, suffix='_label%03d' % i, newpath=newpath))
        nii.__class__(ldata, nii.affine, nii.header).to_filename(out_files[-1])

    return out_files


def _get_affine_component(transform_list):
    # The disassembled transform will have the affine transform as the first element
    if isinstance(transform_list, str):
        return transform_list
    return transform_list[0]
