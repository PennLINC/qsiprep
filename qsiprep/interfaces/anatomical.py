# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
"""Image tools interfaces."""

import os
import shutil
from pathlib import Path

import nibabel as nb
import nilearn.image as nim
import numpy as np
from dipy.segment.threshold import otsu
from nibabel.processing import resample_from_to
from nipype import logging
from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    File,
    SimpleInterface,
    TraitedSpec,
    isdefined,
    traits,
)
from nipype.utils.filemanip import fname_presuffix
from scipy import ndimage
from scipy.spatial import distance

LOGGER = logging.getLogger('nipype.interface')


class _DiceOverlapInputSpec(BaseInterfaceInputSpec):
    anatomical_mask = File(exists=True, mandatory=True, desc='Mask from a T1w image')
    dwi_mask = File(exists=True, mandatory=True, desc='Mask from a DWI image')


class _DiceOverlapOutputSpec(TraitedSpec):
    dice_score = traits.Float()


class DiceOverlap(SimpleInterface):
    input_spec = _DiceOverlapInputSpec
    output_spec = _DiceOverlapOutputSpec

    def _run_interface(self, runtime):
        t1_img = nb.load(self.inputs.anatomical_mask)
        dwi_img = nb.load(self.inputs.dwi_mask)

        if not t1_img.shape == dwi_img.shape:
            raise Exception('Cannot compare masks with different shapes')

        self._results['dice_score'] = distance.dice(
            t1_img.get_fdata().flatten(), dwi_img.get_fdata().flatten()
        )
        return runtime


class _FakeSegmentationInputSpec(BaseInterfaceInputSpec):
    mask_file = File(exists=True, mandatory=True)


class _FakeSegmentationOutputSpec(TraitedSpec):
    dseg_file = File(exists=True)


class FakeSegmentation(SimpleInterface):
    input_spec = _FakeSegmentationInputSpec
    output_spec = _FakeSegmentationOutputSpec

    def _run_interface(self, runtime):
        img = nb.load(self.inputs.mask_file)
        orig_mask = img.get_fdata() > 0
        eroded1 = ndimage.binary_erosion(orig_mask, iterations=3)
        eroded2 = ndimage.binary_erosion(eroded1, iterations=3)
        final = orig_mask.astype(int) + eroded1 + eroded2
        out_img = nb.Nifti1Image(final, img.affine, header=img.header)
        out_fname = fname_presuffix(self.inputs.mask_file, suffix='_dseg', newpath=runtime.cwd)
        out_img.to_filename(out_fname)
        self._results['dseg_file'] = out_fname

        return runtime


class _DesaturateSkullInputSpec(BaseInterfaceInputSpec):
    skulled_t2w_image = File(exists=True, mandatory=True, desc='Skull-on T2w image')
    brain_mask_image = File(
        exists=True, mandatory=True, desc='Binary brain mask in the same grid as skulled_t2w_image'
    )
    brain_to_skull_ratio = traits.CFloat(
        8.0, usedefault=True, desc='Ratio of signal in the brain to signal in the skull'
    )


class _DesaturateSkullOutputSpec(TraitedSpec):
    desaturated_t2w = File(exists=True)
    head_scaling_factor = traits.Float(0.0)


class DesaturateSkull(SimpleInterface):
    input_spec = _DesaturateSkullInputSpec
    output_spec = _DesaturateSkullOutputSpec

    def _run_interface(self, runtime):
        out_file = fname_presuffix(
            self.inputs.skulled_t2w_image,
            newpath=runtime.cwd,
            suffix='_desaturated.nii',
            use_ext=False,
        )
        skulled_img = nim.load_img(self.inputs.skulled_t2w_image)
        brainmask_img = nim.load_img(self.inputs.brain_mask_image)
        brain_median, nonbrain_head_median = calculate_nonbrain_saturation(
            skulled_img, brainmask_img
        )

        actual_brain_to_skull_ratio = brain_median / nonbrain_head_median
        LOGGER.info('found brain to skull ratio: %.3f', actual_brain_to_skull_ratio)
        desat_data = skulled_img.get_fdata(dtype='float32').copy()
        adjustment = 1.0
        if actual_brain_to_skull_ratio < self.inputs.brain_to_skull_ratio:
            # We need to downweight the non-brain voxels
            adjustment = actual_brain_to_skull_ratio / self.inputs.brain_to_skull_ratio
            LOGGER.info(f'Desaturating outside-brain signal by {adjustment:.5f}')
            nonbrain_mask = brainmask_img.get_fdata() < 1
            # Apply the adjustment
            desat_data[nonbrain_mask] = desat_data[nonbrain_mask] * adjustment

        desat_img = nim.new_img_like(skulled_img, desat_data, copy_header=True)
        desat_img.header.set_data_dtype('float32')
        desat_img.to_filename(out_file)
        self._results['desaturated_t2w'] = out_file
        self._results['head_scaling_factor'] = adjustment
        return runtime


def calculate_nonbrain_saturation(head_img, brain_mask_img):
    # Calculate the
    head_data = head_img.get_fdata()
    brain_mask = brain_mask_img.get_fdata() > 0

    def clip_values(values):
        _, top_percent = np.percentile(values, np.array([0, 99.75]), axis=None)
        return np.clip(values, 0, top_percent)

    nonbrain_voxels = head_data[np.logical_not(brain_mask)]
    winsorized_nonbrain_voxels = clip_values(nonbrain_voxels)
    threshold = otsu(winsorized_nonbrain_voxels) * 0.5

    nbmask = np.zeros_like(head_img.get_fdata())
    nbmask[head_data > threshold] = 2
    nbmask[brain_mask] = 0

    in_brain_median = np.median(head_data[brain_mask])
    non_brain_head_median = np.median(head_data[nbmask > 0])

    return in_brain_median, non_brain_head_median


class _CheckMergeAlignmentInputSpec(BaseInterfaceInputSpec):
    in_file = File(exists=True, mandatory=True, desc='Merged template, passed through')
    aligned_images = traits.List(
        File(exists=True), mandatory=True, desc='Merged images, resampled onto the template grid'
    )
    mask = File(exists=True, mandatory=True, desc='Mask the merge registrations were driven by')
    source_files = traits.List(traits.Str, desc='Input file names, in aligned_images order')
    min_correlation = traits.Float(
        0.5, usedefault=True, desc='Lowest acceptable correlation with the first image'
    )


class _CheckMergeAlignmentOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='in_file, once every image passed')
    correlations = traits.List(traits.Float, desc='Correlation of each image with the first')


class CheckMergeAlignment(SimpleInterface):
    """Stop when an image of an anatomical merge did not land on the others.

    A merge registration that settles in a false optimum leaves a template holding
    two heads, and every later step aligns to that mixture without complaint. Each
    aligned image is correlated with the first inside the registration mask:
    aligned images of one head have scored 0.95-0.98, misaligned ones 0.03-0.10.
    """

    input_spec = _CheckMergeAlignmentInputSpec
    output_spec = _CheckMergeAlignmentOutputSpec

    def _run_interface(self, runtime):
        images = [nb.load(path) for path in self.inputs.aligned_images]
        mask_img = resample_from_to(nb.load(self.inputs.mask), images[0], order=0)
        mask = np.asanyarray(mask_img.dataobj) > 0
        first = np.asanyarray(images[0].dataobj, dtype='float32')[mask]
        names = (
            self.inputs.source_files
            if isdefined(self.inputs.source_files)
            else self.inputs.aligned_images
        )
        correlations = [1.0]
        for img in images[1:]:
            data = np.asanyarray(img.dataobj, dtype='float32')[mask]
            correlations.append(float(np.corrcoef(first, data)[0, 1]))
        self._results['correlations'] = correlations

        failed = [
            f'{os.path.basename(name)} (correlation {value:.2f})'
            for name, value in zip(names, correlations, strict=False)
            if not value >= self.inputs.min_correlation
        ]
        if failed:
            raise RuntimeError(
                f'Merging the anatomical images failed: {", ".join(failed)} did not align '
                f'with {os.path.basename(names[0])} (correlation below '
                f'{self.inputs.min_correlation} inside the brain). Check the input images, or '
                'process the sessions separately with --subject-anatomical-reference sessionwise.'
            )
        self._results['out_file'] = self.inputs.in_file
        return runtime


class _CheckT2wPlacementInputSpec(BaseInterfaceInputSpec):
    in_file = File(exists=True, mandatory=True, desc='T2w resampled into ACPC, passed through')
    in_unfatsat = File(
        exists=True, mandatory=True, desc='Skull-desaturated T2w in ACPC, passed through'
    )
    t2w_mask = File(exists=True, mandatory=True, desc="The T2w's own brain mask, in ACPC")
    anat_mask = File(exists=True, mandatory=True, desc='Anatomical reference brain mask, in ACPC')
    source_file = traits.Str(desc='T2w file name, for the error message')
    min_coverage = traits.Float(
        0.95, usedefault=True, desc='Lowest share of the reference brain the T2w may cover'
    )
    min_dice = traits.Float(
        0.8, usedefault=True, desc='Lowest Dice between the T2w and reference brain masks'
    )


class _CheckT2wPlacementOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='in_file, once it passed')
    out_unfatsat = File(exists=True, desc='in_unfatsat, once it passed')
    coverage = traits.Float(desc='Share of the reference brain mask where the T2w is nonzero')
    dice = traits.Float(desc='Dice overlap of the two brain masks')


class CheckT2wPlacement(SimpleInterface):
    """Stop when a T2w did not land on the anatomical reference in ACPC.

    DRBUDDI and unpile register to this image, and both run without complaint on a
    T2w that covers part of the brain or sits beside it. Outside its field of view
    the resampled T2w is exactly zero, so the share of the reference brain it covers
    measures what was cut off, and the overlap of the two brain masks measures
    where the rest went.
    """

    input_spec = _CheckT2wPlacementInputSpec
    output_spec = _CheckT2wPlacementOutputSpec

    def _run_interface(self, runtime):
        anat_mask = np.asanyarray(nb.load(self.inputs.anat_mask).dataobj) > 0
        t2w_mask = np.asanyarray(nb.load(self.inputs.t2w_mask).dataobj) > 0
        t2w = np.asanyarray(nb.load(self.inputs.in_file).dataobj)
        if not anat_mask.shape == t2w_mask.shape == t2w.shape[:3]:
            raise ValueError('The T2w and both brain masks must share one grid')

        coverage = float(np.count_nonzero(t2w[anat_mask]) / max(anat_mask.sum(), 1))
        overlap = np.count_nonzero(anat_mask & t2w_mask)
        dice = float(2 * overlap / max(anat_mask.sum() + t2w_mask.sum(), 1))
        self._results['coverage'] = coverage
        self._results['dice'] = dice
        LOGGER.info('T2w in ACPC: brain coverage %.3f, brain mask Dice %.3f', coverage, dice)

        name = (
            os.path.basename(self.inputs.source_file)
            if isdefined(self.inputs.source_file)
            else os.path.basename(self.inputs.in_file)
        )
        if coverage < self.inputs.min_coverage or dice < self.inputs.min_dice:
            raise RuntimeError(
                f'{name} did not land on the anatomical reference: it covers {coverage:.1%} '
                f'of the brain (at least {self.inputs.min_coverage:.0%} expected) and its brain '
                f'mask overlaps the reference brain mask with Dice {dice:.2f} (at least '
                f'{self.inputs.min_dice} expected). DRBUDDI and unpile would register to it.'
            )
        self._results['out_file'] = self.inputs.in_file
        self._results['out_unfatsat'] = self.inputs.in_unfatsat
        return runtime


class _GetTemplateInputSpec(BaseInterfaceInputSpec):
    template_name = traits.Str(desc='TemplateFlow template name', mandatory=True)
    cohort = traits.Str(desc='Cohort label, if the template has one')
    resolution = traits.Str('1', usedefault=True, desc='TemplateFlow resolution entity')
    anatomical_contrast = traits.Enum('T1w', 'T2w', 'none')


class _GetTemplateOutputSpec(BaseInterfaceInputSpec):
    template_file = File(exists=True)
    mask_file = File(exists=True)


def template_queries(template_name, cohort, resolution, anatomical_contrast):
    """Build the TemplateFlow queries for a template's head image and brain mask.

    Templates are not filed uniformly: UNCInfant has no ``res-`` entity and files
    its brain mask as ``label-brain`` rather than ``desc-brain``.
    """
    from templateflow.conf import TF_LAYOUT

    base = {'extension': '.nii.gz'}
    if cohort is not None:
        base['cohort'] = cohort
    if resolution is not None and TF_LAYOUT.get_resolutions(template=template_name):
        base['resolution'] = resolution

    image = {**base, 'desc': None, 'suffix': anatomical_contrast}
    mask = {**base, 'desc': 'brain', 'suffix': 'mask'}
    if not TF_LAYOUT.get(template=template_name, **mask):
        labelled = {**base, 'label': 'brain', 'suffix': 'mask'}
        if TF_LAYOUT.get(template=template_name, **labelled):
            mask = labelled
    return image, mask


def _one_file(found, template_name, query):
    if isinstance(found, list):
        if not found:
            raise FileNotFoundError(f'No TemplateFlow file for {template_name} matches {query}.')
        raise ValueError(f'{len(found)} TemplateFlow files for {template_name} match {query}.')
    return Path(found)


def _templateflow_lock():
    """Lock the TemplateFlow cache for a fetch, or return ``None`` if that fails.

    TemplateFlow streams a download straight into its final path, so a second
    process fetching the same template can copy a half-written file.
    """
    from filelock import FileLock, Timeout
    from templateflow.conf import TF_LAYOUT

    root = Path(os.getenv('TEMPLATEFLOW_HOME', TF_LAYOUT.root))
    lock = FileLock(root / '.qsiprep-templateflow.lock')
    try:
        lock.acquire(timeout=600)
    except (OSError, Timeout) as exc:
        LOGGER.warning('Fetching templates without the TemplateFlow cache lock: %s', exc)
        return None
    return lock


class GetTemplate(SimpleInterface):
    input_spec = _GetTemplateInputSpec
    output_spec = _GetTemplateOutputSpec

    def _run_interface(self, runtime):
        from templateflow.api import get as get_template

        anatomical_contrast = self.inputs.anatomical_contrast
        if anatomical_contrast == 'none':
            LOGGER.info('Using T1w modality template for ACPC alignment')
            anatomical_contrast = 'T1w'

        template_name = self.inputs.template_name
        cohort = self.inputs.cohort if isdefined(self.inputs.cohort) else None
        resolution = self.inputs.resolution if isdefined(self.inputs.resolution) else None
        image_query, mask_query = template_queries(
            template_name, cohort, resolution, anatomical_contrast
        )

        lock = _templateflow_lock()
        try:
            template_path = _one_file(
                get_template(template_name, **image_query), template_name, image_query
            )
            mask_path = _one_file(
                get_template(template_name, **mask_query), template_name, mask_query
            )
            local_template = Path(runtime.cwd) / template_path.name
            local_mask = Path(runtime.cwd) / mask_path.name
            shutil.copy(template_path, local_template)
            shutil.copy(mask_path, local_mask)
        finally:
            if lock is not None:
                lock.release()

        self._results['template_file'] = str(local_template)
        self._results['mask_file'] = str(local_mask)

        return runtime
