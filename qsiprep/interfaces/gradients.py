"""Handle merging and splitting of DSI files."""

import logging
import os
import subprocess

import nibabel as nb
import numpy as np
import pandas as pd
from dipy.core.geometry import normalized_vector
from dipy.reconst.dti import decompose_tensor
from dipy.sims.voxel import all_tensor_evecs
from nilearn import image as nim
from nipype.interfaces import ants
from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    File,
    InputMultiObject,
    OutputMultiObject,
    SimpleInterface,
    TraitedSpec,
    isdefined,
    traits,
)
from nipype.utils.filemanip import fname_presuffix
from scipy.spatial.transform import Rotation as R
from sklearn.metrics import r2_score
from transforms3d.affines import decompose44

from ..data import load as load_data
from ..utils.misc import invert_displacement_field, safe_unit_vector

LOGGER = logging.getLogger('nipype.interface')
tensor_index = {'xx': (0, 0), 'xy': (0, 1), 'xz': (0, 2), 'yy': (1, 1), 'yz': (1, 2), 'zz': (2, 2)}


class RemoveDuplicatesInputSpec(BaseInterfaceInputSpec):
    dwi_file = File(exists=True, mandatory=True)
    bval_file = File(exists=True, mandatory=True)
    bvec_file = File(exists=True, mandatory=True)
    local_bvec_file = File(exists=True)
    distance_cutoff = traits.Float(5.0, usedefault=True)
    expected_directions = traits.Int()


class RemoveDuplicatesOutputSpec(TraitedSpec):
    dwi_file = File(exists=True)
    bval_file = File(exists=True)
    bvec_file = File(exists=True)
    local_bvec_file = File(exists=True)


class RemoveDuplicates(SimpleInterface):
    input_spec = RemoveDuplicatesInputSpec
    output_spec = RemoveDuplicatesOutputSpec

    def _run_interface(self, runtime):
        bvecs = np.loadtxt(self.inputs.bvec_file).T
        bvals = np.loadtxt(self.inputs.bval_file).squeeze()
        orig_bvals = bvals.copy()
        bvals = np.sqrt(bvals - bvals.min())
        bvals = bvals / bvals.max() * 100
        original_image = nb.load(self.inputs.dwi_file)
        cutoff = self.inputs.distance_cutoff

        scaled_bvecs = bvals[:, np.newaxis] * bvecs
        ok_vecs = []
        seen_vecs = []

        def is_unique_sample(vec):
            if len(seen_vecs) == 0:
                return True
            vec_array = np.row_stack(seen_vecs)
            distances = np.linalg.norm(vec_array - vec, axis=1)
            distances_flip = np.linalg.norm(vec_array + vec, axis=1)
            return np.all(distances > cutoff) and np.all(distances_flip > cutoff)

        for vec_num, vec in enumerate(scaled_bvecs):
            magnitude = np.linalg.norm(vec)
            # Is it a b0?
            if magnitude < cutoff:
                ok_vecs.append(vec_num)
            else:
                if is_unique_sample(vec):
                    ok_vecs.append(vec_num)
                    seen_vecs.append(vec)

        # If an expected number of directions was specified, check that it's there
        expected = self.inputs.expected_directions
        if isdefined(expected):
            if not len(seen_vecs) == expected:
                raise Exception(
                    'Expected %d unique samples but found %d', expected, len(seen_vecs)
                )

        # Are all the directions unique?
        if len(ok_vecs) == len(bvals):
            self._results['dwi_file'] = self.inputs.dwi_file
            self._results['bval_file'] = self.inputs.bval_file
            self._results['bvec_file'] = self.inputs.bvec_file
            self._results['local_bvec_file'] = self.inputs.local_bvec_file

            return runtime

        # Extract the unique samples
        output_bval = fname_presuffix(self.inputs.bval_file, newpath=runtime.cwd, suffix='_unique')
        output_bvec = fname_presuffix(self.inputs.bvec_file, newpath=runtime.cwd, suffix='_unique')
        output_nii = fname_presuffix(self.inputs.dwi_file, newpath=runtime.cwd, suffix='_unique')
        unique_indices = np.array(ok_vecs)
        unique_bvals = orig_bvals[unique_indices]
        np.savetxt(output_bval, unique_bvals, fmt='%d', newline=' ')
        unique_bvecs = bvecs[unique_indices]
        np.savetxt(output_bvec, unique_bvecs.T, fmt='%.8f')
        unique_data = original_image.get_fdata()[..., unique_indices]
        nb.Nifti1Image(unique_data, original_image.affine, original_image.header).to_filename(
            output_nii
        )
        self._results['bval_file'] = output_bval
        self._results['bvec_file'] = output_bvec
        self._results['dwi_file'] = output_nii
        # TODO: support local bvecs
        return runtime


class SliceQCInputSpec(BaseInterfaceInputSpec):
    uncorrected_dwi_files = InputMultiObject(File(exists=True), desc='uncorrected dwi files')
    ideal_image_files = InputMultiObject(File(exists=True), desc='model-based images')
    mask_image = File(exists=True, desc='brain mask')
    impute_slice_threshold = traits.Float(0.0, desc='threshold for using imputed data in a slice')
    min_slice_size_percentile = traits.CFloat(
        10.0,
        usedefault=True,
        desc='slices bigger than this percentile are candidates for imputation.',
    )


class SliceQCOutputSpec(TraitedSpec):
    imputed_images = OutputMultiObject(File(exists=True), desc='dwi files with imputed slices')
    slice_stats = File(exists=True, desc='npy file with the slice-by-TR error matrix')


class SliceQC(SimpleInterface):
    input_spec = SliceQCInputSpec
    output_spec = SliceQCOutputSpec

    def _run_interface(self, runtime):
        ideal_image_files = self.inputs.ideal_image_files
        uncorrected_image_files = self.inputs.uncorrected_dwi_files

        self._results['imputed_images'] = self.inputs.uncorrected_dwi_files
        output_npz = os.path.join(runtime.cwd, 'slice_stats.npz')
        mask_img = nb.load(self.inputs.mask_image)
        mask = mask_img.get_fdata() > 0
        masked_slices = (mask * np.arange(mask_img.shape[2])[np.newaxis, np.newaxis, :]).astype(
            int
        )
        slice_nums, slice_counts = np.unique(masked_slices[mask], return_counts=True)
        min_size = np.percentile(slice_counts, self.inputs.min_slice_size_percentile)
        too_small = slice_nums[slice_counts < min_size]
        for small_slice in too_small:
            masked_slices[masked_slices == small_slice] = 0
        valid_slices = slice_nums[slice_counts > min_size]
        valid_slices = valid_slices[valid_slices > 0]
        slice_scores = []
        wb_xcorrs = []
        wb_r2s = []
        # If impute slice threshold==0 or hmc_model=="none"
        if isdefined(ideal_image_files):
            for ideal_image, input_image in zip(
                ideal_image_files, uncorrected_image_files, strict=False
            ):
                slices, wb_xcorr, wb_r2 = _score_slices(
                    ideal_image, input_image, masked_slices, valid_slices
                )
                slice_scores.append(slices)
                wb_xcorrs.append(wb_xcorr)
                wb_r2s.append(wb_r2)
        else:
            num_trs = len(uncorrected_image_files)
            num_slices = mask_img.shape[2]
            wb_xcorrs = np.zeros(num_trs)
            wb_r2s = np.zeros(num_trs)
            slice_scores = np.zeros((num_slices, num_trs))

        np.savez(
            output_npz,
            slice_scores=slice_scores,
            wb_r2s=np.array(wb_r2s),
            wb_xcorrs=np.array(wb_xcorrs),
            valid_slices=valid_slices,
            masked_slices=masked_slices,
            slice_nums=slice_nums,
            slice_counts=slice_counts,
        )
        self._results['slice_stats'] = output_npz
        return runtime


def _score_slices(ideal_image, input_image, masked_slices, valid_slices):
    """Compute similarity metrics on a pair of images."""

    def crosscor(vec1, vec2):
        v1bar = vec1 - vec1.mean()
        v2bar = vec2 - vec2.mean()
        return np.inner(v1bar, v2bar) ** 2 / (np.inner(v1bar, v1bar) * np.inner(v2bar, v2bar))

    slice_scores = np.zeros(valid_slices.shape)
    ideal_data = nb.load(ideal_image).get_fdata()
    input_data = nb.load(input_image).get_fdata()
    for nslice, slicenum in enumerate(valid_slices):
        slice_mask = masked_slices == slicenum
        ideal_slice = ideal_data[slice_mask]
        data_slice = input_data[slice_mask]
        slice_scores[nslice] = crosscor(ideal_slice, data_slice)

    global_mask = masked_slices > 0
    wb_ideal = ideal_data[global_mask]
    wb_input = input_data[global_mask]
    global_xcorr = crosscor(wb_input, wb_ideal)
    global_r2 = r2_score(wb_input, wb_ideal)
    return slice_scores, global_xcorr, global_r2


class CombineMotionsInputSpec(BaseInterfaceInputSpec):
    transform_files = InputMultiObject(
        File(exists=True), mandatory=True, desc='transform files from hmc'
    )
    ref_file = File(exists=True, mandatory=True, desc='Fixed Image')


class CombineMotionsOututSpec(TraitedSpec):
    motion_file = File(exists=True)
    spm_motion_file = File(exists=True)


class CombineMotions(SimpleInterface):
    input_spec = CombineMotionsInputSpec
    output_spec = CombineMotionsOututSpec

    def _run_interface(self, runtime):
        collected_motion = []
        output_fname = os.path.join(runtime.cwd, 'motion_params.csv')
        output_spm_fname = os.path.join(runtime.cwd, 'spm_movpar.txt')
        ref_file = self.inputs.ref_file
        for motion_file in self.inputs.transform_files:
            collected_motion.append(get_ras_motion_params(motion_file, ref_file))

        final_motion = np.row_stack(collected_motion)
        cols = [
            'scaleX',
            'scaleY',
            'scaleZ',
            'shearXY',
            'shearXZ',
            'shearYZ',
            'rotateX',
            'rotateY',
            'rotateZ',
            'shiftX',
            'shiftY',
            'shiftZ',
        ]
        motion_df = pd.DataFrame(data=final_motion, columns=cols)
        motion_df.to_csv(output_fname, index=False)
        self._results['motion_file'] = output_fname

        spmcols = motion_df[['shiftX', 'shiftY', 'shiftZ', 'rotateX', 'rotateY', 'rotateZ']]
        self._results['spm_motion_file'] = output_spm_fname
        np.savetxt(output_spm_fname, spmcols.values)

        return runtime


class MatchTransformsInputSpec(BaseInterfaceInputSpec):
    b0_indices = traits.List(mandatory=True)
    dwi_files = InputMultiObject(File(exists=True), mandatory=True)
    transforms = InputMultiObject(File(exists=True), mandatory=True)


class MatchTransformsOutputSpec(TraitedSpec):
    transforms = OutputMultiObject(File(exists=True), mandatory=True)


class MatchTransforms(SimpleInterface):
    input_spec = MatchTransformsInputSpec
    output_spec = MatchTransformsOutputSpec

    def _run_interface(self, runtime):
        self._results['transforms'] = match_transforms(
            self.inputs.dwi_files, self.inputs.transforms, self.inputs.b0_indices
        )
        return runtime


class ExtractB0sInputSpec(BaseInterfaceInputSpec):
    b0_indices = traits.List()
    bval_file = File(exists=True)
    b0_threshold = traits.Int(50, usedefault=True)
    dwi_series = File(exists=True, mandatory=True)


class ExtractB0sOutputSpec(TraitedSpec):
    b0_series = File(exists=True)
    b0_average = File(exists=True)


class ExtractB0s(SimpleInterface):
    """Extract a b0 series and a mean b0 from a dwi series."""

    input_spec = ExtractB0sInputSpec
    output_spec = ExtractB0sOutputSpec

    def _run_interface(self, runtime):
        output_fname = fname_presuffix(
            self.inputs.dwi_series, suffix='_b0_series', use_ext=True, newpath=runtime.cwd
        )
        output_mean_fname = fname_presuffix(
            output_fname, suffix='_mean', use_ext=True, newpath=runtime.cwd
        )
        if isdefined(self.inputs.b0_indices):
            indices = np.array(self.inputs.b0_indices).astype(int)
        elif isdefined(self.inputs.bval_file):
            bvals = np.loadtxt(self.inputs.bval_file)
            indices = np.flatnonzero(bvals < self.inputs.b0_threshold)
            if indices.size == 0:
                raise ValueError('No b<%d images found' % self.inputs.b0_threshold)
        else:
            raise ValueError('No gradient information available')
        new_data = nim.index_img(self.inputs.dwi_series, indices)
        new_data.to_filename(output_fname)
        self._results['b0_series'] = output_fname
        if new_data.ndim == 3:
            self._results['b0_average'] = output_fname
        else:
            mean_image = nim.math_img('img.mean(3)', img=new_data)
            mean_image.to_filename(output_mean_fname)
            self._results['b0_average'] = output_mean_fname

        return runtime


#: Transform stages, native-to-target. ``to output space`` is the trailing
#: transform that carries ACPC on to another frame (ACPC to anat).
TRANSFORM_STAGES = (
    'hmc',
    'gradwarp',
    'fieldwarp',
    'to b=0 affine',
    'to b=0 warp',
    'b=0 to T1w',
    'to output space',
)


class ComposeTransformsInputSpec(BaseInterfaceInputSpec):
    dwi_files = InputMultiObject(File(exists=True), mandatory=True, desc='list of dwi files')
    reference_image = File(exists=True, mandatory=True, desc='output grid')
    # Transforms to apply
    hmc_affines = InputMultiObject(
        File(exists=True), desc='head motion correction affines or displacement fields'
    )
    gradwarp = InputMultiObject(
        File(exists=True),
        mandatory=False,
        desc='gradient nonlinearity displacement field, in native DWI space',
    )
    fieldwarps = InputMultiObject(
        File(exists=True), mandtory=False, desc='SDC unwarping transform'
    )
    b0_to_dwiref_transforms = InputMultiObject(
        File(exists=True),
        mandtory=False,
        desc='list of transforms to register the b=0 to the dwiref.',
    )
    dwiref_to_t1_affine = File(exists=True, desc='affine from the dwiref to t1')
    hmcsdc_dwi_ref_to_t1w_affine = File(exists=True, desc='affine from dwi ref to t1w')
    drop_stages = traits.List(
        traits.Enum(*TRANSFORM_STAGES),
        value=[],
        usedefault=True,
        desc='stages left out of the chain, so it ends in an earlier frame (dwiref)',
    )
    trailing_transform = File(
        exists=True,
        mandatory=False,
        desc='a transform applied after every other stage (ACPC to anat)',
    )
    save_cmd = traits.Bool(
        True, usedefault=True, desc='write a log of command lines that were applied'
    )
    num_threads = traits.Int(1, usedefault=True, nohash=True, desc='number of parallel processes')


class ComposeTransformsOutputSpec(TraitedSpec):
    out_affines = OutputMultiObject(
        File(exists=True), desc='composed affine-only transforms to output_grid'
    )
    # A plain List: OutputMultiObject would unwrap a one-volume series to a flat list
    transform_lists = traits.List(
        traits.List(File(exists=True)),
        desc="each volume's ANTs-ordered transforms to output_grid",
    )
    # nipype turns a relative value into a path when it reloads saved outputs, unless
    # the trait also accepts a string. An Enum does not count as one.
    sdc_warp_transforms = OutputMultiObject(
        traits.Either(File(exists=True), traits.String(regex='^identity$')),
        desc='ANTs-ordered transforms that move the SDC displacement field from the '
        'corrected DWI frame to the output (ACPC) grid, for volume 0',
    )
    hmc_corrected_transforms = OutputMultiObject(
        traits.Either(File(exists=True), traits.String(regex='^identity$')),
        desc='ANTs-ordered transforms that move an image already in the head-motion-'
        'corrected DWI frame (such as the SHORELine CNR map) to the output grid, '
        'for volume 0',
    )
    log_cmdline = File(desc='a list of command lines used to apply transforms')


class ComposeTransforms(SimpleInterface):
    """Chain each volume's transforms to the output grid and compose its affines.

    The chain is handed to ``antsApplyTransforms`` as is. A composite warp sampled on
    the output grid gives the same image, at three times the size of the volume.
    """

    input_spec = ComposeTransformsInputSpec
    output_spec = ComposeTransformsOutputSpec

    #: Transform stages, native-to-target. Reversed for ANTs before use.
    #: gradwarp sits between hmc and fieldwarp, matching TORTOISE's
    #: FINALDATA.cxx:930-976 composite order.
    _TRANSFORM_STAGES = TRANSFORM_STAGES

    @classmethod
    def _transform_order_names(cls):
        return list(cls._TRANSFORM_STAGES)

    @classmethod
    def _stage_names(cls, included, drop=()):
        """Return the stages of ``included`` that are not in ``drop``, in stage order.

        ``drop`` names the stages an output space leaves out of the chain: a
        ``dwiref`` output stops before the coregistration (and, at the
        distortion-group level, before the subject-template stages), so its chain
        ends in the reference frame instead of ACPC.
        """
        return [name for name in included if name not in set(drop)]

    @classmethod
    def _sdc_warp_stage_names(cls, included):
        """Return the stages that move the SDC displacement field to the output grid.

        The susceptibility warp *is* the ``fieldwarp`` stage, applied to the DWI
        after ``hmc`` and ``gradwarp`` (see :attr:`_TRANSFORM_STAGES`). It
        therefore lives in the motion- and gradwarp-corrected DWI frame, so only
        the stages that move that frame to the output grid remain: the
        intramodal-template stages, the b=0-to-T1w coregistration and the trailing
        transform. ``hmc``, ``gradwarp`` and ``fieldwarp`` itself are dropped
        (re-applying them would double-count). ``included`` is the stage names
        actually present, in :attr:`_TRANSFORM_STAGES` order, after any
        ``drop_stages`` were removed.
        """
        drop = {'hmc', 'gradwarp', 'fieldwarp'}
        return [name for name in included if name not in drop]

    @classmethod
    def _hmc_corrected_stage_names(cls, included):
        """Return the stages that move an image in the head-motion-corrected frame.

        ``hmc`` is the stage nearest the raw data, so an image computed after it --
        the SHORELine CNR map is built from the motion-corrected volumes -- needs
        every other stage but not ``hmc``. Applying volume 0's ``hmc`` to it would
        move it by that volume's head motion. ``included`` is the stage names
        actually present, in :attr:`_TRANSFORM_STAGES` order.
        """
        return [name for name in included if name != 'hmc']

    def _run_interface(self, runtime):
        dwi_files = self.inputs.dwi_files
        num_dwis = len(dwi_files)

        # concatenate transformations to get into the desired output space
        image_transforms = []
        image_transform_names = []

        def include_transform(transform):
            if not isdefined(transform):
                return False
            LOGGER.info('Including %s', transform)
            return len(transform) == num_dwis

        hmc_affines = self.inputs.hmc_affines
        fieldwarps = self.inputs.fieldwarps
        if isdefined(fieldwarps):
            if len(fieldwarps) == 1:
                LOGGER.info('using a single fieldwarp for all DWI files')
                fieldwarps = fieldwarps * num_dwis
            elif len(fieldwarps) == num_dwis:
                LOGGER.info('using DRBUDDI warps!')
            else:
                LOGGER.info('No Fieldwarps will be used')

        gradwarp = self.inputs.gradwarp
        if isdefined(gradwarp) and len(gradwarp) == 1:
            LOGGER.info('using a single gradwarp field for all DWI files')
            gradwarp = gradwarp * num_dwis

        # The affine transform to the t1 can come from hmcsdc or the dwiref
        coreg_to_t1 = traits.Undefined
        if isdefined(self.inputs.dwiref_to_t1_affine):
            if isdefined(self.inputs.hmcsdc_dwi_ref_to_t1w_affine):
                LOGGER.warning('Two b0 to t1 transforms are provided: using the dwiref')
            coreg_to_t1 = self.inputs.dwiref_to_t1_affine
        else:
            coreg_to_t1 = self.inputs.hmcsdc_dwi_ref_to_t1w_affine
        if isdefined(coreg_to_t1):
            coreg_to_t1 = [coreg_to_t1] * num_dwis

        # Handle transforms to dwiref transforms
        dwiref_transforms = self.inputs.b0_to_dwiref_transforms
        dwiref_affine = traits.Undefined
        dwiref_warp = traits.Undefined
        if isdefined(dwiref_transforms):
            dwiref_affine = [dwiref_transforms[0]] * num_dwis
            if len(dwiref_transforms) == 2:
                dwiref_warp = [dwiref_transforms[1]] * num_dwis
            elif len(dwiref_transforms) > 2:
                raise Exception('Unsupported dwiref transform')

        # The same transform after ACPC for every image, such as ACPC to anat
        trailing = self.inputs.trailing_transform
        if isdefined(trailing):
            trailing = [trailing] * num_dwis

        by_name = {
            'hmc': hmc_affines,
            'gradwarp': gradwarp,
            'fieldwarp': fieldwarps,
            'to b=0 affine': dwiref_affine,
            'to b=0 warp': dwiref_warp,
            'b=0 to T1w': coreg_to_t1,
            'to output space': trailing,
        }
        kept = self._stage_names(self._TRANSFORM_STAGES, self.inputs.drop_stages)
        transform_order = [(by_name[name], name) for name in kept]

        for transform_list, transform_name in transform_order:
            LOGGER.info(transform_name)
            if include_transform(transform_list):
                image_transforms.append(transform_list)
                image_transform_names.append(transform_name)

        if not image_transforms:
            # Nothing is left to apply (eddy, resampled into its own reference frame):
            # an explicit identity, so every consumer still gets one file per volume.
            identity = str(load_data('itkIdentityTransform.txt'))
            LOGGER.info('No transform stage remains: resampling with an identity')
            self._results['out_affines'] = [identity] * num_dwis
            self._results['transform_lists'] = [[identity] for _ in range(num_dwis)]
            self._results['sdc_warp_transforms'] = ['identity']
            self._results['hmc_corrected_transforms'] = ['identity']
            return runtime

        # Check that all the transform lists have the same numbers of transforms
        assert all(len(xform_list) == len(image_transforms[0]) for xform_list in image_transforms)

        # The SDC-warp subset, for volume 0 only, in ANTs (reversed) order.
        # Computed here while names and lists are still aligned in stage order.
        sdc_names = self._sdc_warp_stage_names(image_transform_names)
        sdc_lists = [
            tlist
            for tlist, name in zip(image_transforms, image_transform_names, strict=True)
            if name in sdc_names
        ]
        self._results['sdc_warp_transforms'] = [tlist[0] for tlist in reversed(sdc_lists)] or [
            'identity'
        ]
        hmc_corrected_names = self._hmc_corrected_stage_names(image_transform_names)
        hmc_corrected_lists = [
            tlist
            for tlist, name in zip(image_transforms, image_transform_names, strict=True)
            if name in hmc_corrected_names
        ]
        self._results['hmc_corrected_transforms'] = [
            tlist[0] for tlist in reversed(hmc_corrected_lists)
        ] or ['identity']

        # If there is just a coreg transform, then we have everything
        if image_transform_names == ['b=0 to T1w']:
            self._results['out_affines'] = image_transforms[0]
            self._results['transform_lists'] = [[coreg] for coreg in image_transforms[0]]
            return runtime

        # Reverse the order for ANTs
        image_transforms = image_transforms[::-1]

        # List of lists, one list per input file
        xfms_list = [[xfm[image_num] for xfm in image_transforms] for image_num in range(num_dwis)]
        LOGGER.info('Chaining %s transforms', ' -> '.join(image_transform_names))
        self._results['transform_lists'] = xfms_list

        num_threads = self.inputs.num_threads
        if num_threads < 1:
            num_threads = None

        worker_args = [
            (in_file, in_xfm, self.inputs.reference_image, i, runtime.cwd)
            for i, (in_file, in_xfm) in enumerate(zip(dwi_files, xfms_list, strict=True))
        ]
        if num_threads == 1:
            out_files = [_compose_tfms(args) for args in worker_args]
        else:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=num_threads) as pool:
                out_files = list(pool.map(_compose_tfms, worker_args))

        self._results['out_affines'] = [el[0] for el in out_files]

        if self.inputs.save_cmd:
            self._results['log_cmdline'] = os.path.join(runtime.cwd, 'command.txt')
            with open(self._results['log_cmdline'], 'w') as cmdfile:
                print('\n-------\n'.join(el[1] for el in out_files), file=cmdfile)
        return runtime


class ComposeSDCWarpInputSpec(BaseInterfaceInputSpec):
    sdc_warps = InputMultiObject(
        File(exists=True),
        mandatory=True,
        desc='the SDC (susceptibility) displacement fields for volume 0, in the order a '
        'corrected point passes through them on its way back to the distorted data '
        '(e.g. DRBUDDI deformation_FINV alone, or DRBUDDI refinement then TOPUP)',
    )
    to_template_transforms = InputMultiObject(
        traits.Either(File(exists=True), traits.Enum('identity')),
        mandatory=True,
        desc='ANTs-ordered transforms carrying the corrected DWI frame to the output (ACPC) '
        'grid (ComposeTransforms.sdc_warp_transforms)',
    )
    reference_image = File(exists=True, mandatory=True, desc='the output (ACPC) grid')


class ComposeSDCWarpOutputSpec(TraitedSpec):
    sdc_warp_to_template = File(
        exists=True, desc='the SDC displacement field, on the output (ACPC) grid'
    )


class ComposeSDCWarp(SimpleInterface):
    """Express the SDC displacement field on the output (ACPC) grid.

    The susceptibility warp is estimated in the corrected DWI frame. Writing it
    to derivatives means re-expressing it on the ACPC output grid *as a
    transform*, so its displacement vectors are rotated into ACPC world
    coordinates -- a scalar image resample would move the values but leave the
    vectors pointing along the DWI axes.

    With ``A`` the DWI-frame-to-ACPC transform (the inverse of
    ``to_template_transforms``) and ``W`` the SDC warp, the field on the ACPC
    grid is the conjugation ``A o W o A^-1``: at an ACPC point it pulls back to
    the DWI frame, applies ``W``, and pushes forward, so a uniform DWI-frame
    displacement ``d`` becomes ``R d`` where ``R`` is ``A``'s rotation.
    antsApplyTransforms composes, first-applied-first, ``to_template_transforms``
    (ACPC->DWI = ``A^-1``), then ``W``, then the inverse of
    ``to_template_transforms`` (``A``); ``-o [field, 1]`` writes the composite as
    a displacement field on the reference grid. Affine stages are inverted on the
    fly; a non-linear stage (a non-default intramodal-template warp) is inverted
    numerically first.

    Several ``sdc_warps`` make ``W`` their composition, applied to a point in the
    order given: for TOPUP+DRBUDDI, DRBUDDI's refinement carries a corrected
    point into the TOPUP-corrected series, and TOPUP's field carries it on to
    the distorted data.
    """

    input_spec = ComposeSDCWarpInputSpec
    output_spec = ComposeSDCWarpOutputSpec

    def _run_interface(self, runtime):
        import SimpleITK as sitk

        forward = [t for t in self.inputs.to_template_transforms if t != 'identity']
        out_file = os.path.join(runtime.cwd, 'sdc_warp_to_template.nii.gz')

        # A^-1 (forward, ACPC->DWI), then W, then A (reverse of forward, inverted).
        sdc_warps = list(self.inputs.sdc_warps)
        transforms = list(forward) + sdc_warps
        invert_flags = [False] * (len(forward) + len(sdc_warps))
        for transform in reversed(forward):
            if transform.endswith(('.nii', '.nii.gz')):
                # antsApplyTransforms can invert an affine on the fly but not a
                # displacement field, so a nonlinear stage is inverted here.
                inverse = fname_presuffix(transform, suffix='_inverse', newpath=runtime.cwd)
                sitk.WriteImage(invert_displacement_field(transform), inverse)
                transforms.append(inverse)
                invert_flags.append(False)
            else:
                transforms.append(transform)
                invert_flags.append(True)

        xfm = ants.ApplyTransforms(
            dimension=3,
            # input_image is ignored because print_out_composite_warp_file is True
            input_image=self.inputs.reference_image,
            reference_image=self.inputs.reference_image,
            transforms=transforms,
            invert_transform_flags=invert_flags,
            output_image=out_file,
            print_out_composite_warp_file=True,
            interpolation='LanczosWindowedSinc',
        )
        xfm.terminal_output = 'allatonce'
        xfm.resource_monitor = False
        xfm.run()

        # print_out_composite_warp_file writes a float64 field; store as float32.
        field = nb.load(out_file, mmap=False)
        field.set_data_dtype(np.dtype('float32'))
        field.to_filename(out_file)

        self._results['sdc_warp_to_template'] = out_file
        return runtime


class GradientRotationInputSpec(BaseInterfaceInputSpec):
    affine_transforms = InputMultiObject(File(exists=True), desc='ITK affine transforms')
    original_images = InputMultiObject(
        File(exists=True), desc='NIfTI images corresponding to bvals, bvecs'
    )
    bvec_files = InputMultiObject(
        File(exists=True),
        desc='list of split bvec files, must correspond to a non-oblique image/reference frame.',
        mandatory=True,
    )
    bval_files = InputMultiObject(
        File(exists=True), desc='list of split bval files', mandatory=True
    )


class GradientRotationOutputSpec(TraitedSpec):
    bvals = File(exists=True)
    bvecs = File(exists=True)
    log_cmdline = File(exists=True)


class GradientRotation(SimpleInterface):
    """Reorient gradients according to transforms."""

    input_spec = GradientRotationInputSpec
    output_spec = GradientRotationOutputSpec

    def _run_interface(self, runtime):
        out_root = os.path.join(runtime.cwd, 'rotated')

        # Simple concatenation of bvals
        bval_fname = out_root + '.bval'
        concatenate_bvals(self.inputs.bval_files, bval_fname)
        self._results['bvals'] = bval_fname

        bvec_fname = out_root + '.bvec'
        bvecs = concatenate_bvecs(self.inputs.bvec_files)
        commands = bvec_rotation(bvecs, self.inputs.affine_transforms, bvec_fname, runtime)
        self._results['bvecs'] = bvec_fname

        self._results['log_cmdline'] = os.path.join(runtime.cwd, 'command.txt')
        with open(self._results['log_cmdline'], 'w') as cmdfile:
            print('\n-------\n'.join(commands), file=cmdfile)
        return runtime


class LocalGradientRotationInputSpec(GradientRotationInputSpec):
    warp_transforms = InputMultiObject(File(exists=True), desc='Warps')
    mask_image = File(exists=True, desc='brain mask in the output space')
    bvec_files = InputMultiObject(File(exists=True), desc='list of split bvec files')


class LocalGradientRotationOutputSpec(TraitedSpec):
    local_bvecs = File(exists=True)
    log_cmdline = File(exists=True)


class LocalGradientRotation(SimpleInterface):
    input_spec = LocalGradientRotationInputSpec
    output_spec = LocalGradientRotationOutputSpec

    def _run_interface(self, runtime):
        out_root = os.path.join(runtime.cwd, 'rotated')
        # Create the local bvecs
        local_bvec_fname = out_root + '_local_bvecs.nii.gz'
        self._results['local_bvecs'] = local_bvec_fname
        original_bvecs = concatenate_bvecs(self.inputs.bvec_files)
        commands = local_bvec_rotation(
            original_bvecs,
            self.inputs.warp_transforms,
            self.inputs.mask_image,
            runtime,
            local_bvec_fname,
        )
        self._results['log_cmdline'] = os.path.join(runtime.cwd, 'command.txt')
        with open(self._results['log_cmdline'], 'w') as cmdfile:
            print('\n-------\n'.join(commands[1]), file=cmdfile)
        return runtime


def get_fsl_motion_params(itk_file, ref_file, working_dir):
    import SimpleITK as sitk

    tmp_itk_file = fname_presuffix(itk_file, newpath=working_dir, suffix='_itk.tfm', use_ext=False)
    tmp_fsl_file = fname_presuffix(itk_file, newpath=working_dir, suffix='_FSL.xfm', use_ext=False)
    # c3d_affine_tool may segfault on some binary ITK .mat files, so
    # round-trip through a text ITK transform first.
    sitk.WriteTransform(sitk.ReadTransform(itk_file), tmp_itk_file)

    # Use the same file for src and ref
    fsl_convert_cmd = [
        'c3d_affine_tool',
        '-ref',
        ref_file,
        '-src',
        ref_file,
        '-itk',
        tmp_itk_file,
        '-ras2fsl',
        '-o',
        tmp_fsl_file,
    ]
    completed = subprocess.run(
        fsl_convert_cmd,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0 or not os.path.exists(tmp_fsl_file):
        raise RuntimeError(
            'Failed to convert ITK transform to FSL matrix with c3d_affine_tool. '
            f'Command: {" ".join(fsl_convert_cmd)} '
            f'Return code: {completed.returncode} '
            f'Stdout: {completed.stdout} '
            f'Stderr: {completed.stderr}'
        )

    def get_measures(line):
        line = line.strip().split()
        return np.array([float(num) for num in line[-3:]])

    def get_image_center(src_fname):
        # returns image center in mm
        src_img = nb.load(src_fname)
        src_aff = src_img.affine
        src_center = (np.array(src_img.shape) - 1) / 2
        src_center_mm = nb.affines.apply_affine(src_aff, src_center)
        src_offsets = src_aff[0:3, 3]
        src_center_mm -= src_offsets
        return src_center_mm

    def get_trans_from_offset(image_center, rotmat):
        # offset[0] = trans[0] + center[0] - [rot[0,0]*center[0]
        # +rot[0,1]*center[1] + rot[0,2]*center[2]]
        trans = np.zeros((3,))
        offsets = rotmat[0:3, 3]
        for i in range(3):
            offpart = offsets[i] - image_center[i]
            rotpart = (
                rotmat[i, 0] * image_center[0]
                + rotmat[i, 1] * image_center[1]
                + rotmat[i, 2] * image_center[2]
            )
            trans[i] = offpart + rotpart
        return trans

    img_center = get_image_center(ref_file)
    c3d_out_xfm = np.loadtxt(fname=tmp_fsl_file, dtype='float')
    [T, Rotmat, Z, S] = decompose44(c3d_out_xfm)
    T = get_trans_from_offset(img_center, c3d_out_xfm)

    flip = np.array([1, -1, -1])
    negflip = np.array([-1, 1, 1])
    Rotmat_to_convert = R.from_matrix(Rotmat)
    Rotvec = Rotmat_to_convert.as_rotvec()

    rotation = Rotvec * negflip
    translation = T * flip
    scale = Z
    shear = S

    return np.concatenate([scale, shear, rotation, translation])


def get_ras_motion_params(itk_file, ref_file):
    """Decompose a per-volume rigid transform into **RAS+** motion parameters.

    Mirror of :func:`get_fsl_motion_params`, but the translation (mm) and
    rotation (rotation-vector radians) are expressed in the scanner-independent
    RAS+ world frame instead of FSL's radiological frame. eddy/SHORELine report
    FSL and DIFFPREP reports LPS; decomposing every backend's transform in RAS
    removes those per-backend axis flips, so the exported motion is directly
    comparable to RAS-defined ground truth regardless of grid orientation.
    """
    import SimpleITK as sitk

    tfm = sitk.ReadTransform(itk_file)
    try:
        aff = sitk.AffineTransform(tfm)
    except RuntimeError:  # composite with a single affine
        aff = sitk.AffineTransform(sitk.CompositeTransform(tfm).GetNthTransform(0))
    mat = np.array(aff.GetMatrix()).reshape(3, 3)
    center = np.array(aff.GetCenter())
    offset = np.array(aff.GetTranslation())
    # ITK stores transforms in LPS: y = mat @ (x - center) + center + offset
    m_lps = np.eye(4)
    m_lps[:3, :3] = mat
    m_lps[:3, 3] = offset + center - mat @ center
    # LPS -> RAS flips x and y
    conv = np.diag([-1.0, -1.0, 1.0, 1.0])
    m_ras = conv @ m_lps @ conv

    _, rotmat, scale, shear = decompose44(m_ras)
    rotation = R.from_matrix(rotmat).as_rotvec()

    src_img = nb.load(ref_file)
    src_center = (np.array(src_img.shape[:3]) - 1) / 2
    center_mm = nb.affines.apply_affine(src_img.affine, src_center) - src_img.affine[:3, 3]
    translation = np.zeros(3)
    for i in range(3):
        translation[i] = (m_ras[i, 3] - center_mm[i]) + (
            m_ras[i, 0] * center_mm[0] + m_ras[i, 1] * center_mm[1] + m_ras[i, 2] * center_mm[2]
        )
    return np.concatenate([scale, shear, rotation, translation])


def match_transforms(dwi_files, transforms, b0_indices):
    original_b0_indices = np.array(b0_indices)
    num_dwis = len(dwi_files)
    num_transforms = len(transforms)

    if num_dwis == num_transforms:
        return transforms

    # Do sanity checks
    if not len(transforms) == len(b0_indices):
        raise Exception('number of transforms does not match number of b0 images')

    # Create a list of which hmc affines go with each of the split images
    nearest_affines = []
    for index in range(num_dwis):
        nearest_b0_num = np.argmin(np.abs(index - original_b0_indices))
        this_transform = transforms[nearest_b0_num]
        nearest_affines.append(this_transform)

    return nearest_affines


def concatenate_bvals(bval_list, out_file):
    """Create an FSL-style bvals file from split bval files."""
    collected_vals = []
    for bval_file in bval_list:
        collected_vals.append(np.loadtxt(bval_file, ndmin=1))
    final_bvals = np.concatenate(collected_vals).squeeze()
    if out_file is not None:
        np.savetxt(out_file, final_bvals, fmt='%i')
    return final_bvals


def voxel_bvecs_to_lps_world(bvecs, affine):
    """Express b-vectors given along an image's voxel axes in the LPS+ world frame.

    QSIPrep keeps b-vectors along the voxel axes of the image they belong to
    (:class:`~qsiprep.interfaces.images.ConformDwi` flips and permutes them with
    the axes). The HMC backends write their per-volume b-vectors in the LPS+
    world frame (``split_bvals_bvecs`` with ``deoblique=True``), which removes the
    image's orientation and obliquity. This applies the same conversion without
    MRtrix3: the rotation part of ``affine`` (its polar factor, so voxel sizes
    and shears drop out) takes the vectors to RAS+ world, and flipping x and y
    takes them to LPS+. Nonzero vectors come out with unit length, as MRtrix3
    writes them.

    Parameters
    ----------
    bvecs : (N, 3) array
        One b-vector per volume, along the image's voxel axes.
    affine : (4, 4) array
        The image's voxel-to-world (RAS+) affine.

    Returns
    -------
    (N, 3) array
        The b-vectors in the LPS+ world frame.
    """
    left, _, right = np.linalg.svd(np.asarray(affine, dtype=float)[:3, :3])
    ras = np.asarray(bvecs, dtype=float) @ (left @ right).T
    norms = np.linalg.norm(ras, axis=1, keepdims=True)
    ras = np.divide(ras, norms, out=np.zeros_like(ras), where=norms > 0)
    return ras * np.array([-1.0, -1.0, 1.0])


class _BVecsToLPSWorldInputSpec(BaseInterfaceInputSpec):
    dwi_file = File(
        exists=True,
        mandatory=True,
        desc='the image whose voxel axes the b-vectors are given along',
    )
    bvec_file = File(
        exists=True,
        mandatory=True,
        desc='FSL-layout bvec file (3 rows), along the voxel axes of dwi_file',
    )


class _BVecsToLPSWorldOutputSpec(TraitedSpec):
    bvec_file = File(exists=True, desc='FSL-layout bvec file (3 rows) in the LPS+ world frame')


class BVecsToLPSWorld(SimpleInterface):
    """Write a series' b-vectors in the LPS+ world frame the HMC backends output.

    Used for the acquired panel of the sampling-scheme report, so that the
    acquired and the preprocessed b-vectors differ only by what preprocessing did
    to them. Only the header of ``dwi_file`` is read.
    """

    input_spec = _BVecsToLPSWorldInputSpec
    output_spec = _BVecsToLPSWorldOutputSpec

    def _run_interface(self, runtime):
        bvecs = np.loadtxt(self.inputs.bvec_file, ndmin=2)
        if bvecs.shape[0] != 3:
            raise ValueError(
                f'{self.inputs.bvec_file} has {bvecs.shape[0]} rows; an FSL bvec file has 3.'
            )

        affine = nb.load(self.inputs.dwi_file).affine
        out_file = fname_presuffix(
            self.inputs.bvec_file,
            suffix='_lpsworld',
            newpath=runtime.cwd,
        )
        np.savetxt(out_file, voxel_bvecs_to_lps_world(bvecs.T, affine).T, fmt='%.8f')
        self._results['bvec_file'] = out_file
        return runtime


def concatenate_bvecs(input_files):
    """Create Dipy-style gradient array (3-columns) from bvec files."""
    if len(input_files) == 1:
        stacked = np.loadtxt(input_files[0])
    else:
        collected_vecs = []
        for bvec_file in input_files:
            collected_vecs.append(np.loadtxt(bvec_file).astype(float))
            stacked = np.row_stack(collected_vecs)
    if not stacked.shape[1] == 3:
        stacked = stacked.T
    return stacked


def write_concatenated_fsl_gradients(bval_files, bvec_files, out_prefix):
    bvec_file = out_prefix + '.bvec'
    bval_file = out_prefix + '.bval'
    stacked_bvecs = concatenate_bvecs(bvec_files)
    np.savetxt(bvec_file, stacked_bvecs.T, fmt='%.8f', delimiter=' ')
    concatenate_bvals(bval_files, bval_file)
    return bval_file, bvec_file


def bvec_rotation(ortho_bvecs, transforms, output_file, runtime):
    """Rotate bvecs using antsApplyTransformsToPoints and antsTransformInfo.

    Parameters
    ----------
    ortho_bvecs : np.ndarray of shape (n, 3)
        bvecs relative to a non-oblique output volume
    transforms : list
        List of transform files that will be applied to the vectors
    output_file : str
        Path to write the new bvec file
    runtime : runtime object
        Nipype node runtime object
    """
    aattp_rotated = []
    commands = []
    for bvec, transform in zip(ortho_bvecs, transforms, strict=False):
        vec, cmd = aattp_rotate_vec(bvec, transform, runtime)
        aattp_rotated.append(vec)
        commands.append(cmd)
    rotated_vecs = np.row_stack(aattp_rotated)
    np.savetxt(output_file, rotated_vecs.T, fmt='%.8f')
    return commands


def aattp_rotate_vec(orig_vec, transform, runtime):
    if (orig_vec**2).sum() == 0:
        return orig_vec, 'b0: No rotation'

    orig_txt = fname_presuffix(
        transform, suffix='_pre_rotation.csv', newpath=runtime.cwd, use_ext=False
    )
    rotated_txt = fname_presuffix(
        transform, suffix='_post_rotation.csv', newpath=runtime.cwd, use_ext=False
    )

    # Save it for ants
    with open(orig_txt, 'w') as bvec_txt:
        bvec_txt.write('x,y,z,t\n0.0,0.0,0.0,0.0\n')
        bvec_txt.write(','.join(map(str, 5 * orig_vec)) + ',0.0\n')

    # Only use the affine transforms for global bvecs
    # Reverse order and inverse to antsApplyTransformsToPoints
    transforms = f'--transform [{transform}, 1]'
    cmd = (
        'antsApplyTransformsToPoints --dimensionality 3 --input '
        + orig_txt
        + ' --output '
        + rotated_txt
        + ' '
        + transforms
    )
    LOGGER.info(cmd)
    os.system(cmd)
    rotated_vec = np.loadtxt(rotated_txt, skiprows=1, delimiter=',')[:, :3]
    rotated_unit_vec = safe_unit_vector(rotated_vec[1] - rotated_vec[0])

    return rotated_unit_vec, cmd


def _compose_tfms(args):
    """Compose the affine transforms of one volume's chain into a single affine."""
    in_file, in_xform, reference_image, index, newpath = args
    affines = [transform for transform in in_xform if '.nii' not in transform]
    out_affine = fname_presuffix(
        in_file, suffix='_affine_xform-%05d.mat' % index, newpath=newpath, use_ext=False
    )
    return compose_affines(reference_image, affines, out_affine)


def compose_affines(reference_image, affine_list, output_file):
    """Use antsApplyTransforms to get a single affine from multiple affines."""
    cmd = f'antsApplyTransforms -d 3 -r {reference_image} -o Linear[{output_file}] '
    cmd += ' '.join([f'--transform {trf}' for trf in affine_list])
    LOGGER.info(cmd)
    os.system(cmd)
    if not os.path.exists(output_file):
        LOGGER.critical(cmd)
        raise AssertionError()
    return output_file, cmd


def create_tensor_image(mask_img, direction, prefix):
    """Create an ANTs tensor image with the tensor for ``direction`` in every mask voxel.

    Set intent as NIFTI_INTENT_SYMMATRIX (1005),
    [dxx, dxy, dyy, dxz, dyz, dzz] are the components
    info from here
    https://github.com/ANTsX/ANTs/wiki/Importing-diffusion-tensor-data-from-other-software
    """
    out_fname = prefix + '_tensor.nii'
    evecs = all_tensor_evecs(direction)
    evals = np.diag([1.0, 0.5, 0.05])
    tensor = np.linalg.multi_dot([evecs, evals, evecs.T])

    temp_components = []
    for direction in ['xx', 'xy', 'xz', 'yy', 'yz', 'zz']:
        this_component = prefix + f'_temp_dtiComp_{direction}.nii.gz'
        LOGGER.info('writing %s', this_component)
        nb.Nifti1Image(
            mask_img.get_fdata() * tensor[tensor_index[direction]],
            mask_img.affine,
            mask_img.header,
        ).to_filename(this_component)
        temp_components.append(this_component)

    compose_cmd = f'ImageMath 3 {out_fname} ComponentTo3DTensor {prefix}_temp_dtiComp_'
    LOGGER.info(compose_cmd)
    os.system(compose_cmd)
    for temp_component in temp_components:
        os.remove(temp_component)

    return out_fname


def reorient_tensor_image(tensor_image, warp_file, mask_img, prefix, output_fname):
    cmds = []
    to_remove = []
    reoriented_tensor_fname = prefix + 'reoriented_tensor.nii'
    reorient_cmd = f'ReorientTensorImage 3 {tensor_image} {reoriented_tensor_fname} {warp_file}'
    LOGGER.info(reorient_cmd)
    os.system(reorient_cmd)
    cmds.append(reorient_cmd)
    to_remove.append(reoriented_tensor_fname)

    # Load the reoriented tensor and get the principal directions out
    reoriented_dt_img = nb.load(reoriented_tensor_fname)
    reoriented_tensor_data = reoriented_dt_img.get_fdata().squeeze()

    mask_data = mask_img.get_fdata() > 0
    output_data = np.zeros(mask_img.shape + (3,))

    reoriented_tensors = reoriented_tensor_data[mask_data]
    reoriented_vectors = np.zeros((reoriented_tensors.shape[0], 3))

    def tensor_from_vec(vec):
        """Build a 3x3 symmetric tensor from [dxx, dxy, dyy, dxz, dyz, dzz]."""
        return np.array(
            [[vec[0], vec[1], vec[3]], [vec[1], vec[2], vec[4]], [vec[3], vec[4], vec[5]]]
        )

    for nrow, row in enumerate(reoriented_tensors):
        row_tensor = tensor_from_vec(row)
        evals, evecs = decompose_tensor(row_tensor)
        reoriented_vectors[nrow] = evecs[:, 0]

    output_data[mask_data] = normalized_vector(reoriented_vectors)
    vector_data = get_vector_nii(output_data, mask_img.affine, mask_img.header)
    vector_data.to_filename(output_fname)
    os.remove(reoriented_tensor_fname)
    os.remove(tensor_image)
    return output_fname, reorient_cmd


def get_vector_nii(data, affine, header):
    hdr = header.copy()
    hdr.set_data_dtype(np.dtype('<f4'))
    hdr.set_intent('vector', (), '')
    return nb.Nifti1Image(data[:, :, :, np.newaxis, :].astype(np.dtype('<f4')), affine, hdr)


def local_bvec_rotation(original_bvecs, warp_transforms, mask_image, runtime, output_fname):
    """Create a vector in each voxel that accounts for nonlinear warps."""
    prefix = os.path.join(runtime.cwd, 'local_bvec_')
    mask_img = nb.load(mask_image)
    mask_data = mask_img.get_fdata()
    b0_image = get_vector_nii(
        np.stack([np.zeros_like(mask_data)] * 3, -1), mask_img.affine, mask_img.header
    )
    commands = []
    rotated_vec_files = []
    for vecnum, (original_bvec, warp_file) in enumerate(
        zip(original_bvecs, warp_transforms, strict=False)
    ):
        num_prefix = prefix + '%03d_' % vecnum
        out_fname = num_prefix + 'rotated.nii.gz'
        # if it's a b0, no rotation needed
        if np.sum(original_bvec**2) == 0:
            b0_image.to_filename(out_fname)
            rotated_vec_files.append(out_fname)
            commands.append('B0: No rotation')
            continue

        # otherwise, rotate it
        tensor_fname = create_tensor_image(mask_img, original_bvec, num_prefix)
        rotated_vector_fname, rotate_cmd = reorient_tensor_image(
            tensor_fname, warp_file, mask_img, num_prefix, out_fname
        )
        commands.append(rotate_cmd)
        rotated_vec_files.append(out_fname)
    concatenated = np.stack(
        [nb.load(img, mmap=False).get_fdata().astype('<f4') for img in rotated_vec_files], -1
    )
    nb.Nifti1Image(concatenated, mask_img.affine, mask_img.header).to_filename(output_fname)
    for temp_file in rotated_vec_files:
        os.remove(temp_file)
    return rotated_vec_files, commands
