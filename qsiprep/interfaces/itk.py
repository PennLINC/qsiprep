# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
"""ITK files handling."""

import glob
import os
import os.path as op
import subprocess
from mimetypes import guess_type

import nibabel as nb
import nilearn.image as nim
import numpy as np
import SimpleITK as sitk
from dipy.core import geometry as geom
from nipype import logging
from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    File,
    InputMultiObject,
    OutputMultiObject,
    SimpleInterface,
    TraitedSpec,
    traits,
)
from nipype.utils.filemanip import fname_presuffix
from niworkflows.viz.utils import compose_view
from scipy import ndimage

from ..utils.bids import find_bval
from ..viz.utils import plot_acpc

LOGGER = logging.getLogger('nipype.interface')


class _InvertITKAffineInputSpec(BaseInterfaceInputSpec):
    in_file = InputMultiObject(
        File(exists=True),
        mandatory=True,
        desc='ITK affine/rigid transform (.mat); a one-element list is accepted because '
        "ANTs' forward_transforms arrives as a list",
    )


class _InvertITKAffineOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='the inverse transform, as AffineTransform_double_3_3')


class InvertITKAffine(SimpleInterface):
    """Write the inverse of an ITK ``.mat`` affine or rigid transform.

    ANTs' ``reverse_transforms`` is the forward ``.mat`` with an inverse flag that the file
    cannot carry, so a derivative written from it under a ``from-A_to-B`` name would hold the
    ``from-B_to-A`` matrix. This computes the inverse (with ITK's fixed-centre convention
    folded in) and writes a plain ``AffineTransform_double_3_3`` with a zero centre.
    """

    input_spec = _InvertITKAffineInputSpec
    output_spec = _InvertITKAffineOutputSpec

    def _run_interface(self, runtime):
        in_files = self.inputs.in_file
        if len(in_files) != 1:
            raise ValueError(f'InvertITKAffine takes exactly one transform, got {in_files}')
        self._results['out_file'] = invert_itk_affine(
            in_files[0],
            fname_presuffix(in_files[0], suffix='_inverse', newpath=runtime.cwd),
        )
        return runtime


#: Head movement between a fieldmap and the b=0 reference above which QSIPrep warns.
FIELDMAP_MAX_ROTATION_DEG = 5.0
FIELDMAP_MAX_DISPLACEMENT_MM = 10.0


def linear_transform_matrix(transform):
    """Return the 4x4 LPS point map (fixed -> moving) of a linear ITK transform.

    The map is read off where the transform sends the origin and the unit vectors, so
    Euler, affine, translation and composite transforms, their centres of rotation and
    the composite application order all come from ITK rather than from a re-implementation.

    Parameters
    ----------
    transform : str or :obj:`os.PathLike` or :class:`SimpleITK.Transform`
        A transform file (``.txt``, ``.mat`` or ``.h5``) or an in-memory transform.

    Returns
    -------
    :obj:`numpy.ndarray`
        4x4 homogeneous matrix mapping fixed-image points to moving-image points, in LPS mm.
    """
    if not isinstance(transform, sitk.Transform):
        transform = sitk.ReadTransform(str(transform))
    origin = np.array(transform.TransformPoint((0.0, 0.0, 0.0)))
    out = np.eye(4)
    out[:3, 3] = origin
    for axis in range(3):
        unit = [0.0, 0.0, 0.0]
        unit[axis] = 1.0
        out[:3, axis] = np.array(transform.TransformPoint(unit)) - origin
    return out


def linear_transform(transform):
    """Return a linear ITK transform as its typed ``SimpleITK`` object.

    The result answers ``GetMatrix()``, ``GetTranslation()`` and ``GetCenter()`` (and
    ``GetAngleX()`` etc. for a rigid), so callers never index into ``GetParameters()``.

    Parameters
    ----------
    transform : str or :obj:`os.PathLike` or :class:`SimpleITK.Transform`
        A transform file or an in-memory transform. A one-member composite (ANTs' ``.h5``
        output) is unwrapped.

    Returns
    -------
    :class:`SimpleITK.Transform`
        The downcast transform (``Euler3DTransform``, ``AffineTransform``, ...).

    Raises
    ------
    ValueError
        If the transform is a composite with several members, which has no single
        translation; use :func:`linear_transform_matrix` for the combined map.
    """
    if not isinstance(transform, sitk.Transform):
        transform = sitk.ReadTransform(str(transform))
    transform = transform.Downcast()
    if isinstance(transform, sitk.CompositeTransform):
        if transform.GetNumberOfTransforms() != 1:
            raise ValueError(
                f'{transform.GetNumberOfTransforms()} transforms in the composite; '
                'use linear_transform_matrix for the combined map'
            )
        transform = transform.GetNthTransform(0).Downcast()
    return transform


def affine_from_matrix(matrix):
    """Build a zero-centre ``SimpleITK.AffineTransform`` from a 4x4 LPS point map.

    Parameters
    ----------
    matrix : array-like
        4x4 homogeneous matrix mapping fixed-image points to moving-image points, in LPS mm.

    Returns
    -------
    :class:`SimpleITK.AffineTransform`
        The same map, with the centre of rotation at the origin.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    out = sitk.AffineTransform(3)
    out.SetMatrix(matrix[:3, :3].ravel().tolist())
    out.SetTranslation(matrix[:3, 3].tolist())
    return out


def invert_itk_affine(in_file, out_file):
    """Invert an ITK ``.mat`` affine or rigid transform, writing ``AffineTransform_double_3_3``.

    Parameters
    ----------
    in_file : str
        The transform to invert.
    out_file : str
        Where to write the inverse, as a zero-centre affine.

    Returns
    -------
    str
        ``out_file``.
    """
    inverse = np.linalg.inv(linear_transform_matrix(in_file))
    sitk.WriteTransform(affine_from_matrix(inverse), out_file)
    return out_file


class _GuardRefinedTransformInputSpec(BaseInterfaceInputSpec):
    initial_transform = File(
        exists=True, mandatory=True, desc='the linear transform the refinement started from'
    )
    refined_transform = File(exists=True, mandatory=True, desc='the refined linear transform')
    initial_similarity = traits.Float(
        mandatory=True,
        desc='registration metric value of the initial transform on its own target '
        '(ANTs convention: lower is better)',
    )
    refined_similarity = traits.Float(
        mandatory=True, desc='registration metric value of the refined transform on its own target'
    )
    reference_image = File(
        exists=True,
        mandatory=True,
        desc='image whose field-of-view centre the reported shift is measured at',
    )


class _GuardRefinedTransformOutputSpec(TraitedSpec):
    out_transform = File(exists=True, desc='the refined transform, or the initial one if rejected')
    accepted = traits.Bool(desc='whether the refinement was kept')
    shift_mm = traits.Float(desc='how far the refinement moved the FOV centre')
    rotation_deg = traits.Float(desc='the rotation the refinement added')


class GuardRefinedTransform(SimpleInterface):
    """Keep a refined linear transform only if it matches its target at least as well.

    A registration that refines an earlier result (a second pass against a better target,
    initialised from the first pass) can run away under random metric sampling, and the first
    pass can fail outright while the second recovers. Neither transform is a safe prior for the
    other, so each is judged by the registration metric on its own target and the better one
    is kept. The shift and rotation between the two are reported for QC.
    """

    input_spec = _GuardRefinedTransformInputSpec
    output_spec = _GuardRefinedTransformOutputSpec

    def _run_interface(self, runtime):
        initial = sitk.ReadTransform(self.inputs.initial_transform)
        refined = sitk.ReadTransform(self.inputs.refined_transform)
        img = nb.load(self.inputs.reference_image)
        centre_ras = img.affine[:3, :3] @ (np.array(img.shape[:3]) / 2.0) + img.affine[:3, 3]
        centre = tuple(float(v) for v in np.diag([-1.0, -1.0, 1.0]) @ centre_ras)  # LPS
        shift = np.array(refined.TransformPoint(centre)) - np.array(initial.TransformPoint(centre))
        rot = linear_transform_matrix(refined)[:3, :3] @ np.linalg.inv(
            linear_transform_matrix(initial)[:3, :3]
        )
        self._results['shift_mm'] = float(np.linalg.norm(shift))
        self._results['rotation_deg'] = float(
            np.degrees(np.arccos(np.clip((np.trace(rot) - 1) / 2, -1, 1)))
        )
        accepted = self.inputs.refined_similarity <= self.inputs.initial_similarity
        self._results['accepted'] = accepted
        if not accepted:
            LOGGER.warning(
                'The refined fieldmap registration matched its target worse than the initial '
                'one (%.4f vs %.4f, %.1f mm / %.1f deg apart); keeping the initial transform.',
                self.inputs.refined_similarity,
                self.inputs.initial_similarity,
                self._results['shift_mm'],
                self._results['rotation_deg'],
            )
        source = self.inputs.refined_transform if accepted else self.inputs.initial_transform
        out_file = fname_presuffix(source, newpath=runtime.cwd, prefix='guarded_')
        sitk.WriteTransform(sitk.ReadTransform(source), out_file)
        self._results['out_transform'] = out_file
        return runtime


class _FieldmapMotionInputSpec(BaseInterfaceInputSpec):
    transform = File(
        exists=True,
        mandatory=True,
        desc='the fieldmap-to-b=0 registration (maps b=0 points to fieldmap points)',
    )
    brain_mask = File(exists=True, mandatory=True, desc='brain mask of the b=0 reference')


class _FieldmapMotionOutputSpec(TraitedSpec):
    motion = traits.Dict(desc='rotation_deg, displacement_mm and large_motion')


class FieldmapMotion(SimpleInterface):
    """Measure how far the head moved between the fieldmap and the b=0 reference.

    Both images are in scanner coordinates, so the transform that registers them is the
    movement of the head. The field depends on how the head lies in the scanner: registering
    the fieldmap aligns it but does not update it, so after a large movement the correction
    is inaccurate even when the registration is perfect. A registration that failed shows up
    here as a large movement too; the two cannot be told apart from the transform.
    """

    input_spec = _FieldmapMotionInputSpec
    output_spec = _FieldmapMotionOutputSpec

    def _run_interface(self, runtime):
        transform = linear_transform_matrix(self.inputs.transform)
        mask = nb.load(self.inputs.brain_mask)
        inside = np.asanyarray(mask.dataobj) > 0
        # Without a brain mask, average over the whole image rather than over nothing
        voxels = np.argwhere(inside if inside.any() else np.ones_like(inside))
        points = nb.affines.apply_affine(mask.affine, voxels) * [-1.0, -1.0, 1.0]  # LPS
        displacement = float(
            np.linalg.norm(nb.affines.apply_affine(transform, points) - points, axis=1).mean()
        )
        self._results['motion'] = _describe_motion(transform, displacement)
        return runtime


def _describe_motion(transform, displacement):
    """Summarize a fieldmap-to-DWI movement, and warn when it is large."""
    cos_angle = (np.trace(transform[:3, :3]) - 1) / 2
    rotation = float(np.degrees(np.arccos(np.clip(cos_angle, -1, 1))))
    large = rotation > FIELDMAP_MAX_ROTATION_DEG or displacement > FIELDMAP_MAX_DISPLACEMENT_MM
    if large:
        LOGGER.warning(
            'The fieldmap was registered to the b=0 reference with a rotation of %.1f deg '
            'and a displacement of %.1f mm (limits: %g deg, %g mm). Either the head moved '
            'between the two scans or the registration failed; in both cases the distortion '
            'correction may be inaccurate.',
            rotation,
            displacement,
            FIELDMAP_MAX_ROTATION_DEG,
            FIELDMAP_MAX_DISPLACEMENT_MM,
        )
    return {'rotation_deg': rotation, 'displacement_mm': displacement, 'large_motion': large}


class _ReversePEMotionInputSpec(BaseInterfaceInputSpec):
    forward_files = InputMultiObject(
        File(exists=True),
        mandatory=True,
        desc='images with the phase encoding of the DWI, in order of preference: the first one '
        'that has a b=0 is the reference',
    )
    reverse_files = InputMultiObject(
        File(exists=True),
        mandatory=True,
        desc='DWI series or EPI fieldmaps with the reverse phase encoding',
    )
    b0_threshold = traits.CInt(100, usedefault=True, desc='volumes below this are b=0s')
    use_flirt = traits.Bool(
        False, usedefault=True, desc='register with FLIRT instead of DIPY (requires FSL)'
    )


class _ReversePEMotionOutputSpec(TraitedSpec):
    motion = traits.List(
        traits.Dict(),
        desc='rotation_deg, displacement_mm and large_motion of each reverse file with a b=0',
    )


class ReversePEMotion(SimpleInterface):
    """Measure how far the head moved between a DWI series and its reverse-PE images.

    TOPUP also estimates this movement, but it loses track of large turns and cannot see
    shifts along the phase encoding direction. The first b=0 of each file is therefore
    registered rigidly to that of the DWI: with FLIRT in workflows that already depend on FSL,
    otherwise with DIPY at 4 mm. Both are good to a few degrees, but DIPY only searches from
    the centers of mass and can misjudge turns of more than about 30 degrees. The movement is
    only reported: no data is resampled with it, and files without a b=0 (the high-b shells of
    a scan split by shell, for example) are left out.
    """

    input_spec = _ReversePEMotionInputSpec
    output_spec = _ReversePEMotionOutputSpec

    def _run_interface(self, runtime):
        threshold = self.inputs.b0_threshold
        self._results['motion'] = []
        forward = (_first_b0(path, threshold) for path in self.inputs.forward_files)
        fixed = next((image for image in forward if image is not None), None)
        if fixed is None:
            LOGGER.warning(
                'None of the images with the phase encoding of the DWI has a b=0: the head '
                'movement of the reverse phase-encoded images is not measured.'
            )
            return runtime
        values = np.asanyarray(fixed.dataobj)
        head = np.argwhere(values > values.mean())[::50]
        points = nb.affines.apply_affine(fixed.affine, head)
        register = _register_with_flirt if self.inputs.use_flirt else _register_with_dipy
        for reverse_file in self.inputs.reverse_files:
            moving = _first_b0(reverse_file, threshold)
            if moving is None:
                LOGGER.warning(
                    '%s has no b=0: its head movement is not measured.', op.basename(reverse_file)
                )
                continue
            matrix = register(fixed, moving, runtime.cwd)
            displacement = np.linalg.norm(nb.affines.apply_affine(matrix, points) - points, axis=1)
            self._results['motion'].append(_describe_motion(matrix, float(displacement.mean())))
        return runtime


def _first_b0(in_file, b0_threshold):
    """Read the first b=0 volume of a DWI series or EPI fieldmap, or None if it has none."""
    image = nb.load(in_file)
    data = image.dataobj
    if len(image.shape) > 3:
        bval_file = find_bval(in_file)
        index = 0
        if bval_file is not None:
            b0s = np.flatnonzero(np.loadtxt(bval_file, ndmin=1) < b0_threshold)
            if not b0s.size:
                return None
            index = int(b0s[0])
        data = data[..., index]
    data = np.asarray(data, dtype='float32')
    if data.min() == data.max():  # a blank volume cannot be registered
        return None
    return nb.Nifti1Image(data, image.affine)


def _register_with_flirt(fixed, moving, cwd):
    """Register two images with FLIRT and return the RAS matrix from fixed to moving."""
    from nipype.interfaces import fsl

    paths, to_world = [], []
    for name, image in (('fixed', fixed), ('moving', moving)):
        # FLIRT's coordinates are the scaled voxel indices only for a left-handed image
        ornt = nb.orientations.ornt_transform(
            nb.io_orientation(image.affine), nb.orientations.axcodes2ornt('LAS')
        )
        image = image.as_reoriented(ornt)
        paths.append(op.join(cwd, f'{name}_b0.nii.gz'))
        image.to_filename(paths[-1])
        scale = np.diag([*nb.affines.voxel_sizes(image.affine), 1.0])
        to_world.append(image.affine @ np.linalg.inv(scale))
    out_matrix = op.join(cwd, 'moving_to_fixed.mat')
    fsl.FLIRT(
        reference=paths[0],
        in_file=paths[1],
        dof=6,
        out_matrix_file=out_matrix,
        out_file=op.join(cwd, 'moving_to_fixed.nii.gz'),
        output_type='NIFTI_GZ',
    ).run(cwd=cwd)
    # FLIRT's matrix takes the moving image to the fixed one
    return to_world[1] @ np.linalg.inv(np.loadtxt(out_matrix)) @ np.linalg.inv(to_world[0])


def _register_with_dipy(fixed, moving, cwd=None):
    """Register two images with DIPY and return the RAS matrix from fixed to moving."""
    from dipy.align.imaffine import (
        AffineRegistration,
        MutualInformationMetric,
        transform_centers_of_mass,
    )
    from dipy.align.transforms import RigidTransform3D, TranslationTransform3D

    fixed_data, fixed_affine = _lowres(fixed)
    moving_data, moving_affine = _lowres(moving)
    registration = AffineRegistration(
        metric=MutualInformationMetric(nbins=32),
        level_iters=[200, 100, 50],
        sigmas=[3, 1, 0],
        factors=[4, 2, 1],
        verbosity=0,
    )
    matrix = transform_centers_of_mass(fixed_data, fixed_affine, moving_data, moving_affine).affine
    for transform in (TranslationTransform3D(), RigidTransform3D()):
        matrix = registration.optimize(
            fixed_data,
            moving_data,
            transform,
            None,
            static_grid2world=fixed_affine,
            moving_grid2world=moving_affine,
            starting_affine=matrix,
        ).affine
    return matrix


def _lowres(image, spacing=4.0):
    """Smooth an image and resample it to a coarser grid with the same axes."""
    zooms = nb.affines.voxel_sizes(image.affine)
    factors = spacing / zooms
    data = ndimage.gaussian_filter(
        np.asarray(image.dataobj, dtype='float64'), spacing / 2 / zooms, mode='nearest'
    )
    shape = [int(np.ceil(n / factor)) for n, factor in zip(data.shape, factors, strict=True)]
    data = ndimage.affine_transform(data, np.diag(factors), output_shape=shape, order=1)
    return data, image.affine @ np.diag([*factors, 1.0])


class _AffineToRigidInputSpec(BaseInterfaceInputSpec):
    affine_transform = InputMultiObject(File(exists=True, mandatory=True))


class _AffineToRigidOutputSpec(TraitedSpec):
    rigid_transform = traits.List(File(exists=True))
    rigid_transform_inverse = traits.List(File(exists=True))
    translation_transform = traits.List(File(exists=True))


class AffineToRigid(SimpleInterface):
    input_spec = _AffineToRigidInputSpec
    output_spec = _AffineToRigidOutputSpec

    def _run_interface(self, runtime):
        if len(self.inputs.affine_transform) > 1:
            raise Exception('Only one transform allowed')
        affine_transform = self.inputs.affine_transform[0]
        rigid_itk, rigid_itk_inverse, translation_itk = itk_affine_to_rigid(
            affine_transform, runtime.cwd
        )
        self._results['rigid_transform'] = [rigid_itk]
        self._results['rigid_transform_inverse'] = [rigid_itk_inverse]
        self._results['translation_transform'] = [translation_itk]
        return runtime


class _ACPCReportInputSpec(BaseInterfaceInputSpec):
    translation_image = File(exists=True, desc='only translated to ACPC', mandatory=True)
    rigid_image = File(exists=True, desc='rigid transformed to ACPC')


class _ACPCReportOutputSpec(TraitedSpec):
    out_report = File(exists=True)


class ACPCReport(SimpleInterface):
    input_spec = _ACPCReportInputSpec
    output_spec = _ACPCReportOutputSpec

    def _run_interface(self, runtime):
        out_report = runtime.cwd + '/ACPCReport.svg'
        translation_img = nb.load(self.inputs.translation_image)
        rigid_img = nb.load(self.inputs.rigid_image)
        # combine images so crop offset captures both
        sum_img = nim.math_img('a + b', a=translation_img, b=rigid_img)
        _, crop_offset = nim.crop_img(sum_img, return_offset=True)

        # Call composer
        compose_view(
            plot_acpc(
                translation_img,
                'moving-image',
                estimate_brightness=True,
                label='Original',
                crop_offset=crop_offset,
                compress=False,
            ),
            plot_acpc(
                rigid_img,
                'fixed-image',
                estimate_brightness=True,
                label='AC-PC',
                crop_offset=crop_offset,
                compress=False,
            ),
            out_file=out_report,
        )
        self._results['out_report'] = out_report

        return runtime


class DisassembleTransformInputSpec(BaseInterfaceInputSpec):
    in_file = File(exists=True, mandatory=True, desc='ANTs composite transform (h5)')
    single_affine = traits.Bool(
        False,
        usedefault=True,
        desc='Fail unless the composite holds exactly one affine transform',
    )


class DisassembleTransformOutputSpec(TraitedSpec):
    out_transforms = OutputMultiObject(File(exists=True))


class DisassembleTransform(SimpleInterface):
    """Sloppy interface to split h5 transforms to a warp and an affine."""

    input_spec = DisassembleTransformInputSpec
    output_spec = DisassembleTransformOutputSpec

    def _run_interface(self, runtime):
        transforms = disassemble_transform(
            self.inputs.in_file,
            runtime.cwd,
            single_affine=self.inputs.single_affine,
        )
        self._results['out_transforms'] = transforms
        return runtime


def _applytfms(args):
    """Apply ANTs' antsApplyTransforms to the input image.

    All inputs are zipped in one tuple to make it digestible by
    multiprocessing's map.
    """
    import nibabel as nb
    from nipype.utils.filemanip import fname_presuffix
    from niworkflows.interfaces.fixes import FixHeaderApplyTransforms as ApplyTransforms

    in_file, in_xform, ifargs, index, newpath = args
    out_file = fname_presuffix(
        in_file, suffix='_xform-%05d' % index, newpath=newpath, use_ext=True
    )

    copy_dtype = ifargs.pop('copy_dtype', False)
    xfm = ApplyTransforms(
        input_image=in_file, transforms=in_xform, output_image=out_file, **ifargs
    )
    xfm.terminal_output = 'allatonce'
    xfm.resource_monitor = False
    runtime = xfm.run().runtime

    if copy_dtype:
        nii = nb.load(out_file)
        in_dtype = nb.load(in_file).get_data_dtype()

        # Overwrite only iff dtypes don't match
        if in_dtype != nii.get_data_dtype():
            nii.set_data_dtype(in_dtype)
            nii.to_filename(out_file)

    return (out_file, runtime.cmdline)


def _arrange_xfms(transforms, num_files, tmp_folder):
    """Arrange the list of transforms that should be applied to each input file.

    Convenience method. Not needed in qsiprep.
    """
    base_xform = ['#Insight Transform File V1.0', '#Transform 0']
    # Initialize the transforms matrix
    xfms_T = []
    for i, tf_file in enumerate(transforms):
        # If it is a deformation field, copy to the tfs_matrix directly
        if guess_type(tf_file)[0] != 'text/plain':
            xfms_T.append([tf_file] * num_files)
            continue

        with open(tf_file) as tf_fh:
            tfdata = tf_fh.read().strip()

        # If it is not an ITK transform file, copy to the tfs_matrix directly
        if not tfdata.startswith('#Insight Transform File'):
            xfms_T.append([tf_file] * num_files)
            continue

        # Count number of transforms in ITK transform file
        nxforms = tfdata.count('#Transform')

        # Remove first line
        tfdata = tfdata.split('\n')[1:]

        # If it is a ITK transform file with only 1 xform, copy to the tfs_matrix directly
        if nxforms == 1:
            xfms_T.append([tf_file] * num_files)
            continue

        if nxforms != num_files:
            raise RuntimeError(
                'Number of transforms (%d) found in the ITK file does not match'
                ' the number of input image files (%d).' % (nxforms, num_files)
            )

        # At this point splitting transforms will be necessary, generate a base name
        out_base = fname_presuffix(
            tf_file, suffix='_pos-%03d_xfm-{:05d}' % i, newpath=tmp_folder.name
        ).format
        # Split combined ITK transforms file
        split_xfms = []
        for xform_i in range(nxforms):
            # Find start token to extract
            startidx = tfdata.index('#Transform %d' % xform_i)
            next_xform = base_xform + tfdata[startidx + 1 : startidx + 4] + ['']
            xfm_file = out_base(xform_i)
            with open(xfm_file, 'w') as out_xfm:
                out_xfm.write('\n'.join(next_xform))
            split_xfms.append(xfm_file)
        xfms_T.append(split_xfms)

    # Transpose back (only Python 3)
    return list(map(list, zip(*xfms_T, strict=False)))


def disassemble_transform(transform_file, cwd, single_affine=False):
    cmd = ['CompositeTransformUtil', '--disassemble', transform_file, 'disassemble']
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=cwd)
    LOGGER.info(' '.join(cmd))
    out, err = proc.communicate()

    if proc.returncode != 0:
        LOGGER.error(
            'CompositeTransformUtil failed (exit %d): %s',
            proc.returncode,
            err.decode(),
        )

    # ANTs v2.4.x names files as {index}_{prefix}_{ClassName}.{ext},
    # while v2.5+ uses {prefix}_{index}_{ClassName}.{ext}.
    # ITK 5.4+ may also report MatrixOffsetTransformBase instead of AffineTransform.
    # Use glob patterns to find the actual output files regardless of naming convention.
    affine_candidates = sorted(
        glob.glob(op.join(cwd, '*disassemble*Affine*.mat'))
        + glob.glob(op.join(cwd, '*disassemble*MatrixOffset*.mat'))
    )
    warp_candidates = sorted(glob.glob(op.join(cwd, '*disassemble*DisplacementField*.nii.gz')))

    if not affine_candidates:
        raise Exception(
            'Unable to unpack composite transform. '
            f'stdout: {out.decode()}, stderr: {err.decode()}, '
            f'files in cwd: {os.listdir(cwd)}'
        )

    if single_affine and len(affine_candidates) != 1:
        raise ValueError(
            f'{transform_file} holds {len(affine_candidates)} affine transforms; '
            'exactly one was expected (an affine followed by a nonlinear warp).'
        )

    transforms = [affine_candidates[0]]
    if warp_candidates:
        transforms.append(warp_candidates[0])
    return transforms


def disassemble_transform_queue(transform_file, cwd, prefix):
    """Split an ITK composite transform into its parts, in the composite's queue order.

    Unlike :func:`disassemble_transform`, which always lists the affine first, this keeps
    the order the transforms are stored in. ANTs stores a forward composite as
    ``[affine, warp]`` and its inverse as ``[inverse warp, inverse affine]``, so the order
    is needed to reassemble either one with other transforms.

    Parameters
    ----------
    transform_file : str
        An ITK composite transform (``.h5``).
    cwd : str
        The directory the parts are written to.
    prefix : str
        A prefix for the part files, unique within ``cwd``. Must not contain digits
        or underscores.

    Returns
    -------
    list of str
        The parts, first in the queue first.
    """
    import re

    cmd = ['CompositeTransformUtil', '--disassemble', op.abspath(transform_file), prefix]
    LOGGER.info(' '.join(cmd))
    proc = subprocess.run(cmd, capture_output=True, cwd=cwd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f'CompositeTransformUtil --disassemble failed on {transform_file} '
            f'(exit {proc.returncode}): {proc.stderr.decode()}'
        )

    # ANTs v2.4.x names the parts {index}_{prefix}_{ClassName}.{ext}, and v2.5+
    # {prefix}_{index}_{ClassName}.{ext}.
    pattern = re.compile(rf'^(?:(\d+)_{prefix}_|{prefix}_(\d+)_)')
    parts = []
    for fname in os.listdir(cwd):
        match = pattern.match(fname)
        if match:
            parts.append((int(match.group(1) or match.group(2)), op.join(cwd, fname)))

    if not parts:
        raise RuntimeError(
            f'CompositeTransformUtil wrote no parts for {transform_file}. '
            f'stdout: {proc.stdout.decode()}, files in {cwd}: {os.listdir(cwd)}'
        )
    return [fname for _, fname in sorted(parts)]


class _AssembleCompositeTransformInputSpec(BaseInterfaceInputSpec):
    transforms = InputMultiObject(
        File(exists=True),
        mandatory=True,
        desc=(
            'Transforms in the order antsApplyTransforms takes them (the first is applied '
            'last to the image). Composite (.h5) transforms are expanded into their parts.'
        ),
    )
    out_file = traits.Str('composite_xfm.h5', usedefault=True, desc='Output file name')


class _AssembleCompositeTransformOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='A single ITK composite transform (.h5)')


class AssembleCompositeTransform(SimpleInterface):
    """Write a chain of transforms as one ITK composite transform.

    The result is equivalent to passing ``transforms``, in the same order, to
    ``antsApplyTransforms``. ``antsApplyTransforms -t A -t B`` maps a reference point
    through ``A`` first, then ``B`` (``B(A(x))``); an ITK composite applies the last
    transform of its queue first, so the queue is the reverse of that list, with each
    composite input
    expanded into its own queue in place. Composites are expanded rather than nested,
    because ITK cannot write a composite inside a composite.
    """

    input_spec = _AssembleCompositeTransformInputSpec
    output_spec = _AssembleCompositeTransformOutputSpec

    def _run_interface(self, runtime):
        queue = []
        for index, transform in enumerate(reversed(self.inputs.transforms)):
            if transform.endswith('.h5'):
                part_dir = op.join(runtime.cwd, f'parts{index:02d}')
                os.makedirs(part_dir, exist_ok=True)
                queue.extend(disassemble_transform_queue(transform, part_dir, 'part'))
            else:
                queue.append(transform)

        out_file = op.join(runtime.cwd, self.inputs.out_file)
        cmd = ['CompositeTransformUtil', '--assemble', out_file, *queue]
        LOGGER.info(' '.join(cmd))
        proc = subprocess.run(cmd, capture_output=True, cwd=runtime.cwd, check=False)
        if proc.returncode != 0 or not op.isfile(out_file):
            raise RuntimeError(
                f'CompositeTransformUtil --assemble failed (exit {proc.returncode}): '
                f'{proc.stderr.decode()}'
            )
        self._results['out_file'] = out_file
        return runtime


def compose_affines(reference_image, affine_list, output_file):
    """Use antsApplyTransforms to get a single affine from multiple affines."""
    cmd = f'antsApplyTransforms -d 3 -r {reference_image} -o Linear[{output_file}, 1] '
    cmd += ' '.join([f'--transform {trf}' for trf in affine_list])
    os.system(cmd)
    assert os.path.exists(output_file)
    return output_file


def itk_affine_to_rigid(transform_file, cwd):
    """Convert an ITK linear transform from affine to rigid.

    Uses c3d_affine_tool and FSL's aff2rigid.
    """
    rigid_mat_file = cwd + '/6DOFrigid.mat'
    translation_mat_file = cwd + '/translation.mat'
    inverse_mat_file = cwd + '/6DOFinverse.mat'
    aff_transform = linear_transform(transform_file)

    full_matrix = np.eye(4)
    full_matrix[:3, :3] = np.array(aff_transform.GetMatrix()).reshape((3, 3), order='C')
    _, _, angles, _, _ = geom.decompose_matrix(full_matrix)
    rot_mat = geom.euler_matrix(angles[0], angles[1], angles[2])

    rigid = sitk.Euler3DTransform()
    rigid.SetCenter(aff_transform.GetCenter())
    rigid.SetTranslation(aff_transform.GetTranslation())
    # Write a translation-only transform
    sitk.WriteTransform(rigid, translation_mat_file)
    # Write the full rigid (translation + rotation) transform
    rigid.SetMatrix(tuple(rot_mat[:3, :3].flatten(order='C')))
    sitk.WriteTransform(rigid, rigid_mat_file)
    # Write the inverse rigid transform
    sitk.WriteTransform(rigid.GetInverse(), inverse_mat_file)

    if False in (
        op.exists(rigid_mat_file),
        op.exists(translation_mat_file),
        op.exists(inverse_mat_file),
    ):
        raise Exception('unable to create rigid AC-PC transform')
    return rigid_mat_file, inverse_mat_file, translation_mat_file
