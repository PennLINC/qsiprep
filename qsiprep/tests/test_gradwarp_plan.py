"""Resolution of the per-unit gradwarp plan from ImageType and the CLI flags."""

import pytest

from qsiprep import config
from qsiprep.tests.preproc_factory import make_preproc_unit
from qsiprep.workflows.dwi.gradwarp import _reset_plan_logging, resolve_gradwarp_plan

DWI = '/data/sub-01_dwi.nii.gz'
COEFF = '/opt/coeff.grad'


@pytest.fixture(autouse=True)
def _reset_config():
    # resolve_gradwarp_plan suppresses exact repeats of a rendered log line, so
    # that memory has to be cleared between tests or one test can silence
    # another's expected message.
    _reset_plan_logging()
    config.workflow.gradient_file = None
    config.workflow.ignore = []
    config.workflow.force = []
    yield
    _reset_plan_logging()
    config.workflow.gradient_file = None
    config.workflow.ignore = []
    config.workflow.force = []


def _unit(image_type=None, manufacturer='SIEMENS', files=(DWI,), per_file=None):
    metadata = {'Manufacturer': manufacturer}
    if image_type is not None:
        metadata['ImageType'] = image_type
    return make_preproc_unit(list(files), metadata=metadata, per_file_metadata=per_file)


def test_no_gradient_file_means_no_plan():
    """Test that no gradient file means no plan.

    ImageType is never consulted when the feature is off.
    """
    assert resolve_gradwarp_plan(_unit(['ORIGINAL', 'PRIMARY'])) is None


def test_ignore_gradwarp_disables_everything():
    config.workflow.gradient_file = COEFF
    config.workflow.ignore = ['gradwarp']
    assert resolve_gradwarp_plan(_unit()) is None


@pytest.mark.parametrize(
    ('image_type', 'expected'),
    [
        (None, '3D'),
        (['ORIGINAL', 'PRIMARY', 'M', 'ND'], '3D'),
        (['ORIGINAL', 'PRIMARY', 'M', 'ND', 'DIS2D'], '1D'),
        (['ORIGINAL', 'PRIMARY', 'M', 'ND', 'DIS3D'], None),
        (['ORIGINAL', 'DIS2D', 'DIS3D'], None),
    ],
)
def test_warp_dim_from_image_type(image_type, expected):
    config.workflow.gradient_file = COEFF
    plan = resolve_gradwarp_plan(_unit(image_type))
    assert plan is not None
    assert plan.warp_dim == expected
    assert plan.basis == 'metadata'


@pytest.mark.parametrize(
    ('image_type_text', 'expected'),
    [
        (['ORIGINAL', 'PRIMARY', 'M', 'ND', 'NORM'], '3D'),
        (['ORIGINAL', 'PRIMARY', 'M', 'DIS2D'], '1D'),
        (['ORIGINAL', 'PRIMARY', 'M', 'NORM', 'DIS3D', 'DIS2D'], None),
        ('ORIGINAL\\PRIMARY\\M\\DIS3D\\DIS2D', None),
    ],
)
def test_warp_dim_from_image_type_text(image_type_text, expected):
    """Test that the distortion flags are also read from ImageTypeText.

    Siemens XA sidecars carry four values in ImageType and keep DIS2D/DIS3D in
    ImageTypeText.
    """
    config.workflow.gradient_file = COEFF
    unit = make_preproc_unit(
        [DWI],
        metadata={
            'Manufacturer': 'SIEMENS',
            'ImageType': ['ORIGINAL', 'PRIMARY', 'M', 'NONE'],
            'ImageTypeText': image_type_text,
        },
    )
    assert resolve_gradwarp_plan(unit).warp_dim == expected


def test_image_type_may_be_a_bare_string():
    """Test that ImageType may be a bare string.

    Some converters write ImageType as a backslash-joined string.
    """
    config.workflow.gradient_file = COEFF
    plan = resolve_gradwarp_plan(_unit('ORIGINAL\\PRIMARY\\M\\DIS2D'))
    assert plan.warp_dim == '1D'


@pytest.mark.parametrize(
    ('forced', 'expected'),
    [('gradwarp3D', '3D'), ('gradwarp1D', '1D')],
)
def test_force_overrides_metadata(forced, expected):
    """Test that --force overrides the metadata.

    --force pins the warp dimensionality; ImageType is not consulted.
    """
    config.workflow.gradient_file = COEFF
    config.workflow.force = [forced]
    plan = resolve_gradwarp_plan(_unit(['ORIGINAL', 'DIS3D']))
    assert plan.warp_dim == expected
    assert plan.basis == 'forced'


def test_forcing_both_dimensionalities_is_rejected():
    """Test that forcing both dimensionalities is rejected.

    validate_gradient_flags catches this at parse time, but a loaded config
    file never passes through the CLI validator.
    """
    config.workflow.gradient_file = COEFF
    config.workflow.force = ['gradwarp1D', 'gradwarp3D']
    with pytest.raises(ValueError, match='mutually exclusive'):
        resolve_gradwarp_plan(_unit())


def test_repeating_one_dimensionality_is_not_a_contradiction():
    """Test that repeating one dimensionality is not a contradiction.

    One dimensionality named twice is still one dimensionality.
    """
    config.workflow.gradient_file = COEFF
    config.workflow.force = ['gradwarp1D', 'gradwarp1D']
    plan = resolve_gradwarp_plan(_unit())
    assert plan.warp_dim == '1D'
    assert plan.basis == 'forced'


def test_force_leaves_unrelated_force_values_alone():
    """Test that unrelated --force values are left alone.

    --force takes a list; a non-gradwarp value must not pin anything.
    """
    config.workflow.gradient_file = COEFF
    config.workflow.force = ['sdc-anat-reference']
    plan = resolve_gradwarp_plan(_unit(['ORIGINAL', 'DIS2D']))
    assert plan.warp_dim == '1D'
    assert plan.basis == 'metadata'


def test_mixed_image_types_take_the_minimum_warp(caplog):
    """Test that mixed image types take the minimum warp.

    A unit is concatenated before HMC and shares one field, so the members
    must agree. Under-correcting is recoverable; double-correcting is not.
    """
    config.workflow.gradient_file = COEFF
    other = '/data/sub-01_run-2_dwi.nii.gz'
    plan = resolve_gradwarp_plan(
        _unit(
            ['ORIGINAL', 'PRIMARY'],
            files=(DWI, other),
            per_file={other: {'ImageType': ['ORIGINAL', 'DIS2D']}},
        )
    )
    assert plan.warp_dim == '1D'
    assert other in caplog.text


def test_consistent_image_types_do_not_warn(caplog):
    config.workflow.gradient_file = COEFF
    other = '/data/sub-01_run-2_dwi.nii.gz'
    resolve_gradwarp_plan(_unit(['ORIGINAL', 'DIS2D'], files=(DWI, other)))
    assert 'disagree' not in caplog.text


@pytest.mark.parametrize(
    ('manufacturer', 'expected'),
    [
        ('GE MEDICAL SYSTEMS', True),
        ('ge medical systems', True),
        ('  GE  ', True),
        ('SIEMENS', False),
        ('Philips Medical Systems', False),
        ('', False),
    ],
)
def test_is_ge_detection(manufacturer, expected):
    """Test the GE manufacturer detection.

    Manufacturer is free text from DICOM, so variants must be handled.

    Resolved on a ``DIS3D`` unit so the detection can be observed on its own:
    a GE unit that would get a spatial field is refused outright (see
    ``test_ge_coefficients_are_refused``), but ``is_ge`` still has to be right,
    because ``grad_dev`` is produced either way and passes it to
    ``CreateGradientNonlinearityBMatrix --isGE``.
    """
    config.workflow.gradient_file = COEFF
    plan = resolve_gradwarp_plan(_unit(['ORIGINAL', 'DIS3D'], manufacturer=manufacturer))
    assert plan.is_ge is expected


def test_plan_carries_the_coefficient_file():
    config.workflow.gradient_file = COEFF
    assert resolve_gradwarp_plan(_unit()).coeff_file == COEFF


def test_resolving_the_same_unit_repeatedly_logs_once(caplog):
    """Test that resolving the same unit repeatedly logs once.

    One unit is resolved three times (base, the HMC backend, finalize).

    Without suppression, one plan prints as three, and the mixed-``ImageType``
    warning prints as three separate problems.
    """
    config.workflow.gradient_file = COEFF
    unit = _unit()
    with caplog.at_level('INFO', logger='nipype.workflow'):
        for _ in range(3):
            resolve_gradwarp_plan(unit)

    assert caplog.text.count('spatial warp 3D') == 1


def test_a_different_unit_still_logs(caplog):
    """Test that a different unit still logs.

    Suppression is per rendered message, and every message names the unit.
    """
    config.workflow.gradient_file = COEFF
    with caplog.at_level('INFO', logger='nipype.workflow'):
        resolve_gradwarp_plan(_unit())
        resolve_gradwarp_plan(_unit(files=('/data/sub-02_dwi.nii.gz',)))

    assert caplog.text.count('spatial warp 3D') == 2


def test_repeated_mixed_image_type_warnings_are_suppressed(caplog):
    config.workflow.gradient_file = COEFF
    other = '/data/sub-01_run-2_dwi.nii.gz'
    unit = _unit(
        ['ORIGINAL', 'PRIMARY'],
        files=(DWI, other),
        per_file={other: {'ImageType': ['ORIGINAL', 'DIS2D']}},
    )
    with caplog.at_level('WARNING', logger='nipype.workflow'):
        for _ in range(3):
            resolve_gradwarp_plan(unit)

    assert caplog.text.count('disagree about scanner gradwarp correction') == 1
