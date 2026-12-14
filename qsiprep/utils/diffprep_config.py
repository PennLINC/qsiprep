"""Loading the effective TORTOISE DIFFPREP configuration.

``--diffprep-config`` is read by ``init_diffprep_hmc_wf``, to build DIFFPREP,
and by :mod:`qsiprep.utils.jacobian_provenance`, to decide whether the
eddy-current Jacobian applies. Both load it here so they cannot disagree about
what the file says or which defaults fill it in.
"""

import json
from importlib.resources import files

from .jacobian import ROT_EDDY_CENTERS
from .resources import as_path


def load_diffprep_config(config_path):
    """Load a --diffprep-config JSON, or return defaults."""
    if config_path is None:
        config_path = as_path(files('qsiprep.data') / 'diffprep_params.json')
    with open(config_path) as fobj:
        cfg = json.load(fobj)
    cfg.setdefault('b0_id', -1)
    cfg.setdefault('is_human_brain', True)
    cfg.setdefault('rot_eddy_center', 'isocenter')
    cfg.setdefault('extra_args', [])
    _check_rot_eddy_center(cfg)
    # --hmc-method exposes a single "tortoise" value, so this is the only way to
    # reach DIFFPREP's rigid-only ('motion') or 'cubic' eddy modes.
    cfg.setdefault('correction_mode', 'quadratic')
    # No default for "use_cuda": its absence must stay observable so a shipped
    # default is never mistaken for user intent (see
    # qsiprep.workflows.dwi.diffprep._legacy_use_cuda).
    # Opt-in MAPMRI shell synthesis for DRBUDDI's registration target;
    # None/0 = off.
    cfg.setdefault('drbuddi_synth_shell_bval', None)
    cfg.setdefault('drbuddi_synth_shell_ndirs', 30)
    return cfg


def _check_rot_eddy_center(cfg):
    """Refuse a DIFFPREP center that QSIPrep cannot apply DIFFPREP's transforms about.

    QSIPrep rebuilds each DIFFPREP transform itself, for the output resampling and the
    eddy-current Jacobian, in a frame centered where DIFFPREP's was. The center must
    therefore be one QSIPrep knows, and set only by ``rot_eddy_center``: TORTOISE keeps
    the last ``--rot_eddy_center`` on its command line, so one in ``extra_args`` would
    move DIFFPREP's center without moving QSIPrep's. TORTOISE also reads any unknown
    value as ``center_slice``.
    """
    center = cfg['rot_eddy_center']
    if center not in ROT_EDDY_CENTERS:
        raise ValueError(
            f'"rot_eddy_center" in the DIFFPREP configuration is {center!r}; it must be one '
            f'of {", ".join(repr(value) for value in ROT_EDDY_CENTERS)}.'
        )
    if any(arg.startswith('--rot_eddy_center') for arg in ' '.join(cfg['extra_args']).split()):
        raise ValueError(
            'The DIFFPREP configuration passes --rot_eddy_center in "extra_args". Set the '
            '"rot_eddy_center" key instead: QSIPrep applies DIFFPREP\'s transforms about '
            'that center, and a center given in "extra_args" would reach DIFFPREP only.'
        )
