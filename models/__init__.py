"""Model factory module for the FourLLIE enhancement framework."""

import logging

logger = logging.getLogger('base')


def create_model(opt: dict):
    """Create and return the enhancement model.

    Args:
        opt: Configuration dictionary parsed from YAML.

    Returns:
        An instance of enhancement_model.
    """
    from .enhancement_model import enhancement_model as M
    m = M(opt)
    logger.info('Model [{:s}] is created.'.format(m.__class__.__name__))
    return m
