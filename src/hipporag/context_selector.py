"""Legacy entry point for context selection.
Redirects to the new modular reasoning system in src/hipporag/reasoning/.
"""

import logging
from .reasoning import create_selector

logger = logging.getLogger(__name__)

def ReasoningContextSelector(hipporag):
    """Wrapper to maintain backward compatibility with old imports.
    Returns the appropriate selector instance based on config.
    """
    logger.info("Redirecting legacy ReasoningContextSelector to reasoning.create_selector")
    return create_selector(hipporag)
