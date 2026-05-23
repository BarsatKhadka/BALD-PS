"""BALD-PS: active-learning specification inference.

A natural-language requirement is ambiguous. This package samples a
distribution of formal specifications from LLMs, finds inputs on which they
disagree, asks an oracle to resolve the disagreement, and certifies the
surviving spec by an implementation ensemble.
"""

__all__ = ["__version__"]
__version__ = "0.1.0"
