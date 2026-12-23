"""Probabilistic simulation of consumer loan portfolios. See AGENTS.md."""
from .model import guide, model
from .portfolio import Portfolio
from .transitions import EmbeddingDecoderNet, Template, construct_transition_logits

__all__ = [
    "EmbeddingDecoderNet",
    "Portfolio",
    "Template",
    "construct_transition_logits",
    "guide",
    "model",
]
