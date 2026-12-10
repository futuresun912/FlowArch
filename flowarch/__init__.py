"""FlowArch: one budget-conditional generator for one-shot structured LLM compression at any budget.

Modules: model (backbone, data, perplexity, FFN grouping), space (search space, energy, exact DP, moves), teachers (per-anchor search
teachers), generator (nested MeanFlow generator, projection, verifier), deploy (query any budget, optional search), compact
(physically compressed model), latency (measured-latency budget).
"""
__version__ = "1.0.0"
