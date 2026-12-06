"""Ecosystem evaluation runner, real-repository benchmark suite, corpus curation, and statistical primitives."""

from .corpus_curator import curate_pools
from .ecosystem_runner import scan_repository_pool
from .efficiency_onboarding import run_efficiency_and_onboarding_benchmark
from .llm_benchmark import main as run_llm_benchmark_cli
from .real_benchmark import DEFAULT_BENCHMARK_MANIFEST, run_real_benchmark_evaluation
from .stats import (
    cliffs_delta,
    cohens_kappa,
    holm_bonferroni,
    mcnemar_exact,
    vargha_delaney_a12,
    wilcoxon_signed_rank,
    wilson_ci,
)

__all__ = [
    "DEFAULT_BENCHMARK_MANIFEST",
    "curate_pools",
    "scan_repository_pool",
    "run_real_benchmark_evaluation",
    "run_llm_benchmark_cli",
    "wilson_ci",
    "mcnemar_exact",
    "cliffs_delta",
    "vargha_delaney_a12",
    "wilcoxon_signed_rank",
    "holm_bonferroni",
    "cohens_kappa",
]
