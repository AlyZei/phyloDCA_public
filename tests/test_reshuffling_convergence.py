import matplotlib

matplotlib.use("Agg")

import numpy as np
import torch

from utils.MCMC_reshuffling_torch_perfect import (
    MCMC_columns_pytorch_efficient,
    check_reshuffling_convergence,
)
from utils.PottsEnergies import energy_of_msa

L, Q, M = 6, 4, 40


def _toy_model(seed=0):
    rng = np.random.default_rng(seed)
    J = rng.normal(scale=0.5, size=(L, L, Q, Q)).astype(np.float32)
    J = 0.5 * (J + J.transpose(1, 0, 3, 2))
    for i in range(L):
        J[i, i] = 0.0
    h = rng.normal(scale=0.5, size=(L, Q)).astype(np.float32)
    msa = rng.integers(0, Q, size=(M, L))
    return msa, J, h


def test_tracing_does_not_change_chain_and_matches_reference_energy():
    msa, J, h = _toy_model()

    np.random.seed(1); torch.manual_seed(1)
    plain = MCMC_columns_pytorch_efficient(msa, J, h, T=0.2, scale=1, device="cpu", q=Q, verbose=False)
    np.random.seed(1); torch.manual_seed(1)
    traced, trace = MCMC_columns_pytorch_efficient(
        msa, J, h, T=0.2, scale=1, device="cpu", q=Q, verbose=False, energy_trace_points=10
    )

    assert np.array_equal(plain, traced)
    ref_start = energy_of_msa(msa, torch.tensor(h), torch.tensor(J)).mean().item()
    ref_end = energy_of_msa(traced, torch.tensor(h), torch.tensor(J)).mean().item()
    assert np.isclose(trace["mean_energy"][0], ref_start, atol=1e-4)
    assert np.isclose(trace["mean_energy"][-1], ref_end, atol=1e-4)
    assert trace["steps"][0] == 0
    assert np.all(np.diff(trace["steps"]) > 0)
    assert np.all(np.diff(trace["attempted_swaps"]) >= 0)


def test_check_reshuffling_convergence_runs_and_lowers_energy():
    msa, J, h = _toy_model()
    np.random.seed(2); torch.manual_seed(2)
    res = check_reshuffling_convergence(
        msa, J, h, T=0.2, scale=1.0, extend=2.0, n_points=10, device="cpu", q=Q, verbose=False
    )
    assert res["mean_energy"][-1] < res["mean_energy"][0]
    assert res["steps"][-1] >= res["stop_step"]
    assert "ax" in res
    # Column composition is preserved by construction
    for i in range(L):
        assert np.array_equal(np.sort(msa[:, i]), np.sort(res["reshuffled_MSA"][:, i]))
