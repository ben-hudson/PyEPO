#!/usr/bin/env python
# coding: utf-8
"""
Perturbed optimizer
"""

import numpy as np
import torch
from torch.autograd import Function

from pyepo.func.abcmodule import optModule
from pyepo.func.perturbed.utils import _solve_or_cache


class momentMatching(optModule):
    """
    Implements the solution distribution moment calculation from Contextual Preference Distribution Learning (https://arxiv.org/abs/2603.17139).

    The method computes the moments of the solution distribution given samples from
    the predicted cost distribution and the corresponding log-probabilities.
    These moments are matched with those of the observed solution distribution.

    This implementation fixes the number of samples from the solution distribution to 1, like in the paper. T
    The samples under the cost distribution are inputs, and their log-probabilities.

    For example:
    ```
    sol_moments_fn = momentMatching()
    cost = torch.distributions.Normal(pred_cost, pred_cost_scale)
    cost_samples = cost.sample((n_samples,))
    sol_moments = sol_moments_fn(cost_samples, cost.log_prob(cost_samples))
    # moment matching objective
    loss = torch.nn.functional.mse(sol_moments, obs_moments)
    ```
    """

    def __init__(
        self,
        optmodel,
        n_moments: int = 1,
        processes=1,
        seed=135,
        solve_ratio=1,
        dataset=None,
    ):
        super().__init__(optmodel, processes, solve_ratio, dataset=dataset)
        self.n_moments = n_moments
        self.seed = seed

    def forward(self, pred_cost_samples, log_probs):
        with torch.no_grad():
            sol_samples = _solve_or_cache(pred_cost_samples, self)

            if self.n_moments == 1:
                # first moment is just the values because one "sample" per inner expectation
                sol_stats = sol_samples
            elif self.n_moments == 2:
                # outer product of solution: second raw moment
                sol_cov = torch.einsum("...i,...j->...ij", sol_samples, sol_samples)
                sol_stats = torch.cat([sol_samples, sol_cov.flatten(start_dim=-2)], dim=-1)
            else:
                raise ValueError("only 1st and 2nd moments are supported.")

        expected_stats = scoreFunctionGrad.apply(sol_stats, log_probs)
        return expected_stats


class scoreFunctionGrad(Function):
    """
    An autograd function for the score function gradient estimator.

    Estimates gradients of an expectation E_p[f(z)] w.r.t. the parameters of the
    distribution p via the log-derivative trick:

    .. math::
        \\nabla \\mathbb{E}_{p}[f(z)] \\approx \\frac{1}{N} \\sum_{i=1}^{N} f(z_i) \\nabla \\log p(z_i)

    Forward pass computes the sample mean of ``vals`` (the f(z_i) evaluations).
    Backward pass routes gradients only to ``log_probs``, weighting each sample's
    log-probability gradient by its corresponding function value.
    """

    @staticmethod
    def forward(ctx, vals: torch.Tensor, log_probs: torch.Tensor):
        """
        Forward pass for score function gradient estimator

        Args:
            vals (torch.tensor): sample evaluations of shape (N, *D)
            log_probs (torch.tensor): log-probabilities of each sample, shape (N,)

        Returns:
            torch.tensor: sample mean of vals with shape (*D,)
        """
        ctx.save_for_backward(vals, log_probs)
        return vals.mean(dim=0)

    @staticmethod
    def backward(ctx, grad_output):
        """
        Backward pass for score function gradient estimator
        """
        vals, _ = ctx.saved_tensors

        grad_output_ex = grad_output.unsqueeze(0).expand_as(vals)

        n_samples = vals.size(0)
        log_prob_grad = (vals * grad_output_ex / n_samples).sum(dim=-1)

        return None, log_prob_grad
