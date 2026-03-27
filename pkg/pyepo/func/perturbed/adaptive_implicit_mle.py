#!/usr/bin/env python
# coding: utf-8
"""
Adaptive Implicit Maximum Likelihood Estimator
"""

import numpy as np
import torch

from pyepo.func.abcmodule import optModule
from pyepo.func.utils import sumGammaDistribution
from pyepo.func.perturbed.implicit_mle import implicitMLEFunc
from pyepo.func.perturbed.utils import _solve_or_cache


class adaptiveImplicitMLE(optModule):
    """
    An autograd module for Adaptive Implicit Maximum Likelihood Estimator, which
    adaptively chooses hyperparameter lambda and yields an optimal solution in a
    constrained exponential family distribution via Perturb-and-MAP.

    For AI-MLE, it works as black-box combinatorial solvers, in which constraints
    are known and fixed, but the cost vector needs to be predicted from
    contextual data.

    The AI-MLE approximates the gradient of the optimizer smoothly. Thus, it allows us to
    design an algorithm based on stochastic gradient descent.

    Reference: <https://ojs.aaai.org/index.php/AAAI/article/view/26103>
    """

    def __init__(self, optmodel, n_samples=10, sigma=1.0,
                 distribution=None, two_sides=False,
                 processes=1, solve_ratio=1, dataset=None):
        """
        Args:
            optmodel (optModel): a PyEPO optimization model
            n_samples (int): number of Monte-Carlo samples
            sigma (float): noise temperature for the input distribution
            distribution (distribution): noise distribution
            two_sides (bool): approximate gradient by two-sided perturbation or not
            processes (int): number of processors, 1 for single-core, 0 for all of cores
            solve_ratio (float): the ratio of new solutions computed during training
            dataset (None/optDataset): the training data
        """
        super().__init__(optmodel, processes, solve_ratio, dataset=dataset)
        # number of samples
        self.n_samples = n_samples
        # noise temperature
        self.sigma = sigma
        # noise distribution
        if distribution is None:
            distribution = sumGammaDistribution(kappa=5)
        self.distribution = distribution
        # symmetric perturbation
        self.two_sides = two_sides
        # init adaptive params
        self.alpha = 1.0 # adaptive magnitude alpha
        self.grad_norm_avg = 1 # gradient sparsity estimate
        self.step = 1e-3 # update step for alpha

    def forward(self, pred_cost):
        """
        Forward pass
        """
        sols = adaptiveImplicitMLEFunc.apply(pred_cost, self)
        return sols


class adaptiveImplicitMLEFunc(implicitMLEFunc):
    """
    An autograd function for Adaptive Implicit Maximum Likelihood Estimator
    """
    @staticmethod
    def backward(ctx, grad_output):
        """
        Backward pass for IMLE
        """
        pred_cost, = ctx.saved_tensors
        noises = ctx.noises
        ptb_sols = ctx.ptb_sols
        module = ctx.module
        # convert tensor
        cp = pred_cost.detach()
        dl = grad_output.detach()
        # calculate lambda
        dl_norm = torch.norm(dl)
        if dl_norm > 0:
            lambd = module.alpha * torch.norm(cp) / dl_norm
        else:
            lambd = 0.0
        # positive perturbed costs
        ptb_cp_pos = cp + lambd * dl + module.sigma * noises
        # solve with perturbation
        ptb_sols_pos = _solve_or_cache(ptb_cp_pos, module)
        if module.two_sides:
            # negative perturbed costs
            ptb_cp_neg = cp - lambd * dl + module.sigma * noises
            # solve with perturbation
            ptb_sols_neg = _solve_or_cache(ptb_cp_neg, module)
            # get two-side gradient
            grad = (ptb_sols_pos - ptb_sols_neg).mean(dim=1) / (2 * lambd + 1e-7)
        else:
            # get single side gradient
            grad = (ptb_sols_pos - ptb_sols).mean(dim=1) / (lambd + 1e-7)
        # moving average of the gradient norm
        grad_norm = (grad.abs() > 1e-7).float().mean()
        module.grad_norm_avg = 0.9 * module.grad_norm_avg + 0.1 * grad_norm
        # update alpha to target gradient
        if module.grad_norm_avg < 1:
            module.alpha += module.step
        else:
            module.alpha = max(0.0, module.alpha - module.step)
        return grad, None
