#!/usr/bin/env python
# coding: utf-8
"""
Implicit Maximum Likelihood Estimator
"""

import numpy as np
import torch
from torch.autograd import Function

from pyepo.func.abcmodule import optModule
from pyepo.func.utils import sumGammaDistribution
from pyepo.func.perturbed.utils import _solve_or_cache


class implicitMLE(optModule):
    """
    An autograd module for Implicit Maximum Likelihood Estimator, which yields
    an optimal solution in a constrained exponential family distribution via
    Perturb-and-MAP.

    For I-MLE, it works as black-box combinatorial solvers, in which constraints
    are known and fixed, but the cost vector needs to be predicted from
    contextual data.

    The I-MLE approximates the gradient of the optimizer smoothly. Thus, it allows us to
    design an algorithm based on stochastic gradient descent.

    Reference: <https://proceedings.neurips.cc/paper_files/paper/2021/hash/7a430339c10c642c4b2251756fd1b484-Abstract.html>
    """

    def __init__(self, optmodel, n_samples=10, sigma=1.0, lambd=10,
                 distribution=None, two_sides=False,
                 processes=1, solve_ratio=1, dataset=None):
        """
        Args:
            optmodel (optModel): a PyEPO optimization model
            n_samples (int): number of Monte-Carlo samples
            sigma (float): noise temperature for the input distribution
            lambd (float): a hyperparameter for differentiable black-box to control interpolation degree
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
        # smoothing parameter
        if lambd <= 0:
            raise ValueError("lambda is not positive.")
        self.lambd = lambd
        # noise distribution
        if distribution is None:
            distribution = sumGammaDistribution(kappa=5)
        self.distribution = distribution
        # symmetric perturbation
        self.two_sides = two_sides

    def forward(self, pred_cost):
        """
        Forward pass
        """
        sols = implicitMLEFunc.apply(pred_cost, self)
        return sols


class implicitMLEFunc(Function):
    """
    An autograd function for Implicit Maximum Likelihood Estimator
    """

    @staticmethod
    def forward(ctx, pred_cost, module):
        """
        Forward pass for IMLE

        Args:
            pred_cost (torch.tensor): a batch of predicted values of the cost
            module (optModule): implicitMLE module

        Returns:
            torch.tensor: predicted solutions
        """
        # get device
        device = pred_cost.device
        # convert tensor
        cp = pred_cost.detach()
        # sample perturbations
        noises = module.distribution.sample(size=(module.n_samples, *cp.shape))
        noises = torch.from_numpy(noises).to(device, dtype=torch.float32)
        ptb_c = cp + module.sigma * noises
        # solve with perturbation
        ptb_sols = _solve_or_cache(ptb_c, module)
        # solution average
        e_sol = ptb_sols.mean(dim=1)
        # save
        ctx.save_for_backward(pred_cost)
        # add other objects to ctx
        ctx.noises = noises
        ctx.ptb_sols = ptb_sols
        ctx.module = module
        return e_sol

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
        # positive perturbed costs
        ptb_cp_pos = cp + module.lambd * dl + module.sigma * noises
        # solve with perturbation
        ptb_sols_pos = _solve_or_cache(ptb_cp_pos, module)
        if module.two_sides:
            # negative perturbed costs
            ptb_cp_neg = cp - module.lambd * dl + module.sigma * noises
            # solve with perturbation
            ptb_sols_neg = _solve_or_cache(ptb_cp_neg, module)
            # get two-side gradient
            grad = (ptb_sols_pos - ptb_sols_neg).mean(dim=1) / (2 * module.lambd + 1e-7)
        else:
            # get single side gradient
            grad = (ptb_sols_pos - ptb_sols).mean(dim=1) / (module.lambd + 1e-7)
        return grad, None
