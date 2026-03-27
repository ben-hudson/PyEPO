#!/usr/bin/env python
# coding: utf-8
"""
Utility functions for perturbed optimization (3D cost handling)
"""

import numpy as np
import torch

from pyepo import EPO
from pyepo.func.utils import (
    _solve_batch as _solve_batch_2d,
    _update_solution_pool,
)


def _solve_or_cache(ptb_c, module):
    """
    Solve or use cached solutions for perturbed costs (3D: n_samples x batch x vars).
    Delegates to the shared 2D functions in utils after flattening.
    """
    optmodel = module.optmodel
    processes = module.processes
    pool = module.pool
    solpool = module.solpool
    solset = module._solset
    if np.random.uniform() <= module.solve_ratio:
        ptb_sols, solpool = _solve_in_pass(ptb_c, optmodel, processes, pool, solpool, solset)
    else:
        ptb_sols, solpool = _cache_in_pass(ptb_c, optmodel, solpool)
    module.solpool = solpool
    return ptb_sols


def _solve_in_pass(ptb_c, optmodel, processes, pool, solpool=None, solset=None):
    """
    Solve optimization for perturbed 3D costs and update solution pool.

    Args:
        ptb_c (torch.tensor): perturbed costs, shape (n_samples, batch, vars)
        optmodel (optModel): optimization model
        processes (int): number of processors
        pool: process pool
        solpool (torch.tensor): solution pool
        solset (set): hash set for deduplication

    Returns:
        tuple: (solutions shape (batch, n_samples, vars), updated solpool)
    """
    n_samples, ins_num, num_vars = ptb_c.shape
    # flatten (n_samples, batch, vars) -> (n_samples * batch, vars)
    flat_c = ptb_c.reshape(-1, num_vars)
    # solve using shared 2D function
    flat_sols, _ = _solve_batch_2d(flat_c, optmodel, processes, pool)
    # reshape (n_samples * batch, vars) -> (batch, n_samples, vars)
    ptb_sols = flat_sols.reshape(n_samples, ins_num, num_vars).permute(1, 0, 2)
    # update solution pool and ensure correct device
    if solpool is not None:
        sols = ptb_sols.reshape(-1, num_vars)
        solpool = _update_solution_pool(sols, solpool, solset)
        if solpool.device != ptb_c.device:
            solpool = solpool.to(ptb_c.device)
    return ptb_sols, solpool


def _cache_in_pass(ptb_c, optmodel, solpool):
    """
    Use solution pool for perturbed 3D costs (n_samples x batch x vars).
    Unlike the 2D version in utils, this handles the extra sample dimension.
    """
    # move solpool to the correct device
    if solpool.device != ptb_c.device:
        solpool = solpool.to(ptb_c.device)
    # compute objective values: (batch, n_samples, pool_size)
    solpool_obj = torch.einsum("nbd,sd->bns", ptb_c, solpool)
    # best solution in pool
    if optmodel.modelSense == EPO.MINIMIZE:
        best_inds = torch.argmin(solpool_obj, dim=2)
    elif optmodel.modelSense == EPO.MAXIMIZE:
        best_inds = torch.argmax(solpool_obj, dim=2)
    else:
        raise ValueError("Invalid modelSense. Must be EPO.MINIMIZE or EPO.MAXIMIZE.")
    ptb_sols = solpool[best_inds]
    return ptb_sols, solpool
