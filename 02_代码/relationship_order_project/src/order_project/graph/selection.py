"""Rank relation pairs by their feature-weighted order discrepancy."""
from itertools import combinations
import torch
from .operators import feature_weighted_cse


def rank_pairs(shifts, features):
    with torch.no_grad():
        scores = {pair: float(feature_weighted_cse(shifts[pair[0]], shifts[pair[1]], features))
                  for pair in combinations(range(len(shifts)), 2)}
    return sorted(scores, key=lambda pair: (-scores[pair], pair)), scores


def select_budget(ranked_pairs, budget):
    if not 0 <= budget <= len(ranked_pairs):
        raise ValueError('Budget must be between zero and the number of relation pairs')
    return list(ranked_pairs[:budget])
