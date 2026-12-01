import numpy as np


ENGLISH_LETTER_FREQS = {
    'A': 8.167, 'B': 1.492, 'C': 2.782, 'D': 4.253, 'E': 12.702,
    'F': 2.228, 'G': 2.015, 'H': 6.094, 'I': 6.966, 'J': 0.153,
    'K': 0.772, 'L': 4.025, 'M': 2.406, 'N': 6.749, 'O': 7.507,
    'P': 1.929, 'Q': 0.095, 'R': 5.987, 'S': 6.327, 'T': 9.056,
    'U': 2.758, 'V': 0.978, 'W': 2.360, 'X': 0.150, 'Y': 1.974,
    'Z': 0.074
}

BELL_ORDER = [
    'Q', 'J', 'V', 'P', 'G', 'W', 'U', 'L', 'R', 'S', 'I', 'A', 'E',
    'T', 'O', 'N', 'H', 'D', 'C', 'M', 'F', 'Y', 'B', 'K', 'X', 'Z'
]


class LinguisticBigramEngine:
    """
    Expanding-window Symbolic Aggregate Approximation (SAX) using density-mapped
    English alphabet quantiles and 2-day overlapping Long-Only tranches.
    """

    def __init__(
        self,
        long_threshold: float = 0.005,
        min_samples: int = 15,
        weight_per_signal: float = 0.04,
        hold_days: int = 2,
    ):
        self.long_threshold = long_threshold
        self.min_samples = min_samples
        self.weight_per_signal = weight_per_signal
        self.hold_days = hold_days

        probs = np.array([ENGLISH_LETTER_FREQS[l] for l in BELL_ORDER])
        probs /= probs.sum()
        self.cum_probs = np.concatenate(([0.0], np.cumsum(probs[:-1]), [1.0]))

    def run_walk_forward(self, ret_matrix: np.ndarray, start_idx: int) -> np.ndarray:
        n_days, n_assets = ret_matrix.shape
        weights_matrix = np.zeros((n_days, n_assets))

        for t in range(start_idx, n_days - 1):
            hist_ret = ret_matrix[: t + 1, :]
            inner_edges = np.quantile(hist_ret, self.cum_probs[1:-1], axis=0)

            letter_indices = np.zeros_like(hist_ret, dtype=int)
            for j in range(n_assets):
                edges_j = np.concatenate(([-np.inf], inner_edges[:, j], [np.inf]))
                letter_indices[:, j] = np.searchsorted(edges_j, hist_ret[:, j], side='right') - 1

            bigrams_id = letter_indices[:-1, :] * 26 + letter_indices[1:, :]
            current_bigrams = bigrams_id[-1, :]

            past_bigrams_flat = bigrams_id[:-1, :].ravel()
            next_rets_flat = hist_ret[2:, :].ravel()

            counts = np.bincount(past_bigrams_flat, minlength=676)
            sums = np.bincount(past_bigrams_flat, weights=next_rets_flat, minlength=676)
            evs = np.divide(sums, counts, out=np.zeros(676), where=counts >= self.min_samples)

            tranche_weights = np.zeros(n_assets)
            for j in range(n_assets):
                bg = current_bigrams[j]
                if counts[bg] >= self.min_samples and evs[bg] > self.long_threshold:
                    tranche_weights[j] = self.weight_per_signal

            end_hold = min(n_days, t + 1 + self.hold_days)
            weights_matrix[t + 1 : end_hold, :] += tranche_weights

        gross = weights_matrix.sum(axis=1, keepdims=True)
        weights_matrix = np.where(gross > 1.0, weights_matrix / gross, weights_matrix)
        return weights_matrix[start_idx:, :]
