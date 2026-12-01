import numpy as np
import roughpy as rp
from sklearn.linear_model import Ridge


class RoughSignatureOverlay:
    """
    3D Rough Path Signature (Time, Lead_Price, Lag_Price) regime & volatility overlay.
    Computes path signatures over a rolling window and predicts 5-day realized volatility
    to dynamically allocate idle cash into the market index during calm regimes.
    """

    def __init__(self, window: int = 20, depth: int = 3, scale: float = 15.0, alpha: float = 1e-2):
        self.window = window
        self.depth = depth
        self.scale = scale
        self.alpha = alpha
        self.ctx = rp.get_context(width=3, depth=depth, coeffs=rp.DPReal)
        self.model = Ridge(alpha=alpha)

    def _compute_single_signature(self, window_log_prices: np.ndarray) -> np.ndarray:
        p_norm = (window_log_prices - window_log_prices[0]) * self.scale
        lead_p = np.repeat(p_norm, 2)[1:]
        lag_p = np.repeat(p_norm, 2)[:-1]
        t = np.linspace(0.0, 1.0, len(lead_p))

        path = np.column_stack([t, lead_p, lag_p])
        increments = np.diff(path, axis=0)
        stream = rp.LieIncrementStream.from_increments(increments, ctx=self.ctx)
        return np.array(stream.signature())[1:]  # 39 features for width=3, depth=3

    def compute_features(self, log_prices: np.ndarray) -> np.ndarray:
        n_days = len(log_prices)
        n_features = sum(3**k for k in range(1, self.depth + 1))
        X_sig = np.zeros((n_days, n_features))

        for t in range(self.window, n_days):
            X_sig[t] = self._compute_single_signature(log_prices[t - self.window : t + 1])
        return X_sig

    def generate_overlay_weights(
        self,
        log_prices: np.ndarray,
        start_idx: int,
        overlay_allocation: float = 0.15,
        retrain_step: int = 63,
    ) -> np.ndarray:
        """
        Walk-Forward prediction of 5-day realized volatility with quarterly re-estimation.
        Allocates `overlay_allocation` into the index when predicted volatility is below
        the expanding historical median.
        """
        n_days = len(log_prices)
        X_sig = self.compute_features(log_prices)
        log_ret = np.diff(log_prices, prepend=log_prices[0])

        # Target: annualized 5-day forward realized volatility
        y_vol = np.array([
            np.sqrt(np.sum(log_ret[i + 1 : i + 6] ** 2) * 252) if i + 6 <= n_days else 0.0
            for i in range(n_days)
        ])

        pred_vol = np.zeros(n_days)
        for t in range(start_idx, n_days):
            if (t - start_idx) % retrain_step == 0:
                train_end = t - 5
                self.model.fit(X_sig[self.window : train_end], y_vol[self.window : train_end])
            pred_vol[t] = self.model.predict(X_sig[t : t + 1])[0]

        overlay_weights = np.zeros(n_days - start_idx)
        for idx, t in enumerate(range(start_idx, n_days)):
            hist_median = np.median(pred_vol[start_idx : t + 1]) if idx > 0 else pred_vol[t]
            if pred_vol[t] <= hist_median:
                overlay_weights[idx] = overlay_allocation

        return overlay_weights
