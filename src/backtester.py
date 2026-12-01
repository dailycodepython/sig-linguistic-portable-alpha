import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from bigram_engine import LinguisticBigramEngine
from signature_engine import RoughSignatureOverlay

TICKERS_SP100 = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "BRK-B", "JPM", "JNJ", "WMT", "PG",
    "XOM", "V", "MA", "UNH", "HD", "CVX", "KO", "PEP", "MRK", "ABBV",
    "PFE", "VZ", "T", "INTC", "CSCO", "ORCL", "IBM", "DIS", "CMCSA", "WFC",
    "BAC", "C", "GS", "MS", "AXP", "BLK", "SCHW", "USB", "PNC", "BK",
    "COST", "MCD", "NKE", "SBUX", "TGT", "LOW", "UPS", "FDX", "CAT", "DE",
    "BA", "GE", "HON", "MMM", "LMT", "RTX", "UNP", "NSC", "GD", "EMR",
    "NVDA", "AVGO", "TXN", "QCOM", "AMD", "CRM", "ADBE", "ACN", "NFLX", "TMO",
    "ABT", "DHR", "MDT", "BMY", "AMGN", "GILD", "LLY", "CVS", "CI", "HUM",
    "COP", "SLB", "EOG", "MPC", "PSX", "VLO", "OXY", "NEE", "DUK", "SO",
    "D", "AEP", "EXC", "LIN", "APD", "ECL", "SHW", "FCX", "NEM", "SPG"
]

COMMISSION = 0.0002
RISK_FREE_RATE = 0.04


def compute_metrics(daily_returns: np.ndarray, rf_daily: float, years: float) -> dict:
    cum = (1.0 + daily_returns).cumprod()
    cagr = (cum[-1] ** (1.0 / years)) - 1.0
    mdd = ((cum - np.maximum.accumulate(cum)) / np.maximum.accumulate(cum)).min()
    sharpe = ((daily_returns.mean() - rf_daily) / daily_returns.std()) * np.sqrt(252)
    calmar = cagr / abs(mdd) if mdd != 0 else 0.0
    return {"cum": cum, "CAGR": cagr, "MaxDD": mdd, "Sharpe": sharpe, "Calmar": calmar}


def main():
    print("Downloading historical equity & S&P 500 data...")
    raw_eq = yf.download(TICKERS_SP100, start="2015-01-01", end="2026-12-25", progress=False)["Close"]
    close_df = raw_eq.dropna(axis=1, thresh=int(len(raw_eq) * 0.98)).ffill().bfill()
    returns_df = close_df.pct_change().dropna()

    spx_raw = yf.download("^GSPC", start="2015-01-01", end="2026-12-25", progress=False)["Close"].squeeze()
    spx_aligned = spx_raw.reindex(returns_df.index).ffill().bfill()
    log_spx = np.log(spx_aligned.values)
    spx_ret = spx_aligned.pct_change().fillna(0.0).values

    ret_matrix = returns_df.values
    n_days, n_assets = ret_matrix.shape
    start_idx = n_days // 2
    test_dates = returns_df.index[start_idx:]
    test_rets = ret_matrix[start_idx:, :]
    spx_test_ret = spx_ret[start_idx:]

    rf_daily = RISK_FREE_RATE / 252.0
    years = len(test_dates) / 252.0

    # 1. Run Long-Only Bigram Engine
    print(f"Running Long-Only Bigram Walk-Forward on {n_assets} stocks...")
    bigram_engine = LinguisticBigramEngine()
    w_bigram = bigram_engine.run_walk_forward(ret_matrix, start_idx)

    turnover_bg = np.abs(np.diff(w_bigram, axis=0, prepend=0.0)).sum(axis=1)
    inv_bg = w_bigram.sum(axis=1)
    cash_bg = np.maximum(0.0, 1.0 - inv_bg)
    ret_bigram = (w_bigram * test_rets).sum(axis=1) + (cash_bg * rf_daily) - (turnover_bg * COMMISSION)

    # 2. Run 3D Rough Path Signature Overlay on Idle Cash
    print("Computing 3D Rough Path Signature volatility overlay...")
    sig_overlay = RoughSignatureOverlay(window=20, depth=3, scale=15.0)
    overlay_w = sig_overlay.generate_overlay_weights(log_spx, start_idx, overlay_allocation=0.15)

    turnover_ov = np.abs(np.diff(overlay_w, prepend=0.0))
    ret_hybrid = ret_bigram + overlay_w * (spx_test_ret - rf_daily) - (turnover_ov * COMMISSION)

    # 3. Evaluate All Benchmarks
    m_spx = compute_metrics(spx_test_ret, rf_daily, years)
    m_bg = compute_metrics(ret_bigram, rf_daily, years)
    m_hyb = compute_metrics(ret_hybrid, rf_daily, years)

    summary = pd.DataFrame({
        "Buy & Hold (S&P 500)": [f"{m_spx['CAGR']*100:.2f}%", f"{m_spx['MaxDD']*100:.2f}%", f"{m_spx['Sharpe']:.2f}", f"{m_spx['Calmar']:.2f}"],
        "Long-Only Bigram": [f"{m_bg['CAGR']*100:.2f}%", f"{m_bg['MaxDD']*100:.2f}%", f"{m_bg['Sharpe']:.2f}", f"{m_bg['Calmar']:.2f}"],
        "Hybrid Bigram + 3D Sig": [f"{m_hyb['CAGR']*100:.2f}%", f"{m_hyb['MaxDD']*100:.2f}%", f"{m_hyb['Sharpe']:.2f}", f"{m_hyb['Calmar']:.2f}"],
    }, index=["CAGR", "Max Drawdown", "Sharpe Ratio (Rf=4%)", "Calmar Ratio"])

    print("\n=== OUT-OF-SAMPLE WALK-FORWARD RESULTS (2021–2026) ===")
    print(summary.to_string())

    # 4. Plot Equity Curve & Signal Map
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8.5), gridspec_kw={"height_ratios": [1.3, 1]})

    ax1.plot(test_dates, m_spx["cum"], label=f"S&P 500 B&H (CAGR: {m_spx['CAGR']*100:.1f}%, Sharpe: {m_spx['Sharpe']:.2f}, MaxDD: {m_spx['MaxDD']*100:.1f}%)", color="black", linestyle="--", alpha=0.6)
    ax1.plot(test_dates, m_bg["cum"], label=f"Long-Only Bigram (CAGR: {m_bg['CAGR']*100:.1f}%, Sharpe: {m_bg['Sharpe']:.2f}, MaxDD: {m_bg['MaxDD']*100:.1f}%)", color="darkorange", linewidth=1.6)
    ax1.plot(test_dates, m_hyb["cum"], label=f"Hybrid Bigram + 3D Sig (CAGR: {m_hyb['CAGR']*100:.1f}%, Sharpe: {m_hyb['Sharpe']:.2f}, MaxDD: {m_hyb['MaxDD']*100:.1f}%)", color="#008000", linewidth=2.2)
    ax1.set_title("Portable Alpha: Long-Only Linguistic Bigrams + 3D Rough Path Signatures (2021–2026)", fontweight="bold")
    ax1.set_ylabel("Cumulative Growth ($1 Start)")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)

    spx_px = spx_aligned.iloc[start_idx:].values
    strong_long = (w_bigram.sum(axis=1) * 100) >= 16.0

    ax2.plot(test_dates, spx_px, color="black", linewidth=1.3, label="S&P 500 Index")
    ax2.fill_between(test_dates, spx_px.min() * 0.95, spx_px.max() * 1.03, where=(overlay_w > 0), color="#2ca02c", alpha=0.15, label="3D Signature Calm Regime (15% Index Overlay Active)")
    ax2.scatter(test_dates[strong_long], spx_px[strong_long], marker="^", color="#008000", s=50, zorder=5, label="Tactical Bigram Relief-Rally Entries (≥16% Exposure)")
    ax2.set_title("Regime Barometer & Tactical Entry Signals")
    ax2.set_ylabel("S&P 500 Price")
    ax2.set_ylim(spx_px.min() * 0.95, spx_px.max() * 1.03)
    ax2.legend(loc="upper left")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("hybrid_performance.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
