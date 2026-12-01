# Rough Path Signatures + Linguistic Market Encoding: A Long-Only Portable Alpha Strategy

![Python 3.10+](https://shields.io)
![Methodology](https://shields.io)
![Strategy Type](https://shields.io)
![License: MIT](https://shields.io)

An empirical quantitative research framework bridging **Rough Path Theory (3D Path Signatures)** and **density-mapped Symbolic Aggregate Approximation (SAX Bigrams)** to build a low-drawdown, **Long-Only Portable Alpha** strategy across 99 liquid U.S. equities, as detailed in [sig-linguistic-portable-alpha](https://github.com/dailycodepython/sig-linguistic-portable-alpha).

## Overview & Architecture

The project addresses idle cash drag in a 90/10 barbell structure by combining two orthogonal layers:
* **Micro Tactical Alpha (Long-Only Density-Mapped SAX Bigrams):** Maps daily returns of 99 equities to a 26-letter bell-curve alphabet to isolate 48-hour relief-rally reversals, deploying 4% long tranches without short-squeeze exposure.
* **Macro Volatility Barometer (3D Rough Path Signatures):** Uses rolling 20-day S&P 500 log-price paths with Lead-Lag transformations and `RoughPy` to compute truncated signatures ($N=3$), dynamically allocating 15% of idle cash into the S&P 500 (`^GSPC`) during calm regimes.

## Experimental Results (2021–2026 Walk-Forward)

| Experimental Iteration | Out-of-Sample CAGR | Max Drawdown | Sharpe Ratio ($R_f=4\%$) | Calmar Ratio |
| :--- | :---: | :---: | :---: | :---: |
| **Benchmark: S&P 500 B&H** | 12.42% | -25.43% | 0.55 | 0.49 |
| **Base Bigram (L/S)** | 6.91% | -3.98% | 0.71 | 1.74 |
| **Long-Only Bigram** | 7.32% | -4.07% | 0.86 | 1.80 |
| **Final Hybrid (Long-Only + 3D Sig Cash Overlay)** | **11.59%** | **-4.07%** | **1.83** | **2.84** |



<img width="1049" height="402" alt="image" src="https://github.com/user-attachments/assets/cf009aa7-1d87-42b8-8ddd-abd5ea3106af" />



## Quick Start

```bash
parts = ["https:/", "github.com", "dailycodepython", "sig-linguistic-portable-alpha.git"]
url = "/".join(parts)

!git clone {url}
%cd sig-linguistic-portable-alpha
!pip install -q -r requirements.txt
!python src/backtester.py

from IPython.display import Image, display
from google.colab import files

display(Image("hybrid_performance.png"))
files.download("hybrid_performance.png")
```

*For complete mathematical formulas, architecture details, and full source code, please refer to the referenced repository [sig-linguistic-portable-alpha](https://github.com/dailycodepython/sig-linguistic-portable-alpha).*




