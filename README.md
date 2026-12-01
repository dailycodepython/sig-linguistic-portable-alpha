# sig-linguistic-portable-alpha
Long-only Portable Alpha combining 3D Rough Path Signatures (volatility regime overlay) with density-mapped SAX bigrams on S&amp;P 100 (Sharpe 1.83, MaxDD -4.1%)

# Rough Path Signatures + Linguistic Market Encoding: A Long-Only Portable Alpha Strategy

A quantitative research project combining Rough Path Theory (3D Path Signatures) with density-mapped Symbolic Aggregate Approximation (SAX Bigrams) to build a low-drawdown Long-Only Portable Alpha portfolio across 99 liquid U.S. equities.

## 1. Core Architecture & Hypothesis
The framework decouples tactical alpha from macro risk management across two orthogonal layers: Micro Tactical Alpha and Macro Volatility Barometer.

## 2. Out-of-Sample Walk-Forward Results (2021–2026)
Evaluated via strict expanding-window Walk-Forward validation (2015–2026, OOS from 2021) with transaction costs and risk-free rate considerations. The Hybrid Bigram + 3D Signature (Long-Only) variant achieves a CAGR of 11.59%, Max Drawdown of -4.07%, Sharpe Ratio of 1.83, and Calmar Ratio of 2.84.

## 3. Repository Structure & Quick Start
The project includes source modules for signature extraction and backtesting, Jupyter notebooks, and a standard installation via pip and git clone.

## Disclaimer
This repository is strictly for educational and quantitative research purposes.

# Rough Path Signatures + Linguistic Market Encoding: A Long-Only Portable Alpha Strategy

![Python 3.10+](https://shields.io)
![Methodology](https://shields.io)
![License: MIT](https://shields.io)

Количественное исследовательское решение, объединяющее **теорию грубых путей (3D Path Signatures)** и **символьное агрегированное приближение по закону распределения (SAX Bigrams)** для построения долгосрочного портфеля **Long-Only Portable Alpha** на базе 99 акций США.

## 1. Архитектура и методология

Стратегия совмещает два уровня:
1. **Тактический микро-альфа (Long-Only SAX Bigrams):** Анализирует 48-часовые паттерны разворота в 26-буквенном алфавите по кривой нормального распределения на 99 акциях (транши с удержанием 2 дня).
2. **Макро-барометр волатильности (3D Path Signature):** Использует 3-й порядок итегрированных путей по `(Time, Lead_Price, Lag_Price)` индекса S&P 500 для прогнозирования 5-дневной реализованной волатильности и выделения 15% свободной ликвидности в индекс при низком риске.

## 2. Результаты тестов (2021–2026)

Walk-Forward симуляция (out-of-sample за 2021–2026 годы с учетом комиссий 2 б.п. и безрисковой ставки 4.0%):

| Вариант стратегии | CAGR | Max Drawdown | Коэффициент Шарпа (\(R_f=4\%\)) | Коэффициент Кальмара |
| :--- | :---: | :---: | :---: | :---: |
| **Buy & Hold (S&P 500)** | 12.42% | -25.43% | 0.55 | 0.49 |
| **Long-Only Bigram** | 7.32% | -4.07% | 0.86 | 1.80 |
| **Hybrid Bigram + 3D Signature** | **11.59%** | **-4.07%** | **1.83** | **2.84** |

## 3. Структура проекта и быстрый старт

Проект включает код бэктестера и генерации сигналов. Для запуска используйте:

```bash
git clone https://github.com
cd sig-linguistic-portable-alpha
pip install -r requirements.txt
python src/backtester.py
```

*Дисклеймер: проект носит исключительно исследовательский характер.*
