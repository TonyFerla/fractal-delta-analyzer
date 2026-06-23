# Fractal Delta Analyzer #

#### Video Demo:  <https://youtu.be/GKE2RoEK9hc>

#### Description:


        Δ
       / \
      /   \        Standard Delta
-----/-----\---------------- Moneyness Boundary
    /       \      Fractal Delta


--- A Python desktop application for studying call-option delta behavior across the
moneyness spectrum using Black-Scholes delta, Hurst exponent estimation, and
fractal volatility scaling. ---


## Overview

Fractal Delta Analyzer compares standard Black-Scholes call delta against a
Hurst-adjusted Fractal Delta model. The app lets the user study how call-option
sensitivity changes across in-the-money, at-the-money, and out-of-the-money
conditions.

The program fetches historical stock data, calculates historical volatility,
estimates the Hurst exponent, applies fractal volatility scaling, and visualizes
the difference between standard delta and Fractal Delta. It is built with
Python, Tkinter, NumPy, SciPy, pandas, yfinance, the hurst package, and
Matplotlib.

This project is educational and experimental. It is not financial advice, and
it is not intended to be a production trading system.

## Project Intention

The goal of this project is to explore whether option delta can be viewed beyond
the standard random-walk assumption used in Black-Scholes modeling. In the
standard model, volatility scales with the square root of time. This project
asks what happens when the underlying price series shows signs of persistence,
mean reversion, or market memory.

To test that idea, the app estimates the Hurst exponent from historical prices.
The Hurst estimate is then used to adjust historical volatility through a
fractal time-scaling factor. The adjusted volatility is passed into the same
Black-Scholes delta formula so the result can be compared directly against the
standard model.

The purpose is not to replace Black-Scholes. The purpose is to make the
difference visible, measurable, and easier to reason about through a graphical
interface, 2D plots, 3D surfaces, and an option-life table.


## Main Features
    - Market Data
    - Fetches historical stock prices using yfinance.
    - Uses Stooq as a fallback data source.
    - Displays company name, current price, last price date, data source, and fetch
        timestamp.
    - Uses the latest available close as the current underlying price.
# User Inputs
    - Stock ticker symbol
    - Strike price
    - Time to expiration
    - Volatility lookback period
    - Risk-free rate
    - Hurst estimation method

The default settings are a 3-month expiration, a 3-month volatility lookback,
the R/S Hurst method, and a manual 3.80% risk-free rate . These are only starting
values and can be changed by the user.


## Model Calculations
    - Calculates rolling historical volatility from log returns.
    - Estimates the Hurst exponent using R/S analysis or DFA analysis.
    - Displays both the raw Hurst estimate and the bounded model Hurst value.
    - Applies Hurst-based fractal volatility scaling.
    - Calculates standard Black-Scholes call delta.
    - Calculates Hurst-adjusted Fractal Delta.
    - Calculates gamma impact near the moneyness boundary.
    - Displays the delta difference as Fractal Impact.
# Visualizations
    - Generates a 2D plot of standard delta and Fractal Delta across stock prices.
    - Generates a 3D delta surface across stock price and elapsed option life.
    - Includes an Option Life Table at 0%, 25%, 50%, 75%, 95%, and near-expiration.
    - Shows delta impact, fractal volatility, and gamma impact over the option life.


How the App Works
    1. Enter a stock ticker symbol, such as AAPL, MSFT, or PLTR.
    2. Click Fetch Current Price to load market data and view the latest close.
    3. Use the current price to choose a strike price and test moneyness.
    4. Set the expiration time, volatility lookback, risk-free rate, and Hurst
        method.
    5. Click Calculate Data to run the model.
    6. The app converts historical closes into daily log returns.
    7. The app calculates annualized historical volatility from the selected
        lookback window.
    8. The app estimates the Hurst exponent and bounds it for model stability.
    9. The app applies fractal time scaling to historical volatility.
    10. The app calculates standard call delta and Fractal Delta.
    11. The app displays Standard Delta, Fractal Delta, and Fractal Impact.
    12. Click Plot 2D to compare both delta curves across stock prices.
    13. Click Plot 3D to view delta surfaces and the Option Life Table.


##  Mathematical Background

Standard Black-Scholes call delta measures how much a call option is expected to
change for a one-dollar move in the underlying stock price. A call delta close
to 1 means the option behaves more like the stock itself, while a call delta
close to 0 means the option is less sensitive to stock price movement.

In the standard Black-Scholes model, volatility is one of the main inputs used
to calculate delta. This project keeps the same Black-Scholes call delta formula,
but compares two different volatility inputs:

Historical volatility
Hurst-adjusted fractal volatility

Historical volatility is calculated from recent daily log returns. Fractal
volatility starts with that same historical volatility, but adjusts it using the
Hurst exponent and the remaining time to expiration.

The central adjustment is:

Fractal Volatility = Historical Volatility x T^(H - 0.5)

where T is the remaining time to expiration and H is the bounded Hurst
exponent used by the model.

The Hurst exponent is used to describe the memory behavior of a time series. A
value near 0.5 suggests behavior closer to a random walk. A value above 0.5
suggests persistence or trend-following behavior. A value below 0.5 suggests
mean-reverting behavior.

The app includes two Hurst estimation methods. R/S stands for Rescaled Range
analysis, a classical method for estimating long-term dependence in a time
series. DFA stands for Detrended Fluctuation Analysis, a method that estimates
scaling behavior after removing local trends from the data.

Because Hurst estimates can become unstable or extreme, the app displays the raw
Hurst estimate but uses a bounded model value for calculations. This keeps the
result transparent while reducing extreme behavior in the Fractal Delta model.

Gamma is also calculated as a measure of how quickly delta changes as the stock
price moves. In this project, gamma helps describe how sharply the option moves
near the moneyness boundary between out-of-the-money, at-the-money, and
in-the-money behavior.


## Moneyness Scope

This version focuses on call-option delta. Changing the strike price does not
switch the app from calls to puts. Instead, it moves the call option across the
moneyness spectrum:

Lower strike relative to stock price: in-the-money call
Strike near stock price: at-the-money call
Higher strike relative to stock price: out-of-the-money call


## Files
fractal_delta.py: Main Python application.
requirements.txt: Python package dependencies.
README.md: Project documentation.
screenshots/: Optional folder for GUI and plot images.


## Installation

Install the required Python packages with:

pip install -r requirements.txt

Tkinter is included with many Python installations. On some Linux systems, it
may need to be installed separately with python3-tk.


## Running the App

Run the application with:

python fractal_delta.py


## Design Choices
    - Historical volatility is used instead of option-chain implied volatility.
    - yfinance is used first, with Stooq as a fallback data source.
    - The raw Hurst estimate is shown, but a bounded Hurst value is used for
        stability.
    - The 3D plot uses elapsed option life instead of raw remaining time.
    - The model avoids exact expiration because delta becomes discontinuous there.
    - The current version focuses on call-option delta.


## Limitations and Future Work

This app does not fetch live option chains, calculate implied volatility, price
full option contracts, or validate a trading strategy. The Hurst-adjusted
Fractal Delta is a research idea and should be treated as experimental.

Future versions could add put-option support, long and short position direction,
implied volatility, more Greeks, exportable results, historical backtesting, and
a broader Moneyness Misplacement Index model.

## CS50 Note

This project was created as a CS50 final project. It demonstrates Python
programming, GUI development, data handling, numerical calculations, error
handling, and data visualization.

## AI Assistance Note

AI tools were used as programming assistants for debugging, explanation, and
documentation support. The project concept, implementation decisions, and final
submission were developed by the author.

## Disclaimer

This application is for educational and experimental purposes only. It is not
financial advice, investment guidance, or a production trading system.