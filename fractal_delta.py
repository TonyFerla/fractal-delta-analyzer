import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from scipy.stats import norm
import tkinter as tk
from tkinter import ttk, messagebox
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")
from hurst import compute_Hc


#
# --- Helper Functions ---
#

def safe_float(entry, field_name):
    """Safely convert an entry’s text to float; raise error if empty/invalid."""
    
    # Read and clean the user input from the entry box.
    value = entry.get().strip()
    
    # Stop early if the user left the field blank.
    if value == "":
        raise ValueError(f"{field_name} cannot be empty.")
    try:
        
        # Convert valid text input into a floating-point number.
        return float(value)
    except ValueError:
        raise ValueError(f"{field_name} must be a valid number.")

def safe_int(entry, field_name):
    """Safely convert an entry's text to int; raise error if empty/invalid."""
    # Read and clean the user input from the entry box.
    value = entry.get().strip()

    # Stop early if the user left the field blank.
    if value == "":
        raise ValueError(f"{field_name} cannot be empty.")
    try:
        # Convert valid text input into a whole number.
        return int(value)
    except ValueError:
        raise ValueError(f"{field_name} must be a whole number.")

def fetch_yfinance_history(ticker, period="5y"):
    """Fetch historical closes from yfinance."""
    try:
        
        # Import yfinance only when this data source is needed.
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError("yfinance is not installed. Run: pip install yfinance") from exc

    # Create a yfinance ticker object for the requested symbol.
    ticker_obj = yf.Ticker(ticker)

    # Try to fetch a readable company name for the GUI.
    try:
        info = ticker_obj.info
        company_name = info.get("longName") or info.get("shortName") or ticker.upper()
    except Exception:
        company_name = ticker.upper()
    
    # Download historical market data for the selected period.
    hist = ticker_obj.history(period=period, auto_adjust=False)
    
    # Make sure yfinance returned usable closing prices.
    if hist.empty or "Close" not in hist.columns:
        raise ValueError(f"No yfinance historical data found for {ticker}.")

    # Remove rows where the closing price is missing.
    hist = hist.dropna(subset=["Close"])
    if hist.empty:
        raise ValueError(f"No usable yfinance close prices found for {ticker}.")

    # Convert the date index into readable strings.
    dates = [idx.strftime("%Y-%m-%d") for idx in hist.index]
    
    # Extract closing prices as plain Python floats.
    close_prices = hist["Close"].astype(float).tolist()
    return {
        "dates": dates,
        "close": close_prices,
        "company_name": company_name,
        "source": "yfinance",
        "last_price_date": dates[-1],
        "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

def format_stooq_symbol(ticker):
    """Convert simple US tickers like AAPL into Stooq symbols like aapl.us."""
    
    # Normalize ticker text for Stooq formatting.
    symbol = ticker.lower().strip()
    
    # Add the US market suffix when the user enters a simple ticker.
    if "." not in symbol:
        symbol = f"{symbol}.us"
    return symbol

def fetch_stooq_history(ticker):
    """Fetch historical closes from Stooq's free CSV endpoint."""
    try:
        
        # Import pandas only when the Stooq fallback is needed.
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("pandas is not installed. Run: pip install pandas") from exc

    symbol = format_stooq_symbol(ticker)
    
    # Build the free Stooq CSV download URL.
    url = f"https://stooq.com/q/d/l/?s={symbol}&i=d"
    
    # Read Stooq historical data directly into a DataFrame.
    df = pd.read_csv(url)
    
    # Make sure Stooq returned usable closing prices.
    if df.empty or "Close" not in df.columns:
        raise ValueError(f"No Stooq historical data found for {ticker}.")

    # Remove rows where the Stooq close value is missing.
    df = df.dropna(subset=["Close"])
    if df.empty:
        raise ValueError(f"No usable Stooq close prices found for {ticker}.")

    dates = df["Date"].astype(str).tolist() if "Date" in df.columns else [str(i) for i in df.index]
    close_prices = df["Close"].astype(float).tolist()
    return {
        "dates": dates,
        "close": close_prices,
        "company_name": ticker.upper(),
        "source": "Stooq",
        "last_price_date": dates[-1],
        "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

def fetch_historical_data(ticker):
    """
    Fetch daily historical data. Uses yfinance first, then Stooq as a fallback.

    The function name is kept so the rest of the GUI does not need to change.
    """
    # Store source-specific errors so the final message is useful.
    errors = []

    try:
        
        # Try yfinance first because it is the richer data source.
        return fetch_yfinance_history(ticker)
    except Exception as e:
        
        # Save the yfinance failure and continue to the fallback source.
        errors.append(f"yfinance: {e}")

    try:
        
        # Use Stooq as a backup if yfinance fails.
        return fetch_stooq_history(ticker)
    except Exception as e:
        
        # Save the Stooq failure for the combined error message.
        errors.append(f"Stooq: {e}")

    raise RuntimeError("Failed to fetch historical data. " + " | ".join(errors))

def fetch_current_price(ticker):
    """
    Fetch the latest available close using the same yfinance/Stooq data pipeline.
    """
    
    # Reuse the same historical data pipeline for the current price.
    data = fetch_historical_data(ticker)
    
    # Pull close prices out of the fetched data package.
    close_prices = data.get("close", [])
    if not close_prices:
        raise ValueError(f"No close price found for {ticker}.")
    
    # Refresh the status panel if the GUI has already been created.
    if "market_status_title_label" in globals():
        update_market_status(
            data.get("company_name", ticker.upper()),
            ticker,
            float(close_prices[-1]),
            data.get("source", "Unknown"),
            data.get("last_price_date", "Unknown"),
            data.get("fetched_at", "Unknown")
        )

    # Use the most recent close as the displayed current price.
    return float(close_prices[-1])

#
# --- Two Hurst Methods: R/S and DFA ---
#

def estimate_hurst_exponent_rs(prices_array):
    """
    Old R/S approach via the hurst package.
    """
    # Convert prices to numeric form for the Hurst package.
    price_array = np.array(prices_array, dtype=float)
    
    # kind='price' is the classical R/S analysis
    # Estimate H with the package-based R/S method.
    H, c, data = compute_Hc(price_array, kind='price', simplified=True)
    
    # Return the raw estimate; model safety is applied later.
    return float(H)

def estimate_hurst_exponent_dfa(prices_array):
    """
    Estimate the Hurst exponent using a simple local DFA implementation.

    The hurst package does not support kind='dfa', so this avoids its internal
    unbound variable error while keeping the DFA option available in the GUI.
    """
    # Convert prices to a NumPy array for the local DFA method.
    prices = np.asarray(prices_array, dtype=float)
    
    # Require enough history for a meaningful Hurst estimate.
    if len(prices) < 100:
        raise ValueError("Series length must be greater or equal to 100 for DFA.")
    
    # DFA uses log prices, so all prices must be positive.
    if np.any(prices <= 0):
        raise ValueError("DFA requires positive prices for log transformation.")

    # Convert prices into log returns before DFA scaling.
    log_returns = np.diff(np.log(prices))
    
    # Build the cumulative deviation profile used by DFA.
    profile = np.cumsum(log_returns - np.mean(log_returns))
    n = len(profile)

    # Set the smallest window size used in the DFA regression.
    min_scale = 8
    max_scale = max(min(n // 4, 252), min_scale + 1)
    
    # Create logarithmically spaced window sizes for scale analysis.
    scales = np.unique(np.logspace(np.log10(min_scale), np.log10(max_scale), num=18).astype(int))

    # Store the average fluctuation measured at each valid scale.
    fluctuation_values = []
    valid_scales = []
    
    # Measure roughness at each candidate time scale.
    for scale in scales:
        if scale < 2 or scale >= n:
            continue

        # Split the profile into equal-sized windows.
        segment_count = n // scale
        if segment_count < 2:
            continue

        # Store detrended fluctuation values for this scale.
        rms_values = []
        
        # Create x-values for the local trend line.
        x = np.arange(scale)
        
        # Analyze each window at the current scale.
        for segment_index in range(segment_count):
            start = segment_index * scale
            segment = profile[start:start + scale]
            
            # Fit and evaluate a linear trend inside the segment.
            trend = np.polyval(np.polyfit(x, segment, 1), x)
            
            # Measure how far the segment moves away from its trend.
            rms = np.sqrt(np.mean((segment - trend) ** 2))
            
            # Keep only meaningful nonzero fluctuation values.
            if rms > 0:
                rms_values.append(rms)

        # Record this scale only if it produced usable measurements.
        if rms_values:
            valid_scales.append(scale)
            fluctuation_values.append(np.sqrt(np.mean(np.square(rms_values))))

    # Require at least two scales for the log-log regression.
    if len(valid_scales) < 2:
        raise ValueError("Not enough valid DFA scales to estimate Hurst exponent.")

    # Estimate H as the slope of the DFA log-log relationship.
    H = np.polyfit(np.log(valid_scales), np.log(fluctuation_values), 1)[0]
    
    # Return the raw estimate; model safety is applied later.
    return float(H)

def fetch_risk_free_rate():
    """Use the manual GUI risk-free rate input for demo reliability."""
    
    # Return None so the GUI uses the manual risk-free rate field.
    return None

def estimate_hurst_exponent(close_prices, selected_method):
    """Estimate Hurst exponent using the selected GUI method."""
    
    # Dispatch to the selected Hurst estimator.
    if selected_method == "R/S":
        return estimate_hurst_exponent_rs(close_prices)
    
    # Use the local DFA estimator when selected in the GUI.
    if selected_method == "DFA":
        return estimate_hurst_exponent_dfa(close_prices)
    raise ValueError(f"Unknown Hurst method: {selected_method}")

def calculate_rolling_volatility(close_prices, window_size):
    """Calculate annualized volatility from the latest rolling window."""
    
    # Reject volatility windows that are too small or too large.
    if window_size > len(close_prices) // 2 or window_size < 1:
        raise ValueError("Invalid volatility window size.")

    # Calculate daily log returns from close prices.
    daily_returns = np.diff(np.log(close_prices))
    
    # Make sure there are enough returns for the chosen window.
    if len(daily_returns) < window_size:
        raise ValueError("Not enough returns for the selected volatility window.")

    # Use the most recent returns for rolling volatility.
    window_slice = daily_returns[-window_size:]
    
    # Annualize daily volatility using the standard 252 trading-day assumption.
    return np.std(window_slice) * np.sqrt(252)

def convert_volatility_window_to_trading_days(value, unit):
    """Convert a user-friendly volatility lookback into trading days."""
    if value <= 0:
        raise ValueError("Volatility Lookback must be greater than zero.")

    if unit == "Days":
        trading_days = value
    elif unit == "Weeks":
        trading_days = value * 5
    elif unit == "Months":
        trading_days = value * 21
    elif unit == "Years":
        trading_days = value * 252
    else:
        raise ValueError(f"Unknown volatility lookback unit: {unit}")

    window_size = int(round(trading_days))
    if window_size < 1:
        raise ValueError("Volatility Lookback must be at least 1 trading day.")
    return window_size

def read_volatility_window():
    """Read the volatility lookback and convert it into trading days."""
    # Read the human-friendly value and unit from the GUI.
    window_value = safe_float(volatility_window_entry, "Volatility Lookback")
    window_unit = volatility_window_unit_combo.get()

    # Convert the selected unit into trading days for realized volatility.
    return convert_volatility_window_to_trading_days(window_value, window_unit)

def read_risk_free_rate():
    """Read the risk-free rate percent and convert it to decimal form."""
    # Check the optional automatic risk-free-rate hook.
    rf = fetch_risk_free_rate()
    if rf is not None:
        set_entry_value(risk_free_entry, f"{rf * 100:.2f}")
        return rf
    
    # Fall back to the manual percent input and convert it for Black-Scholes.
    return safe_float(risk_free_entry, "Risk-Free Rate") / 100

def convert_time_to_years(value, unit):
    """Convert a user-friendly time input into Black-Scholes years."""
    if value <= 0:
        raise ValueError("Time to Expiration must be greater than zero.")

    if unit == "Days":
        return value / 365
    if unit == "Weeks":
        return (value * 7) / 365
    if unit == "Months":
        return value / 12
    if unit == "Years":
        return value
    raise ValueError(f"Unknown time unit: {unit}")

def read_time_to_expiration():
    """Read the GUI time value and convert it into years for Black-Scholes."""
    # Read the human-friendly value and unit from the GUI.
    time_value = safe_float(time_entry, "Time to Expiration")
    time_unit = time_unit_combo.get()
    # Convert the user's unit into the annualized T used by Black-Scholes.
    T = convert_time_to_years(time_value, time_unit)
    # Show the converted value so the math convention is visible.
    set_entry_value(time_years_entry, f"{T:.4f}")
    return T

def prepare_option_inputs(ticker):
    """Fetch market data and prepare shared option inputs for 2D/3D plots."""
    
    # Fetch historical prices once for the selected ticker.
    data_dict = fetch_historical_data(ticker)

    # Extract data-source metadata for display.
    company_name = data_dict.get("company_name", ticker.upper())
    data_source = data_dict.get("source", "Unknown")
    last_price_date = data_dict.get("last_price_date", "Unknown")
    fetched_at = data_dict.get("fetched_at", "Unknown")

    # Extract the close-price series used by all calculations.
    close_prices = data_dict["close"]
    
    # Make sure the model has enough data to estimate Hurst.
    if len(close_prices) < 100:
        raise ValueError("Not enough historical data!")

    # Read the selected Hurst method from the dropdown.
    selected_method = hurst_method_combo.get()
    
    # Estimate raw H once and reuse it for both plot types.
    raw_H = estimate_hurst_exponent(close_prices, selected_method)
    
    # Clamp H only for model use so the raw estimate stays transparent.
    model_H = max(0.05, min(raw_H, 0.95))
    hurst_warning = ""
    if raw_H >= 0.95:
        hurst_warning = (
            f"Warning: Raw H = {raw_H:.3f}. Upper-bound saturation possible. "
            f"Model uses H = {model_H:.2f}."
        )
    elif raw_H <= 0.05:
        hurst_warning = (
            f"Warning: Raw H = {raw_H:.3f}. Lower-bound saturation possible. "
            f"Model uses H = {model_H:.2f}."
        )
    
    # Refresh the displayed Hurst values.
    set_entry_value(hurst_entry, f"{raw_H:.4f}")
    set_entry_value(model_h_entry, f"{model_H:.4f}")
    # Treat the latest close as the current underlying price.
    S0 = float(close_prices[-1])

    # Refresh the loaded company and market-data status panel.
    update_market_status(
        company_name,
        ticker,
        S0,
        data_source,
        last_price_date,
        fetched_at
    )
    
    # Read the risk-free rate used by Black-Scholes.
    r = read_risk_free_rate()
    
    # Read the strike price from the GUI.
    K = safe_float(strike_price_entry, "Strike Price")
    
    # Read time to expiration from the GUI and convert it to years.
    T = read_time_to_expiration()
    
    # Read the rolling volatility window and convert it to trading days.
    window_size = read_volatility_window()
    
    # Calculate historical annualized volatility.
    sigma = calculate_rolling_volatility(close_prices, window_size)
    
    # Apply Hurst-based fractional Brownian time scaling.
    time_scaling_factor = T ** (model_H - 0.5)
    sigma_fractal = sigma * time_scaling_factor
    set_entry_value(time_scaling_entry, f"{time_scaling_factor:.4f}")
    set_entry_value(hist_vol_entry, f"{sigma * 100:.2f}")
    set_entry_value(fractal_vol_entry, f"{sigma_fractal * 100:.2f}")
    return {
        "S0": S0,
        "K": K,
        "T": T,
        "r": r,
        "sigma": sigma,
        "sigma_fractal": sigma_fractal,
        "raw_H": raw_H,
        "model_H": model_H,
        "time_scaling_factor": time_scaling_factor,
        "window_size": window_size,
        "hurst_warning": hurst_warning,
        "selected_method": selected_method
    }

def calculate_call_delta(S, K, T, r, sigma):
    """Calculate Black-Scholes call delta for scalar or array stock prices."""
    
    # Validate Black-Scholes inputs before calculating delta.
    if np.any(np.asarray(K) <= 0):
        raise ValueError("Strike Price must be greater than zero.")
    if np.any(np.asarray(T) <= 0):
        raise ValueError("Time to Expiration must be greater than zero.")
    if np.any(np.asarray(sigma) <= 0):
        raise ValueError("Volatility must be greater than zero.")

    # Calculate the Black-Scholes d1 term.
    d1 = (
        np.log(S / K) + (r + 0.5 * sigma**2) * T
    ) / (sigma * np.sqrt(T))
    
    # Call delta is the normal CDF of d1.
    return norm.cdf(d1)


def calculate_call_gamma(S, K, T, r, sigma):
    """Calculate Black-Scholes gamma for scalar or array stock prices."""

    # Validate Black-Scholes inputs before calculating gamma.
    if np.any(np.asarray(K) <= 0):
        raise ValueError("Strike Price must be greater than zero.")
    if np.any(np.asarray(T) <= 0):
        raise ValueError("Time to Expiration must be greater than zero.")
    if np.any(np.asarray(sigma) <= 0):
        raise ValueError("Volatility must be greater than zero.")

    # Calculate the Black-Scholes d1 term.
    d1 = (
        np.log(S / K) + (r + 0.5 * sigma**2) * T
    ) / (sigma * np.sqrt(T))

    # Gamma measures how sharply delta changes as stock price changes.
    return norm.pdf(d1) / (S * sigma * np.sqrt(T))


def calculate_stage_metrics(inputs, stage_percent):
    """Calculate delta, volatility, and gamma at one option-life stage."""

    # Read shared model inputs from the prepared-input package.
    S = inputs["S0"]
    K = inputs["K"]
    original_T = inputs["T"]
    r = inputs["r"]
    sigma = inputs["sigma"]
    model_H = inputs["model_H"]

    # Convert elapsed option life into remaining time to expiration.
    elapsed_fraction = stage_percent / 100

    # Avoid true expiration because Black-Scholes delta is discontinuous there.
    min_remaining_T = max(0.001, original_T / 50)
    remaining_T = max(min_remaining_T, original_T * (1 - elapsed_fraction))

    # Apply Hurst-based fractional Brownian time scaling at this stage.
    time_scaling = remaining_T ** (model_H - 0.5)
    sigma_fractal_stage = sigma * time_scaling

    # Calculate stage deltas for standard and fractal volatility.
    standard_delta = calculate_call_delta(S, K, remaining_T, r, sigma)
    fractal_delta = calculate_call_delta(S, K, remaining_T, r, sigma_fractal_stage)

    # Calculate stage gamma to summarize boundary sensitivity at current price.
    standard_gamma = calculate_call_gamma(S, K, remaining_T, r, sigma)
    fractal_gamma = calculate_call_gamma(S, K, remaining_T, r, sigma_fractal_stage)

    return {
        "stage_percent": stage_percent,
        "remaining_T": remaining_T,
        "standard_delta": float(standard_delta),
        "fractal_delta": float(fractal_delta),
        "delta_difference": float(fractal_delta - standard_delta),
        "fractal_volatility": sigma_fractal_stage,
        "standard_gamma": float(standard_gamma),
        "fractal_gamma": float(fractal_gamma),
        "gamma_difference": float(fractal_gamma - standard_gamma)
    }

def set_entry_value(entry, value):
    """Update normal or readonly entry widgets."""
    
    # Remember whether the entry was readonly.
    previous_state = entry.cget("state")
    
    # Temporarily unlock the entry so it can be updated.
    entry.config(state="normal")
    
    # Clear the previous displayed value.
    entry.delete(0, tk.END)
    
    # Insert the new displayed value.
    entry.insert(0, value)
    
    # Restore the entry to its original state.
    entry.config(state=previous_state)

def set_market_status_welcome():
    """Show the startup message in the market status panel."""
    if "market_status_title_label" not in globals():
        return

    market_status_title_label.config(text="Enter a stock ticker symbol to begin.")
    market_status_price_label.config(
        text="The app will fetch market data and compare Standard Delta against Fractal Delta."
    )
    market_status_date_label.config(text="")
    market_status_source_label.config(text="")
    market_status_fetched_label.config(text="")

def update_market_status(company_name, ticker, current_price, data_source, last_price_date, fetched_at):
    """Show loaded company and market-data details in the status panel."""
    if "market_status_title_label" not in globals():
        return

    market_status_title_label.config(text=f"{company_name} ({ticker.upper()})")
    market_status_price_label.config(text=f"Current Price: ${current_price:.2f}")
    market_status_date_label.config(text=f"Last Price Date: {last_price_date}")
    market_status_source_label.config(text=f"Data Source: {data_source}")
    market_status_fetched_label.config(text=f"Fetched At: {fetched_at}")
def update_delta_outputs(standard_delta, fractal_delta):
    """Display point delta values and the fractal-vs-standard impact."""
    
    # Measure the change caused by the fractal adjustment.
    fractal_impact = fractal_delta - standard_delta
    
    # Display standard delta in the GUI.
    set_entry_value(standard_delta_entry, f"{standard_delta:.4f}")
    
    # Display fractal delta in the GUI.
    set_entry_value(fractal_delta_entry, f"{fractal_delta:.4f}")
    
    # Display the signed fractal impact in the GUI.
    set_entry_value(fractal_impact_entry, f"{fractal_impact:+.4f}")

#
# --- Actions ---
#

# Store the latest calculated inputs so plot buttons can reuse them.
calculated_inputs = None
calculated_signature = None

def get_input_signature():
    """Capture the current GUI inputs that affect calculations."""
    return (
        ticker_entry.get().upper().strip(),
        strike_price_entry.get().strip(),
        hurst_method_combo.get(),
        volatility_window_entry.get().strip(),
        volatility_window_unit_combo.get(),
        time_entry.get().strip(),
        time_unit_combo.get(),
        risk_free_entry.get().strip()
    )
def fetch_price_action():
    """Fetch the stock price and display in the current_price_entry."""
    
    # Read and normalize the ticker symbol from the GUI.
    ticker = ticker_entry.get().upper().strip()
    
    # Stop if the ticker field is empty.
    if not ticker:
        messagebox.showerror("Input Error", "Please enter a ticker symbol.")
        return
    try:
        # Fetch the latest available price.
        price = fetch_current_price(ticker)
        
       # Update the readonly current-price field.
        set_entry_value(current_price_entry, f"{price:.2f}")
        messagebox.showinfo("Info", f"Current price for {ticker}: {price:.2f}")
    except Exception as e:
        messagebox.showerror("Error", f"Error fetching current price: {e}")

def calculate_data_action(show_message=True):
    """Fetch market data, calculate model inputs, and cache them for plotting."""
    global calculated_inputs, calculated_signature

    # Read and normalize the ticker symbol from the GUI.
    ticker = ticker_entry.get().upper().strip()

    # Stop if the ticker field is empty.
    if not ticker:
        error_label.config(text="Ticker symbol cannot be empty.", foreground="red")
        return None

    try:
        # Prepare and cache all shared market and option inputs.
        inputs = prepare_option_inputs(ticker)
        calculated_inputs = inputs
        calculated_signature = get_input_signature()

        # Display the latest close as the current stock price.
        set_entry_value(current_price_entry, f"{inputs['S0']:.2f}")

        # Calculate point deltas from the cached inputs.
        standard_delta = calculate_call_delta(
            inputs["S0"], inputs["K"], inputs["T"], inputs["r"], inputs["sigma"]
        )
        fractal_delta = calculate_call_delta(
            inputs["S0"], inputs["K"], inputs["T"], inputs["r"], inputs["sigma_fractal"]
        )

        # Refresh the numeric delta outputs in the GUI.
        update_delta_outputs(standard_delta, fractal_delta)

        # Show H warnings after a successful calculation, or clear previous errors.
        warning = inputs["hurst_warning"]
        if warning:
            error_label.config(text=warning, foreground="orange")
        elif show_message:
            error_label.config(text="Data calculated. Ready to plot 2D or 3D.", foreground="green")
        else:
            error_label.config(text="", foreground="black")

        return inputs

    except ValueError as e:
        error_label.config(text=f"Error: {e}", foreground="red")
    except Exception as e:
        error_label.config(text=f"Error: {e}", foreground="red")

    return None

def get_calculated_inputs():
    """Return cached inputs, or calculate them if the cache is missing or outdated."""
    # Recalculate if the user has not calculated yet or changed model inputs.
    if calculated_inputs is None or get_input_signature() != calculated_signature:
        return calculate_data_action(show_message=False)

    # Reuse the latest calculated values for plotting.
    return calculated_inputs
def fetch_and_plot():
    """Fetch prepared inputs and plot 2D delta comparison curves."""
    
    # Read and normalize the ticker symbol from the GUI.
    ticker = ticker_entry.get().upper().strip()
    
    # Stop if the ticker field is empty.
    if not ticker:
        error_label.config(text="Ticker symbol cannot be empty.", foreground="red")
        return

    try:
        # Reuse the latest calculated inputs, or calculate them if needed.
        inputs = get_calculated_inputs()
        if inputs is None:
            return
        
        # Unpack the prepared values needed for plotting.
        S0 = inputs["S0"]
        K = inputs["K"]
        T = inputs["T"]
        r = inputs["r"]
        sigma = inputs["sigma"]
        sigma_fractal = inputs["sigma_fractal"]
        model_H = inputs["model_H"]
        window_size = inputs["window_size"]
        selected_method = inputs["selected_method"]

        # Create the stock-price range for the 2D plot.
        S_range = np.linspace(max(0.01, S0 - 30), S0 + 30, 100)
        
        # Calculate the standard delta curve.
        delta_standard = calculate_call_delta(S_range, K, T, r, sigma)
        
        # Calculate the fractal-adjusted delta curve.
        delta_fractal = calculate_call_delta(S_range, K, T, r, sigma_fractal)
        

        # Calculate standard delta at the current stock price.
        std_delta_at_S0 = calculate_call_delta(S0, K, T, r, sigma)
        
        # Calculate fractal delta at the current stock price.
        frac_delta_at_S0 = calculate_call_delta(S0, K, T, r, sigma_fractal)
        
        # Measure the point difference between fractal and standard delta.
        fractal_impact = frac_delta_at_S0 - std_delta_at_S0
        
        # Refresh the numeric delta outputs in the GUI.
        update_delta_outputs(std_delta_at_S0, frac_delta_at_S0)

        # Create the 2D Matplotlib figure with room for a right-side guide.
        fig = plt.figure(figsize=(12, 6))
        fig.subplots_adjust(left=0.08, right=0.72, top=0.88, bottom=0.12)
        
        # Get the current plot axes.
        ax = fig.add_subplot(111)
        
        # Plot both delta curves on the same axes for comparison.
        ax.plot(S_range, delta_standard, label="Standard Delta (Black-Scholes)", color="blue")
        ax.plot(S_range, delta_fractal, label=f"Fractal Delta (Model H = {model_H:.2f})", color="orange", linestyle="--")
        ax.axvline(x=S0, color="red", linestyle="--", label=f"Current Price (${S0:.2f})")
        ax.axvline(x=K, color="green", linestyle=":", label=f"Strike (${K:.2f})")
        ax.scatter([S0], [std_delta_at_S0], color="blue", edgecolor="black", s=70, zorder=5)
        ax.scatter([S0], [frac_delta_at_S0], color="orange", edgecolor="black", s=70, zorder=5)
        ax.set_xlabel("Stock Price")
        ax.set_ylabel("Delta (Δ)")
        ax.set_title(f"Call Option Delta vs. Stock Price\n({selected_method} Method) ({ticker})")
        
        # Add a grid for easier visual comparison.
        ax.grid(True)

        # Create a dedicated right-side panel for the 2D chart guide.
        info_ax = fig.add_axes([0.74, 0.18, 0.24, 0.64])
        info_ax.axis("off")

        # Use real legend handles so colors and line styles match the chart.
        legend_elements = [
            Line2D(
                [0], [0],
                color="blue",
                linewidth=2,
                label="Standard Delta curve"
            ),
            Line2D(
                [0], [0],
                color="orange",
                linestyle="--",
                linewidth=2,
                label="Fractal Delta curve"
            ),
            Line2D(
                [0], [0],
                color="red",
                linestyle="--",
                linewidth=2,
                label=f"Current stock price: ${S0:.2f}"
            ),
            Line2D(
                [0], [0],
                color="green",
                linestyle=":",
                linewidth=2,
                label=f"Strike price: ${K:.2f}"
            ),
            Line2D(
                [0], [0],
                color="blue",
                marker="o",
                linestyle="None",
                markerfacecolor="blue",
                markeredgecolor="black",
                label=f"Standard Delta at current price: {std_delta_at_S0:.4f}"
            ),
            Line2D(
                [0], [0],
                color="orange",
                marker="o",
                linestyle="None",
                markerfacecolor="orange",
                markeredgecolor="black",
                label=f"Fractal Delta at current price: {frac_delta_at_S0:.4f}"
            ),
            Line2D(
                [0], [0],
                color="purple",
                marker="s",
                linestyle="None",
                label=f"Delta difference: {fractal_impact:+.4f}"
            ),
            Line2D(
                [0], [0],
                color="black",
                linestyle="None",
                label=f"Historical volatility ({window_size}d): {sigma * 100:.2f}%"
            ),
            Line2D(
                [0], [0],
                color="black",
                linestyle="None",
                label=f"Fractal volatility: {sigma_fractal * 100:.2f}%"
            )
        ]

        info_ax.legend(
            handles=legend_elements,
            loc="upper left",
            title="Chart Guide",
            fontsize=8,
            title_fontsize=10,
            frameon=True,
            fancybox=True,
            framealpha=0.95,
            borderpad=0.8,
            labelspacing=0.8,
            handlelength=2.0
        )

        # Display the finished plot window.
        plt.show()
        
        # Show H warnings after a successful plot, or show a short success message.
        warning = inputs["hurst_warning"]
        error_label.config(text=warning if warning else "Plot complete.", foreground="orange" if warning else "green")

    except ValueError as e:
        error_label.config(text=f"Error: {e}", foreground="red")
    except Exception as e:
        error_label.config(text=f"Error: {e}", foreground="red")

def plot_3d_deltas():
    """Fetch prepared inputs and plot 3D delta surfaces."""
    
    # Read and normalize the ticker symbol from the GUI.
    ticker = ticker_entry.get().upper().strip()
    
    # Stop if the ticker field is empty.
    if not ticker:
        error_label.config(text="Ticker symbol cannot be empty.", foreground="red")
        return

    try:
        # Reuse the latest calculated inputs, or calculate them if needed.
        inputs = get_calculated_inputs()
        if inputs is None:
            return
        
        # Unpack the prepared values needed for plotting.
        S0 = inputs["S0"]
        K = inputs["K"]
        T = inputs["T"]
        r = inputs["r"]
        sigma = inputs["sigma"]
        sigma_fractal = inputs["sigma_fractal"]
        model_H = inputs["model_H"]
        selected_method = inputs["selected_method"]

        # Create remaining-time range for Black-Scholes math.
        min_remaining_T = max(0.001, T / 50)
        remaining_T_range = np.linspace(T, min_remaining_T, 50)

        # Convert remaining time into elapsed option-life percentage for plotting.
        elapsed_pct_range = 100 * (T - remaining_T_range) / T
        
        # Create the stock-price range for the 3D plot.
        S_range = np.linspace(max(0.01, S0 - 30), S0 + 30, 50)
        
        # Build the 3D grid using remaining time for math and elapsed percent for display.
        remaining_T_grid, S_grid = np.meshgrid(remaining_T_range, S_range)
        elapsed_pct_grid, _ = np.meshgrid(elapsed_pct_range, S_range)

        # Calculate the standard delta surface using remaining time.
        delta_standard = calculate_call_delta(S_grid, K, remaining_T_grid, r, sigma)
        
        # Calculate the fractal-adjusted delta surface using time-varying Hurst scaling.
        sigma_fractal_grid = sigma * (remaining_T_grid ** (model_H - 0.5))
        delta_fractal = calculate_call_delta(S_grid, K, remaining_T_grid, r, sigma_fractal_grid)

        # Create the 3D Matplotlib figure.
        fig = plt.figure(figsize=(14, 8))
        fig.subplots_adjust(left=0.04, right=0.68, top=0.90, bottom=0.08)
        
        # Add 3D axes to the figure.
        ax = fig.add_subplot(111, projection="3d")
        
        # Plot both delta surfaces on the same 3D axes for comparison.
        ax.plot_surface(S_grid, elapsed_pct_grid, delta_standard, color="seagreen", alpha=0.50)
        ax.plot_surface(S_grid, elapsed_pct_grid, delta_fractal, color="orange", alpha=0.45)
        ax.set_xlabel("Stock Price")
        ax.set_ylabel("Option Life Elapsed (%)")
        ax.set_zlabel("Delta (Δ)")
        ax.set_title(f"3D Delta Surface ({selected_method} Method) for {ticker}")
        ax.view_init(elev=16, azim=-120, roll=0)

        # Set fixed full-view boundaries for bounded 3D zooming.
        full_x_limits = (float(S_range.min()), float(S_range.max()))
        full_y_limits = (0.0, 100.0)
        full_z_limits = (-0.05, 1.05)

        # Apply the full-view axis limits before any user zooming.
        ax.set_xlim(full_x_limits)
        ax.set_ylim(full_y_limits)
        ax.set_zlim(full_z_limits)

        # Keep the 3D box visually stable while zooming.
        try:
            ax.set_box_aspect((1.4, 1.0, 0.8))
        except Exception:
            pass

        # Purchase/evaluation point appears at 0% elapsed option life.
        purchase_elapsed_pct = 0.0
        purchase_T = T

        # Calculate standard delta at the purchase/evaluation point.
        S0_std_delta_3d = calculate_call_delta(S0, K, purchase_T, r, sigma)
        
        # Calculate fractal delta at the purchase/evaluation point.
        purchase_sigma_fractal = sigma * (purchase_T ** (model_H - 0.5))
        S0_frac_delta_3d = calculate_call_delta(S0, K, purchase_T, r, purchase_sigma_fractal)
        
        # Measure the point difference between fractal and standard delta.
        fractal_impact = S0_frac_delta_3d - S0_std_delta_3d

        # Calculate stage metrics for the option-life table.
        stage_points = [0, 25, 50, 75, 95, 99.999]
        stage_rows = [calculate_stage_metrics(inputs, stage) for stage in stage_points]
        
        # Refresh the numeric outputs after the 3D calculation.
        update_delta_outputs(S0_std_delta_3d, S0_frac_delta_3d)

        # Mark the purchase/evaluation point on both surfaces.
        ax.scatter([S0], [purchase_elapsed_pct], [S0_std_delta_3d], color="blue", edgecolor="black", s=70, depthshade=False)
        ax.scatter([S0], [purchase_elapsed_pct], [S0_frac_delta_3d], color="orange", edgecolor="black", s=70, depthshade=False)

        # Draw guide lines across elapsed option life while calculating with remaining time.
        standard_s0_line = calculate_call_delta(S0, K, remaining_T_range, r, sigma)
        fractal_s0_sigma_line = sigma * (remaining_T_range ** (model_H - 0.5))
        fractal_s0_line = calculate_call_delta(S0, K, remaining_T_range, r, fractal_s0_sigma_line)
        standard_k_line = calculate_call_delta(K, K, remaining_T_range, r, sigma)
        fractal_k_sigma_line = sigma * (remaining_T_range ** (model_H - 0.5))
        fractal_k_line = calculate_call_delta(K, K, remaining_T_range, r, fractal_k_sigma_line)
        ax.plot([S0] * len(elapsed_pct_range), elapsed_pct_range, standard_s0_line, color="blue", linestyle="--", linewidth=1.5)
        ax.plot([S0] * len(elapsed_pct_range), elapsed_pct_range, fractal_s0_line, color="orange", linestyle="--", linewidth=1.5)
        ax.plot([K] * len(elapsed_pct_range), elapsed_pct_range, standard_k_line, color="green", linestyle=":", linewidth=1.5)
        ax.plot([K] * len(elapsed_pct_range), elapsed_pct_range, fractal_k_line, color="green", linestyle=":", linewidth=1.5)

        # Create a compact right-side panel for the chart guide.
        info_ax = fig.add_axes([0.70, 0.58, 0.29, 0.30])
        info_ax.axis("off")

        # Use real legend handles so colors and line styles match the chart.
        legend_elements = [
            Patch(facecolor="seagreen", alpha=0.50, label="Standard delta surface"),
            Patch(facecolor="orange", alpha=0.45, label="Fractal delta surface"),
            Line2D(
                [0], [0],
                color="blue",
                linestyle="--",
                marker="o",
                markerfacecolor="blue",
                markeredgecolor="black",
                label=f"Standard Delta @ 0% life: {S0_std_delta_3d:.4f}"
            ),
            Line2D(
                [0], [0],
                color="orange",
                linestyle="--",
                marker="o",
                markerfacecolor="orange",
                markeredgecolor="black",
                label=f"Fractal Delta @ 0% life: {S0_frac_delta_3d:.4f}"
            ),
            Line2D(
                [0], [0],
                color="green",
                linestyle=":",
                linewidth=2,
                label=f"Strike price guide: ${K:.2f}"
            ),
            Line2D(
                [0], [0],
                color="red",
                linestyle="None",
                marker="o",
                label=f"Current stock price: ${S0:.2f}"
            ),
            Line2D(
                [0], [0],
                color="purple",
                linestyle="None",
                marker="s",
                label=f"Delta difference: {fractal_impact:+.4f}"
            ),
            Line2D(
                [0], [0],
                color="none",
                linestyle="None",
                label="Mouse wheel: zoom graph"
            ),
            Line2D(
                [0], [0],
                color="none",
                linestyle="None",
                label="R key: reset view"
            )
        ]

        info_ax.legend(
            handles=legend_elements,
            loc="upper left",
            title="Chart Guide",
            fontsize=7,
            title_fontsize=9,
            frameon=True,
            fancybox=True,
            framealpha=0.95,
            borderpad=0.6,
            labelspacing=0.45,
            handlelength=1.8
        )

        # Create a second right-side panel for stage-by-stage metrics.
        table_ax = fig.add_axes([0.70, 0.07, 0.29, 0.47])
        table_ax.axis("off")

        # Build a fitted table showing how the model changes as option life elapses.
        stage_table_headers = [
            "Elapsed\nLife",
            "Years\nLeft",
            "Standard\nDelta",
            "Fractal\nDelta",
            "Delta\nImpact",
            "Fractal\nVol",
            "Gamma\nImpact"
        ]
        stage_table_rows = []
        for row in stage_rows:
            if row["stage_percent"] >= 99:
                stage_label = f"{row['stage_percent']:.3f}%"
            else:
                stage_label = f"{row['stage_percent']:.0f}%"

            stage_table_rows.append([
                stage_label,
                f"{row['remaining_T']:.3f}",
                f"{row['standard_delta']:.3f}",
                f"{row['fractal_delta']:.3f}",
                f"{row['delta_difference']:+.3f}",
                f"{row['fractal_volatility'] * 100:.1f}%",
                f"{row['gamma_difference']:+.4f}"
            ])

        table_ax.text(
            0.02, 0.98,
            "Option Life Table",
            ha="left",
            va="top",
            fontsize=10,
            fontweight="bold"
        )

        stage_table = table_ax.table(
            cellText=stage_table_rows,
            colLabels=stage_table_headers,
            cellLoc="center",
            colLoc="center",
            bbox=[0.00, 0.02, 1.00, 0.86]
        )
        stage_table.auto_set_font_size(False)
        stage_table.set_fontsize(6.8)

        # Style the table and color positive/negative impact values.
        for (table_row, table_col), cell in stage_table.get_celld().items():
            cell.set_edgecolor("gray")
            cell.set_linewidth(0.4)
            if table_row == 0:
                cell.set_facecolor("#f2f2f2")
                cell.get_text().set_fontweight("bold")
            elif table_col in (4, 6):
                metric_key = "delta_difference" if table_col == 4 else "gamma_difference"
                metric_value = stage_rows[table_row - 1][metric_key]
                if metric_value > 0:
                    cell.get_text().set_color("green")
                elif metric_value < 0:
                    cell.get_text().set_color("red")
        def clamp_limits(center, new_width, full_limits, min_width):
            """Return axis limits centered on center, bounded by full limits."""
            full_min, full_max = full_limits
            full_width = full_max - full_min

            # Keep zoom width inside the full range and above the minimum width.
            new_width = min(new_width, full_width)
            new_width = max(new_width, min_width)

            half_width = new_width / 2
            low = center - half_width
            high = center + half_width

            # Shift the low edge back inside the full boundary.
            if low < full_min:
                high += full_min - low
                low = full_min

            # Shift the high edge back inside the full boundary.
            if high > full_max:
                low -= high - full_max
                high = full_max

            return low, high

        def zoom_3d(event):
            """Mouse-wheel zoom for the 3D axis only."""
            if event.inaxes != ax:
                return

            # Scroll up zooms in; scroll down zooms out.
            if event.button == "up":
                scale_factor = 0.85
            elif event.button == "down":
                scale_factor = 1 / 0.85
            else:
                return

            current_xlim = ax.get_xlim()
            current_ylim = ax.get_ylim()
            current_zlim = ax.get_zlim()

            x_center = sum(current_xlim) / 2
            y_center = sum(current_ylim) / 2
            z_center = sum(current_zlim) / 2

            x_width = (current_xlim[1] - current_xlim[0]) * scale_factor
            y_width = (current_ylim[1] - current_ylim[0]) * scale_factor
            z_width = (current_zlim[1] - current_zlim[0]) * scale_factor

            min_x_width = (full_x_limits[1] - full_x_limits[0]) * 0.20
            min_y_width = (full_y_limits[1] - full_y_limits[0]) * 0.25
            min_z_width = (full_z_limits[1] - full_z_limits[0]) * 0.30

            ax.set_xlim(clamp_limits(x_center, x_width, full_x_limits, min_x_width))
            ax.set_ylim(clamp_limits(y_center, y_width, full_y_limits, min_y_width))
            ax.set_zlim(clamp_limits(z_center, z_width, full_z_limits, min_z_width))

            fig.canvas.draw_idle()

        def reset_3d_view(event):
            """Press R to reset zoom and camera angle."""
            if event.key and event.key.lower() == "r":
                ax.set_xlim(full_x_limits)
                ax.set_ylim(full_y_limits)
                ax.set_zlim(full_z_limits)
                ax.view_init(elev=16, azim=-120, roll=0)
                fig.canvas.draw_idle()

        # Connect scroll zoom and keyboard reset to this figure only.
        fig.canvas.mpl_connect("scroll_event", zoom_3d)
        fig.canvas.mpl_connect("key_press_event", reset_3d_view)

        # Display the finished plot window.
        plt.show()
        
        # Show H warnings after a successful plot, or show a short success message.
        warning = inputs["hurst_warning"]
        error_label.config(text=warning if warning else "Plot complete.", foreground="orange" if warning else "green")

    except ValueError as e:
        error_label.config(text=f"Error: {e}", foreground="red")
    except Exception as e:
        error_label.config(text=f"Error: {e}", foreground="red")

#
# --- Tkinter GUI Setup ---
#

# Create the main Tkinter application window.
root = tk.Tk()
root.title("Fractal Delta Analyzer")

# Create a padded frame to hold all GUI controls.
frame = ttk.Frame(root, padding="10")
frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

# Application Title
app_title_label = ttk.Label(frame, text="Fractal Delta Analyzer", font=("Segoe UI", 16, "bold"))
app_title_label.grid(row=0, column=0, columnspan=3, padx=5, pady=(5, 0), sticky=tk.W)
app_subtitle_label = ttk.Label(frame, text="Options Delta Calculator with Hurst-Based Volatility Scaling")
app_subtitle_label.grid(row=1, column=0, columnspan=3, padx=5, pady=(0, 8), sticky=tk.W)

# Welcome / Company Info Panel
market_status_frame = ttk.LabelFrame(frame, text="Market Data")
market_status_frame.grid(row=2, column=0, columnspan=3, padx=5, pady=5, sticky=(tk.W, tk.E))
market_status_title_label = ttk.Label(market_status_frame, text="", font=("Segoe UI", 10, "bold"))
market_status_title_label.grid(row=0, column=0, padx=8, pady=(6, 2), sticky=tk.W)
market_status_price_label = ttk.Label(market_status_frame, text="")
market_status_price_label.grid(row=1, column=0, padx=8, pady=2, sticky=tk.W)
market_status_date_label = ttk.Label(market_status_frame, text="")
market_status_date_label.grid(row=2, column=0, padx=8, pady=2, sticky=tk.W)
market_status_source_label = ttk.Label(market_status_frame, text="")
market_status_source_label.grid(row=3, column=0, padx=8, pady=2, sticky=tk.W)
market_status_fetched_label = ttk.Label(market_status_frame, text="")
market_status_fetched_label.grid(row=4, column=0, padx=8, pady=(2, 6), sticky=tk.W)
set_market_status_welcome()

# Option Inputs
option_frame = ttk.LabelFrame(frame, text="Option Inputs")
option_frame.grid(row=3, column=0, columnspan=3, padx=5, pady=5, sticky=(tk.W, tk.E))
option_frame.columnconfigure(0, minsize=190)
option_frame.columnconfigure(1, minsize=90)
option_frame.columnconfigure(2, minsize=110)

# Ticker Input
ticker_label = ttk.Label(option_frame, text="Ticker Symbol:")
ticker_label.grid(row=0, column=0, padx=5, pady=5, sticky=tk.E)
ticker_entry = ttk.Entry(option_frame, width=10)
ticker_entry.grid(row=0, column=1, padx=5, pady=5, sticky=tk.W)
fetch_price_btn = ttk.Button(option_frame, text="Fetch Current Price", command=fetch_price_action)
fetch_price_btn.grid(row=0, column=2, padx=5, pady=5, sticky=tk.W)

# Current Price Display
current_price_label = ttk.Label(option_frame, text="Current Price:")
current_price_label.grid(row=1, column=0, padx=5, pady=5, sticky=tk.E)
current_price_entry = ttk.Entry(option_frame, width=10, state="readonly")
current_price_entry.grid(row=1, column=1, padx=5, pady=5, sticky=tk.W)
current_price_unit_label = ttk.Label(option_frame, text="USD")
current_price_unit_label.grid(row=1, column=2, padx=5, pady=5, sticky=tk.W)

# Strike Price Input
strike_price_label = ttk.Label(option_frame, text="Strike Price:")
strike_price_label.grid(row=2, column=0, padx=5, pady=5, sticky=tk.E)
strike_price_entry = ttk.Entry(option_frame, width=10)
strike_price_entry.grid(row=2, column=1, padx=5, pady=5, sticky=tk.W)
strike_price_unit_label = ttk.Label(option_frame, text="USD")
strike_price_unit_label.grid(row=2, column=2, padx=5, pady=5, sticky=tk.W)

# Hurst Method Combo
hurst_method_label = ttk.Label(option_frame, text="Hurst Method:")
hurst_method_label.grid(row=3, column=0, padx=5, pady=5, sticky=tk.E)
hurst_method_combo = ttk.Combobox(option_frame, values=["R/S", "DFA"], width=5, state="readonly")
hurst_method_combo.set("R/S")
hurst_method_combo.grid(row=3, column=1, padx=5, pady=5, sticky=tk.W)

# Volatility Lookback Input
volatility_window_label = ttk.Label(option_frame, text="Volatility Lookback:")
volatility_window_label.grid(row=4, column=0, padx=5, pady=5, sticky=tk.E)
volatility_window_entry = ttk.Entry(option_frame, width=5)
volatility_window_entry.insert(0, "3")
volatility_window_entry.grid(row=4, column=1, padx=5, pady=5, sticky=tk.W)
volatility_window_unit_combo = ttk.Combobox(option_frame, values=["Days", "Weeks", "Months", "Years"], width=8, state="readonly")
volatility_window_unit_combo.set("Months")
volatility_window_unit_combo.grid(row=4, column=2, padx=5, pady=5, sticky=tk.W)

# Time to Expiration Input
time_label = ttk.Label(option_frame, text="Time to Expiration:")
time_label.grid(row=5, column=0, padx=5, pady=5, sticky=tk.E)
time_entry = ttk.Entry(option_frame, width=5)
time_entry.insert(0, "3")
time_entry.grid(row=5, column=1, padx=5, pady=5, sticky=tk.W)
time_unit_combo = ttk.Combobox(option_frame, values=["Days", "Weeks", "Months", "Years"], width=8, state="readonly")
time_unit_combo.set("Months")
time_unit_combo.grid(row=5, column=2, padx=5, pady=5, sticky=tk.W)

# Annualized Time Display
time_years_label = ttk.Label(option_frame, text="T:")
time_years_label.grid(row=6, column=0, padx=5, pady=5, sticky=tk.E)
time_years_entry = ttk.Entry(option_frame, width=10, state="readonly")
time_years_entry.grid(row=6, column=1, padx=5, pady=5, sticky=tk.W)
time_years_unit_label = ttk.Label(option_frame, text="years")
time_years_unit_label.grid(row=6, column=2, padx=5, pady=5, sticky=tk.W)
set_entry_value(time_years_entry, "0.2500")

# Risk-Free Rate Input
risk_free_label = ttk.Label(option_frame, text="Risk-Free Rate:")
risk_free_label.grid(row=7, column=0, padx=5, pady=5, sticky=tk.E)
risk_free_entry = ttk.Entry(option_frame, width=10)
risk_free_entry.insert(0, "3.80")
risk_free_entry.grid(row=7, column=1, padx=5, pady=5, sticky=tk.W)
risk_free_unit_label = ttk.Label(option_frame, text="%")
risk_free_unit_label.grid(row=7, column=2, padx=5, pady=5, sticky=tk.W)

# Model Diagnostics
diagnostics_frame = ttk.LabelFrame(frame, text="Model Diagnostics")
diagnostics_frame.grid(row=4, column=0, columnspan=3, padx=5, pady=5, sticky=(tk.W, tk.E))
diagnostics_frame.columnconfigure(0, minsize=190)
diagnostics_frame.columnconfigure(1, minsize=90)
diagnostics_frame.columnconfigure(2, minsize=110)

# Raw Hurst Exponent Display
hurst_label = ttk.Label(diagnostics_frame, text="Raw H Estimate:")
hurst_label.grid(row=0, column=0, padx=5, pady=5, sticky=tk.E)
hurst_entry = ttk.Entry(diagnostics_frame, width=10, state="readonly")
hurst_entry.grid(row=0, column=1, padx=5, pady=5, sticky=tk.W)

# Model Hurst Exponent Display
model_h_label = ttk.Label(diagnostics_frame, text="Model H Used:")
model_h_label.grid(row=1, column=0, padx=5, pady=5, sticky=tk.E)
model_h_entry = ttk.Entry(diagnostics_frame, width=10, state="readonly")
model_h_entry.grid(row=1, column=1, padx=5, pady=5, sticky=tk.W)

# Time Scaling Factor Display
time_scaling_label = ttk.Label(diagnostics_frame, text="Time Scaling Factor:")
time_scaling_label.grid(row=2, column=0, padx=5, pady=5, sticky=tk.E)
time_scaling_entry = ttk.Entry(diagnostics_frame, width=10, state="readonly")
time_scaling_entry.grid(row=2, column=1, padx=5, pady=5, sticky=tk.W)
time_scaling_unit_label = ttk.Label(diagnostics_frame, text="x")
time_scaling_unit_label.grid(row=2, column=2, padx=5, pady=5, sticky=tk.W)

# Historical Volatility Display
hist_vol_label = ttk.Label(diagnostics_frame, text="Hist. Volatility:")
hist_vol_label.grid(row=3, column=0, padx=5, pady=5, sticky=tk.E)
hist_vol_entry = ttk.Entry(diagnostics_frame, width=10, state="readonly")
hist_vol_entry.grid(row=3, column=1, padx=5, pady=5, sticky=tk.W)
hist_vol_unit_label = ttk.Label(diagnostics_frame, text="%")
hist_vol_unit_label.grid(row=3, column=2, padx=5, pady=5, sticky=tk.W)

# Fractal Volatility Display
fractal_vol_label = ttk.Label(diagnostics_frame, text="Fractal Volatility:")
fractal_vol_label.grid(row=4, column=0, padx=5, pady=5, sticky=tk.E)
fractal_vol_entry = ttk.Entry(diagnostics_frame, width=10, state="readonly")
fractal_vol_entry.grid(row=4, column=1, padx=5, pady=5, sticky=tk.W)
fractal_vol_unit_label = ttk.Label(diagnostics_frame, text="%")
fractal_vol_unit_label.grid(row=4, column=2, padx=5, pady=5, sticky=tk.W)

# Delta Results
results_frame = ttk.LabelFrame(frame, text="Delta Results")
results_frame.grid(row=5, column=0, columnspan=3, padx=5, pady=5, sticky=(tk.W, tk.E))
results_frame.columnconfigure(0, minsize=190)
results_frame.columnconfigure(1, minsize=90)
results_frame.columnconfigure(2, minsize=110)

# Standard Delta Display
standard_delta_label = ttk.Label(results_frame, text="Standard Delta:")
standard_delta_label.grid(row=0, column=0, padx=5, pady=5, sticky=tk.E)
standard_delta_entry = ttk.Entry(results_frame, width=10, state="readonly")
standard_delta_entry.grid(row=0, column=1, padx=5, pady=5, sticky=tk.W)

# Fractal Delta Display
fractal_delta_label = ttk.Label(results_frame, text="Fractal Delta:")
fractal_delta_label.grid(row=1, column=0, padx=5, pady=5, sticky=tk.E)
fractal_delta_entry = ttk.Entry(results_frame, width=10, state="readonly")
fractal_delta_entry.grid(row=1, column=1, padx=5, pady=5, sticky=tk.W)

# Fractal Impact Display
fractal_impact_label = ttk.Label(results_frame, text="Fractal Impact:")
fractal_impact_label.grid(row=2, column=0, padx=5, pady=5, sticky=tk.E)
fractal_impact_entry = ttk.Entry(results_frame, width=10, state="readonly")
fractal_impact_entry.grid(row=2, column=1, padx=5, pady=5, sticky=tk.W)

# Error Message Label
error_label = ttk.Label(frame, text="", foreground="red")
error_label.grid(row=6, column=0, columnspan=3, padx=5, pady=5)

# Plotting Buttons
button_frame = ttk.Frame(frame)
button_frame.grid(row=7, column=0, columnspan=3, padx=5, pady=8, sticky=(tk.W, tk.E))
button_frame.columnconfigure(0, weight=1)
button_frame.columnconfigure(1, weight=1)
button_frame.columnconfigure(2, weight=1)
calculate_btn = ttk.Button(button_frame, text="Calculate Data", command=calculate_data_action)
calculate_btn.grid(row=0, column=0, padx=5, pady=5)
fetch_plot_btn = ttk.Button(button_frame, text="Plot 2D", command=fetch_and_plot)
fetch_plot_btn.grid(row=0, column=1, padx=5, pady=5)
plot_3d_btn = ttk.Button(button_frame, text="Plot 3D", command=plot_3d_deltas)
plot_3d_btn.grid(row=0, column=2, padx=5, pady=5)

# Let focused buttons run when the user presses Enter after tabbing to them.
for button in (fetch_price_btn, calculate_btn, fetch_plot_btn, plot_3d_btn):
    button.bind("<Return>", lambda event, selected_button=button: selected_button.invoke())

# Start the Tkinter event loop.
root.mainloop()
