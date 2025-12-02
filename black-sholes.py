import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf

ticker = "LVMHF"
data = yf.download(ticker, start="2010-01-01", end="2025-01-01")


log_ret = np.log(data["Close"] / data["Close"].shift(1))
log_ret = log_ret.dropna()
