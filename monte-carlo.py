import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf

start="2010-01-01"
end = "2025-12-31"
ticker = "LVMHF"
data = yf.download(ticker, start=start, end=end)


log_ret = np.log(data["Close"] / data["Close"].shift(1))
log_ret = log_ret.dropna()

#-------------------------parameters----------------------
#GBM St = S0*exp((mu - 1/2*sigma^2)*dt + sigma*root(dT)*Z), Z belongs to (0,1)
S0 = round(float(data["Close"].iloc[-1].item()),2) #current price
T = 1 #predict for 1 year
steps = 252 #simulation for 252 trade days
N = 10000 #simulaiton number
sigma = float(log_ret.std().item()*np.sqrt(252)) #annulized volatility
mu = float(log_ret.mean().item()*252) #annulized average return
dt = T/steps

#-----------------------initialization----------------------
S = np.zeros((steps+1, N)) #initialization of a matrix begins from S0, every row is a timestep, every ling is a route
S[0, :] = S0

#-----------------------simulation--------------------------
for t in range(steps):
    Z = np.random.randn(N)
    S[t+1, :] = S[t, :]*np.exp((mu - 0.5*sigma**2)*dt + sigma*np.sqrt(dt)*Z)

#------------------------statistics-------------------------
St = S[-1, :]
mean = round(np.mean(St, axis=0),2)
median = round(np.median(St, axis=0),2)
print(f"Current price at {end}:", S0)
print("Average price in one year:", round(St.mean(),2))
print("Price rise possibility:", np.mean(St > S0))
print("Mean: ", mean)
print("Median: ", median)

#--------------------------plotting--------------------------
# paths
plt.figure(figsize=(12,6))
for i in range(N):
    plt.plot(S[:, i], alpha=1, linewidth=1)
# upper_interval = np.zeros(N)
# downer_interval = np.zeros(N)
# # interval
# t_grid = np.linspace(0, T, steps+1)  # timestep of steps+1 from 0 to 1 year
#
# # log-price mean and standard deviation
# log_mean = np.log(S0) + (mu - 0.5 * sigma**2) * t_grid
# log_std = sigma * np.sqrt(t_grid)
#
# # 95% interval = mean ± 1.96*std
# upper_interval = np.exp(log_mean + 1.96 * log_std)
# lower_interval = np.exp(log_mean - 1.96 * log_std)
#
# plt.plot(upper_interval, "k-", linewidth=3, label='95% Upper Interval')
# plt.plot(lower_interval, "k-", linewidth=3, label='95% Lower Interval')

plt.xlabel('Trading Days')
plt.ylabel('Stock Price (€)')
plt.title(f'{ticker} Monte Carlo Simulation - {N} Paths over {T} Year')
plt.grid(True, alpha=0.3)
plt.show()
# distribution
plt.figure(figsize=(10,5))
plt.hist(St, bins=50, alpha=0.6, color='blue')

plt.xlabel("Stock Price at T")
plt.ylabel("Frequency")
plt.title("Distribution of Final Stock Price (Monte Carlo)")
plt.grid(True, alpha=0.3)
plt.show()








