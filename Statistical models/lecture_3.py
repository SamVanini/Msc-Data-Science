import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import seaborn as sns
import yfinance as yf

from IPython.display import display
from scipy import stats
from statsmodels.tsa.stattools import acf
from statsmodels.graphics.tsaplots import plot_acf

# Exercise 1 - House Prices
# In this short exercise, we will consider the 'kc_house_data.csv' file containg data on house sale prices for King County (America), for homes sold between May 2014-May 2015. After having loaded the data, summarise the main information about houses sold per year and condition using a pivot table, and fill the NaN values with 0. Visualise these results on an heatmap, with year on x-axis and condition in the y-axis.
# Then, starting from all the data loaded from the csv, retain a subset of the initial columns (5 columns, *bedrooms, sqft_lot, sqft_living, price, and yr_built*). Select only the houses built in 2006, and calculate the Pearson correlation between sqft_living and prices. Is this significant or not?

# 1. Load the data, using parse_dates but default index
path = os.path.join("sample_data", "kc_house_data.csv")
df = pd.read_csv(path, sep=",", parse_dates=["date"])

# 2. Create a pivot table and then a heatmap to visualise the number of houses sold per year and condition. Fill NaN with 0 values
df_pivot = df.pivot_table(index="yr_built", columns=["condition"], values="id", aggfunc="count", fill_value=0)
sns.heatmap(df_pivot.T, cmap='coolwarm', vmin=0, vmax=200)

# 3. Select the required columns (5 columns that are bedrooms, sqft_lot, sqft_living, price, and yr_built) and year of interest (2008)
df_reduced = df[["bedrooms", "sqft_lot", "sqft_living", "price", "yr_built"]]
df_reduced = df_reduced[df_reduced["yr_built"] == 2008]
display(df_reduced)

# 4. Visualize the data (sqft_living vs prices) in a scatter plot and calculate Pearson correlation coefficient (both r-value and p-value)
plt.figure(figsize=(7,4))
plt.scatter(df_reduced.sqft_living, df_reduced.price)
plt.xlabel('sqft_living')
plt.ylabel('price')

PC_val = stats.pearsonr(df_reduced.sqft_living, df_reduced.price)
print('Correlation value is:',PC_val[0])
print('The associated p-value is:',PC_val[1])

# Exercise 2 - Temperature & CO2

# Consider the two csv files named "CO2.csv" and "GLB.Ts+dSST.csv":
# - the CO2.csv file contains the corresponding data from the US National Oceanic and Atmospheric Administration, and *Trend* is the variable we are interested in (note: be careful with the date information, as they are provided separately);
# - the GLB.Ts+dSST.csv file instead includes the global temperature anomalies (combined land-surface air and sea-surface water temperature anomalies - land-ocean temperature index, L-OTI) expressed as deviations from the corresponding 1951-1980 mean 
#   (https://data.giss.nasa.gov/gistemp/).

# After having loaded the data and explored the datasets, convert the data in order to have yearly frequency in both cases (YS, average as aggregator). 
# Perform all the necessary operations to being able to directly compare the two signals and, 
# after having visualised the two time series, calculate and visualise in an appropriate graph the correlation 
# between the yearly time courses of CO2 and global temperature anomalies.

# 1 - Load data
df_path = os.path.join("sample_data", "CO2.csv")
df_1_path = os.path.join("sample_data", "GLB.Ts+dSST.csv")
df = pd.read_csv(df_path, sep=';', parse_dates={"Date": ["Year", "Month", "Day"]}, index_col=["Date"])
df_1 = pd.read_csv(df_1_path, sep=';', parse_dates=['Year'], index_col=['Year'])


# 2 - Data exploration
print("CO2.csv")
print(df.info())
print(df.describe())
print(df.head())
print(df.tail())

print("GLB.Ts+dSST.csv")
print(df_1.info())
print(df_1.describe())
print(df_1.head())
print(df_1.tail())

# 3 - From monthly frequency to yearly (CO2.csv)
df = df.resample('YS').mean()

# 4 - From monthly frequency to yearly (GLB.Ts+dSST.csv)
df_1["Average"] = df_1.mean(axis=1, numeric_only=True)

cols_to_drop = [col for col in df_1.columns if col != "Year" and col != "Average"]
df_1 = df_1.drop(cols_to_drop, axis=1)

# 5 - Series visualization
# The 2 time series have different lengths, pick the same periods
obs_window = df_1.loc['1958-01-01':'2017-01-01',:]
fig, ax = plt.subplots(1,2, figsize=(10,4))

ax[0].plot(obs_window["Average"])
ax[0].set(xlabel='Years', ylabel='Values', title='Temp. Anomalies')

ax[1].plot(df['Trend'])
ax[1].set(xlabel='Years', ylabel='Values', title='CO2')

# 6 - Correlation calculation and plotting
corr, p_val = stats.pearsonr(obs_window.Average, df.Trend)
print('Correlation value is:',corr)

plt.figure()
plt.scatter(obs_window.Average, df.Trend)
plt.xlabel('Temp.Anomalies')
plt.ylabel('CO2')

# Exercise 3 - Brain Activity, Covariance and Correlation

# Consider the Ab_pASL_Yeo_Average.txt file which contains time courses related to brain activity for 100 different regions and 200 time points.
# After having loaded the data (200 rows and 100 columns), perform the following operations:

df_path =  os.path.join("sample_data", "Ab_pASL_Yeo_Average.txt")
df = pd.read_csv(df_path, sep="  ", header=None, names=[f"signal {i + 1}" for i in range(200)])
txt = np.loadtxt('../../data/Ab_pASL_Yeo_Average.txt')
# 1. Visualise in the same figure the signals for regions 4 and 5;
signal_4 = df["signal 4"]
signal_5 = df["signal 5"]

plt.figure(1)
plt.plot(signal_4, label='Signal 4')
plt.plot(signal_5, label='Signal 5')
plt.title('Signal 4 & Signal 5')
plt.legend(frameon=False, loc='lower right', ncol=2)

# 2. Subtract the temporal mean from signal 4 (and the same for signal 5), and plot together in a new figure the demeaned signals;
signal_4_demeaned = signal_4 - signal_4.mean()
signal_5_demeaned = signal_5 - signal_5.mean()

plt.figure(2)
plt.plot(signal_4_demeaned, label='Signal 4 demeaned')
plt.plot(signal_5_demeaned, label='Signal 5')
plt.title('Signal 4 & Signal 5 - Demeaned')

# 3. Calculate the correlation coefficient for each pair of time courses, and then the covariance.
# What is the resulting dimension of these two operations?
corr = np.corrcoef(txt, rowvar=False)
cov = np.cov(txt, rowvar=False)

print(corr.shape) # (100, 100)

# 4. Visualize the two results from step 3 using the most appropriate graph.
plt.figure(3)
fig,axs = plt.subplots(1,2,figsize=(15,5))
sns.heatmap(corr, cmap='jet',vmin=0, vmax=1,ax=axs[0])
sns.heatmap(cov, cmap='jet',vmin=corr.min(), vmax=cov.max(),ax=axs[1])

# In addition, in another graph, visualize the distribution of the correlation values just calculated
plt.figure(4)
sns.violinplot(y = np.reshape(corr,(10000,)),palette='rainbow')

# 5. Calculate the correlation between the correlation coefficient values and the covariance ones.
c, p = stats.pearsonr(np.reshape(corr,(10000,)), np.reshape(cov,(10000,)))
print("Correlation is ", c)
print("P-value is ", p)

# Note: reshaped because corr and cov are 100x100 matrix, the pearsonr requires arrays as input

# (Short) Exercise 4 - Google Stock Price
# After having loaded the Google Stock Prices from beginning 2004 till the end of 2016 with monthly frequency,
# plot the data and the autocorrelation plot with the corresponding values
# (note: consider one year for the number of autocorrelation lags). How does it look like?
# Calculate then the percentage price changes (i.e. a simple return measure), 
# first implementing manually the calculation and then using `.pct_change()`,
# that has to give the same result. What happens to the signal and to the autocorrelation values?

stocks = ['GOOG']
close_prices = yf.download(tickers=stocks, start = '2004-01-01',end='2016-12-31',interval='1mo',progress=False)
data = close_prices.Close if close_prices is not None else pd.Series([])
display(data.head(6))
display('Dimension: ', data.shape)

# Simple time plots
plt.figure(figsize=(10,3))
plt.plot(data, label='Google')
plt.grid(True, color='k', linestyle=':')
plt.title('Google Prices')
plt.xlabel('Date')
plt.legend(frameon=False, loc='lower center')

# Plot ACF and corresponding values
fig, ax = plt.subplots(figsize=(8,4))
plot_acf(data, lags=12,ax=ax)

val = acf(data,nlags=12)
display(val)

# Manual implementation simple returns
data['GOOG_shifted'] = data['GOOG'].shift(1)
data['ret_man'] = (data['GOOG']/data['GOOG_shifted'] - 1)*100

# Automatic implementation returns
data['ret_auto'] = data['GOOG'].pct_change().mul(100)

# ACF and autocorrelation values
data.dropna(inplace=True)

fig, ax = plt.subplots(1,2,figsize=(10,4))
plot_acf(data['ret_man'], lags=12,ax=ax[0])
ax[0].set_xlabel('Lags')

ax[1].plot(data['ret_man'])
plt.title('Simple Returns')
plt.xlabel('Date')