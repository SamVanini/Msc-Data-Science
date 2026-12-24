import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
import scipy.special as special
import seaborn as sb
import warnings
warnings.filterwarnings("ignore")

from IPython.display import display
from scipy import stats
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.seasonal import STL

plt.style.use('seaborn-v0_8')

## Exercise 1 - COVID-19 in U.S.

# In this exercise, we are going to examining data associated with COVID-19 in U.S. (source: https://github.com/nytimes/covid-19-data) to verify whether seasonal variations are present.
# In particular, after having loaded the data the steps to be applied are as follows:
path = os.path.join("sample_data", "US_covid19.csv")
df = pd.read_csv(path, parse_dates=["date"], index_col=["date"])
df: pd.DataFrame = df.asfreq("1D")

# 1) create a new column containing the number of new cases, given by the simple daily differences (e.g, today - yesterday);
df["cases_delta"] = df.cases.diff()

# 2) extract the new cases for the period 01/04/2020 - 31/05/2021 and plot these data.
# This restricted range will represent our new variable of interest;
new_cases = df.loc['2020-04-01' : '2021-05-31']["cases_delta"]
fig, ax = plt.subplots(figsize=(15, 5))
plt.plot(new_cases)
ax.set_title("New Cases in the U.S.", fontweight="bold")

# 3) construct the log-transformed variable and plot the data;
new_cases_log = np.log(new_cases)

fig, ax = plt.subplots(figsize=(15, 5))
plt.plot(new_cases_log)
ax.set_title("New Cases in the U.S.", fontweight="bold")

# 4) perform a classical decomposition on the log-trasformed variable (which model, additive or multiplicative?), 
# visualise the results, extract the trend and seasonal components. 
# Calculate the seasonally-adjusted data (i.e., seasonal component is removed from the data)
decomposition = seasonal_decompose(new_cases_log, model='additive')

decomposition.plot()

dec_trend = decomposition.trend
dec_seasonal = decomposition.seasonal

seasonally_adjusted = new_cases_log - dec_seasonal

# 5) visualise in a single plot (overlaid) the log-transformed new cases, the trend component and the seasonally-adjusted data;

# 5. Visualize the log-transformed new cases, trend component and seasonally-adjusted data
fig, ax = plt.subplots(figsize=(15, 5))

plt.plot(new_cases_log)
plt.plot(dec_trend)
plt.plot(seasonally_adjusted)
ax.set_title('Classical decomposition: trend and seasonally adjusted data', fontweight='bold')
ax.legend(['Log New Cases','Trend','Seasonally adjusted'])

# 6) perform STL decomposition, visualise the results, extract the trend and seasonal components. Calculate the seasonally-adjusted data;
stl = STL(new_cases_log, robust=True)

stl_fit = stl.fit()
stl_fit.plot()

stl_trend = stl_fit.trend
stl_seasonal = stl_fit.seasonal

stl_seasonally_adjusted = new_cases_log - stl_seasonal

# 7) (Important!) apply the inverse of log transformation to compare the results for the seasonally-adjusted data in the same scale as the original data.
# In particular, visualise in a single plot the new-cases data, the seasonally-adjusted data derived with classical and STL decompositions;

# 7. Apply Exp to reverse the log transformation. Visualise the new-cases data along with the seasonally-adjusted data derived with classical and STL decompositions
fig, ax = plt.subplots(figsize=(15, 5))

plt.plot(new_cases)
plt.plot(np.exp(seasonally_adjusted))
plt.plot(np.exp(stl_seasonally_adjusted))
ax.set_title('Classical vs STL decomposition: seasonally-adjusted data', fontweight='bold')
ax.legend(['New Cases','Classical','STL'])

# 8) calculate the correlation between the two seasonally-adjusted time series.
c,p = stats.pearsonr(seasonally_adjusted, stl_seasonally_adjusted)
print('Correlation is', c)
print('P-value is', p)

##**Exercise 2 - Canadian Gas production**
# This exercise uses `canadian_gas `data (dataset from R), related to monthly Canadian gas production in billions of cubic metres,
# January 1960 – February 2005. Starting from the csv file with this name, the following steps have to be implemented:

# 1a. Load the data, make any necessary conversion to set the data in the correct form. Additionally, save the year/month information in two separate columns
path = os.path.join("sample_data", "canadian_gas.csv")
df = pd.read_csv(path, sep=",", parse_dates={"Date": ["Month"]})
df["Year"] = df.Date.dt.year
df["Month"] = df.Date.dt.month
df = df.set_index("Date")
df = df.asfreq("MS")

# 1b. Plot the data to verify their patterns over time
plt.figure(1)
plt.plot(df.Volume) 
plt.xlabel('Months')
plt.ylabel('Volumes Values')
plt.title('Time series for Canadian Gas 1960-2005')

# 2a. Apply a Box-Cox transformation, with default lambda value, and then apply the STL decomposition. Save the optimal lambda value
volume_box_cox, opt_lambda = stats.boxcox(df.Volume)

stl = STL(df.Volume, robust=True)
stl_fit = stl.fit()

# 2b. Visualize the STL output
stl_fit.plot()

# 2c. Save the output of STL decomposition (residual, seasonal, trend components) in a DataFrame
stl_df = pd.DataFrame({
    "residual": stl_fit.resid,
    "trend": stl_fit.trend,
    "seasonal": stl_fit.seasonal
})

# 3. Calculate and visualize in a figure the detrended series
volume_detrended = df.Volume - stl_df.trend

plt.figure(2)
plt.plot(volume_detrended)
plt.xlabel('Months')
plt.ylabel('Detrended Series (Box-Cox)')

# 4. Select  the first ten years (1960-1969). For this year range, visualize the Box-Cox transformed 'Volume' time series in a seasonal plot: it is similar to a regular time series plot,
# except the x-axis shows the individual “seasons” in which the data were observed (i.e., year in this case).
# In another subplot repeat the same for the 'Seasonal component' from STL
df["Volume_box_cox"] = volume_box_cox
df_reduced = df[(df["Year"] >=1960) & (df["Year"] <= 1969)]

ax = sb.lineplot(data=df_reduced, x='Mo', y='Volume_transf', hue='Ye')
ax.legend(bbox_to_anchor=(1,1), loc ='upper left')

months = df_reduced.index.strftime("%b")
ax.set_xticks(range(1, 13))
ax.set_xticklabels(months[0:12])
ax.set_xlabel('Months')
ax.set_ylabel('Volume Values (Box-Cox)')

# 5. Considering again all the data/years available, derive the seasonally-adjusted series and visualise this together with the original 'Volume' data.
# Hint: at the end, before the visualization, remember to invert the Box-Cox transformation. You can use scipy.special.inv_boxcox()
seas_adj = df.Volume_box_cox - stl_df.seasonal
seas_adj_inv = special.inv_boxcox(seas_adj, opt_lambda)
plt.plot(df.Volume, 'b', label = 'Original data')
plt.plot(seas_adj_inv, 'r', label = 'STL seasonally adjusted')
plt.xlabel('Months')
plt.ylabel('Volume Values')
plt.legend()