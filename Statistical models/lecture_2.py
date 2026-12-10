from IPython.display import display
import numpy as np
import pandas as pd
import math
import os
import statistics
from scipy import stats

import warnings
warnings.filterwarnings("ignore")

import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme()

plt.style.use('seaborn-v0_8') # print(plt.style.available)

# Exercise 1
# 1. Load the data as required and visualise the DataFrame, including the types for the different columns
path = os.path.join("sample_data", "sample_pivot.xlsx")
df = pd.read_excel(path, parse_dates=["Date"], index_col="Date")
display(df.head())
display(df.dtypes)
df.describe()

# 2. Verify whether NaN values are present in the "Units" column and count how many they are
nan_vals = sum(df["Units"].isna())
print(nan_vals)

# 3. Fill the NaN values in the "Units" column with the median value for that entire column. Visualise the last 7 rows of the filled Dataframe
df["Units"] = df["Units"].fillna(df["Units"].median())
nan_vals_after = sum(df["Units"].isna())
print(nan_vals_after)

df.tail(7)

# 4. Create a pivot table from the filled DataFrame using Units as values, while Type and Region are the variables (keys) for rearranging in the pivot table.
# Use median as aggregating function

# Note: variables have to be considered as the columns of the pivot
df_pivot = pd.pivot_table(df, values='Units', index='Type', columns='Region', aggfunc='median')
display(df_pivot)

# 5. Create another pivot table from the filled DataFrame using again Type and Region as variables to consider (keys), while Sales and Units are the values.
# For the aggregating function, use mean for Sales and sum for Units.
df_pivot = pd.pivot_table(df, values = ['Sales','Units'], index='Type', columns='Region', aggfunc={'Sales': 'mean', 'Units': 'sum'})
display(df_pivot)

# Exercise 2
# 1. Load the data and set the "Date" column to a DatetimeIndex object. Call it temperature_data.
# Visualise the different types of data and the dimension of the dataframe.
temperature_path = os.path.join("sample_data", "global_temperature.csv")
temperature_data = pd.read_csv(path, sep=",", parse_dates=["Date"], index_col="Date")
print(temperature_data.dtypes)
print(temperature_data.shape)

# 2. Type the following command:
plt.plot(temperature_data.Mean[:400])

# What are we looking at?
# We are looking at the first 400 values taken by the column "Mean" of our df
# From 2000 to 2016. They are referring to 2 different data sources, which is
# not correct

# 3. In order to have separate data for each centre, derive a new table (for example a pivot table) with Dates as index and two columns representing each one the
# temperatures for the two centres
df_pivot = temperature_data.pivot_table(index='Date', columns='Source', values='Mean')
display(df_pivot)

# 4. Visualise the temperature data from the two centers in a single figure
fig, ax = plt.subplots(figsize=(4, 4))

ax.plot(df_pivot['GCAG'], color='red',alpha=0.7)
ax.plot(df_pivot['GISTEMP'], color='blue',alpha=0.6)
ax.set(xlabel='Date', ylabel='Temperature', title='Temperature data')

plt.legend(['GCAG','GISTEMP'],loc='upper left')

# 5. Downsample the temperature data with year as frequency, and mean as aggregator. Check the dimensions compared to the original ones.
# Visualise in a single figure the new temperature data for the two centers (yearly frequency)

downsample = df_pivot.resample("Y").agg("mean")
print(downsample.shape)

fig, ax = plt.subplots(figsize=(4, 4))

ax.plot(downsample['GCAG'], color='red',alpha=0.7)
ax.plot(downsample['GISTEMP'], color='blue',alpha=0.6)
ax.set(xlabel='Date', ylabel='Temperature', title='Temperature data')

plt.legend(['GCAG','GISTEMP'],loc='upper left')