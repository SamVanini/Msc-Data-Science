from IPython.display import display
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os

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