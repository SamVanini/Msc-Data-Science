from IPython.display import display
import pandas as pd
import numpy as np

import warnings
warnings.filterwarnings("ignore")

# Seed for reproducible results
np.random.seed(42)

# Exercise 1
df_index = pd.date_range('2010-01-01', periods=300, freq="W")

data_ts_1 = 50 * np.random.normal(2, 5, len(df_index))
data_ts_3 = np.random.randint(0, 300, len(df_index))
data_ts_2 = data_ts_1 + data_ts_1[data_ts_3]

df = pd.DataFrame({"Time Series 1": data_ts_1, "Time Series 2": data_ts_2, "Time Series 3": data_ts_3}, index=df_index)

display(df)

df['Time Series 1'].plot()
print(sum(df["Time Series 2"] < 0))
display(df[df["Time Series 2"] < 0]["Time Series 2"])

# Exercise 2

time= pd.date_range('2021-05-01', periods=730, freq="D")
linear_trend = np.linspace(0, 100, len(time))
day_index = np.arange(0, 730, step=1)
seasonal_pattern = 10 * np.sin(2 * np.pi * (day_index / 30))
noise = np.random.normal(0, 3, len(time))

ts = linear_trend + seasonal_pattern + noise

ts_anomaly = ts.copy()
rand_vals = np.random.randint(0, len(time), 10)
for i in rand_vals:
    new_val = np.random.randint(2, 5, 1)
    ts_anomaly[i] *= new_val 

df_2 = pd.DataFrame({"Signal": ts, "Monthly time period conv": time.to_period(freq="M"), "Signal with anomalies": ts_anomaly}, index=time)
display(df_2)

df_2["Signal"].plot(color="red")
df_2["Signal with anomalies"].plot(color="blue")