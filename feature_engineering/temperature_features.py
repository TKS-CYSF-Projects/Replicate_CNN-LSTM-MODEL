import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from clean_data_loading import df

# A single datapoint like temperature does not help as it cannot show corralation and causation, only existance
## We can enable the use of such connections through time series
### In other words, this is what the LSTM does

df['datetime'] = pd.to_datetime(df['date'] + ' ' + df['time'])

# Set datetime as index (optional, makes rolling easier)
df = df.set_index('datetime')


# This is what the LSTM basically is and uses

# 2-hour rolling average - for short_term context
df['avg_temp_2h'] = df['temperature_c'].rolling('2h', min_periods=1).mean() # gives the average temperature for 2 hours

# 1-day rolling average (96 samples for 15-min data) - for long_term context
df['avg_temp_1d'] = df['temperature_c'].rolling(window=96, min_periods=1).mean() # gives the average temperature for 1 day

#for 2 hours
df["temp_deviation_2h"] = df["temperature_c"] - df["avg_temp_2h"]
#for 24 hours                                                       #gives context on how data compares to the different averages
df["temp_deviation_24h"] = df["temperature_c"] - df["avg_temp_1d"]

print(df.head())

df.to_csv("/Users/amber/PycharmProjects/Grade9CYSF+TKS_Replicate_CNN-LSTM+MODEL/Data/Processed/clean_bridge_dataset_V1.csv", index= False)
print(df.head())