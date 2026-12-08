# Please see file 'temperature_featuring.py' for more context

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from clean_data_loading import df

df['datetime'] = pd.to_datetime(df['date'] + ' ' + df['time'])
df = df.set_index('datetime')


print(df["wind_speed_mps"].head(20))

# 2-hour rolling max gusts
df['wind_max_gust_2h'] = df['wind_speed_mps'].rolling('2h', min_periods=1).max()
# 2-hour rolling average wind speed
df['wind_avg_2h'] = df['wind_speed_mps'].rolling('2h', min_periods=1).mean()

# 1-day rolling max gusts
df['wind_max_gust_1d'] = df['wind_speed_mps'].rolling(window=96, min_periods=1).max()
# 1-day rolling average wind speed
df['wind_avg_1d'] = df['wind_speed_mps'].rolling(window=96, min_periods=1).mean()

print(df.head(30))

df.to_csv("/Users/amber/PycharmProjects/Grade9CYSF+TKS_Replicate_CNN-LSTM+MODEL/Data/Processed/clean_bridge_dataset_V1.csv", index= False)
print(df.head())