import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from clean_data_loading import df


vibration_cols = ["acceleration_x" , "acceleration_y", "acceleration_z"]
## These values are currently individual values that do not offer any meaningful benifits
### Because of that, we will combine them to represent a total vibration

#RMS
df['vibration_rms'] = np.sqrt(df['acceleration_x']**2 + df['acceleration_y']**2 + df['acceleration_z']**2)
## Gives us the magnitude of the total vibration vector


df['vibration_peak'] = df[vibration_cols].abs().max(axis=1)
## This measures the single biggest jolt (the maximum outcast value)

df.to_csv("/Users/amber/PycharmProjects/Grade9CYSF+TKS_Replicate_CNN-LSTM+MODEL/Data/Processed/clean_bridge_dataset_V1.csv", index= False)
print(df.head())