import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("/Users/amber/PycharmProjects/Grade9CYSF+TKS_Replicate_CNN-LSTM+MODEL/Data/Processed/clean_bridge_dataset_V1.csv")

print(df.info())
print()
print(df.columns)