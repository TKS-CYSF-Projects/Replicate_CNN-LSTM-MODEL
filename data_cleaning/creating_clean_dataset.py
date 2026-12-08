import os
import dataloading as dl
import pandas as pd
from dataloading import df

#os.makedirs("../Data/Processed", exist_ok=True)
df.to_csv("/Users/amber/PycharmProjects/Grade9CYSF+TKS_Replicate_CNN-LSTM+MODEL/Data/Processed/clean_bridge_dataset_V1.csv", index= False)

features = df.drop(["damage_class", "structural_condition"], axis= 1)
target = df["structural_condition"]

df = features
print(df.info())