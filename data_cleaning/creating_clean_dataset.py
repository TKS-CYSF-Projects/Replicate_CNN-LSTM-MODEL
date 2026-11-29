import os
import dataloading as dl

os.makedirs("../Data/Processed", exist_ok=True)
dl.df.to_csv("/Users/amber/PycharmProjects/Grade9CYSF+TKS_Replicate_CNN-LSTM+MODEL/data_cleaning/Data/Processed/clean_bridge_dataset_V1.csv", index= False)

features = dl.df.drop(["damage_class", "structural_condition"], axis= 1)
target = dl.df["structural_condition"]