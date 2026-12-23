import pandas as pd

df = pd.read_csv("/Users/amber/PycharmProjects/Grade9CYSF+TKS_Replicate_CNN-LSTM+MODEL/Data/Processed/clean_bridge_dataset_V2.csv")

print("Dataset shape:", df.shape)
print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

print("\nData types:")
print(df.dtypes)

print("Damage classes:")
print(df["damage_class"].value_counts())

print("\nStructural conditions:")
print(df["structural_condition"].value_counts())