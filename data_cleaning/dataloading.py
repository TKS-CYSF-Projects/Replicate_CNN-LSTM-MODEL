import pandas as pd #loading and munipulating the data

df = pd.read_csv("/Users/amber/PycharmProjects/Grade9CYSF+TKS_Replicate_CNN-LSTM+MODEL/bridge_dataset.csv")
print(df.head())
print("\n"*3)
print(df.info())
print("\n"*3)
print(df.describe())
print("\n"*3)
print(df.isnull().sum()) #counts the number of missing values in every column
print("\n"*3)
print(df.shape)
print(df.columns)

#df.info showed that the timestamp value is a string, we need to fix that using the code below
df["timestamp"] = pd.to_datetime(df["timestamp"], format= "%Y-%m-%d %H:%M:%S", errors="coerce")
print(df.info())

#creating date & time columns
df["date"] = df["timestamp"].dt.date
df["time"] = df["timestamp"].dt.time
print("\n", df.head())

# cleaning the data by removing the irrelevant columns
df = df.drop(['bridge_id', 'sensor_id', 'timestamp'], axis=1) #bridge_id and sensor_id is noise for our implementation, we no longer need timestamp as we replaced it. axis = 1 is used to tell pandas to drop the columns not rows
df = df.drop(["Unnamed: 0.1", "Unnamed: 0"], axis = 1)
print(df.info())