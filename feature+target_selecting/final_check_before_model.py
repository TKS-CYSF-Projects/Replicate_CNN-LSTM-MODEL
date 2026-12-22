import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from feature_target_selecting import features

df = pd.read_csv("/Users/amber/PycharmProjects/Grade9CYSF+TKS_Replicate_CNN-LSTM+MODEL/Data/Processed/clean_bridge_dataset_V1.csv")

corr = df[features].corr(numeric_only=True)
plt. figure(figsize = (20,6))
sns.heatmap(corr, annot = True, cmap = "coolwarm")
plt.show()

# this is important to check again for multi-correalinity, when features are so corrilated that the model cannot tell them apart
    # vibration rms and vibraion peak are very corrilated because they are derived from the same dataset
        # some models will work better when one is selected over the other
            # the same can be said for degradation and forcast for the next 30 days

df.to_csv("/Users/amber/PycharmProjects/Grade9CYSF+TKS_Replicate_CNN-LSTM+MODEL/Data/Processed/clean_bridge_dataset_V2.csv")
# This saves a new file, making sure that we are using the most optimal file for the model