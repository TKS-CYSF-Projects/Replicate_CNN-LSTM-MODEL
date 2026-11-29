import matplotlib.pyplot as plt
import seaborn as sns
from data_cleaning import dataloading as dl

corr = dl.df.corr(numeric_only = True)
plt.figure(figsize = (12,8))

# Create the heatmap
sns.heatmap(corr,annot=True, fmt=".2f", cmap="coolwarm", cbar=True)

plt.title("Correlation Metrix")
plt.show() #shows the final diagram(s)