import seaborn as sns
import matplotlib.pyplot as plt
import dataloading as dl

sns.countplot(x="damage_class", data=dl.df) # counts the occurence of each category in a column and plots as bar chart
plt.title("distrobution of Damage Class")
plt.xlabel("Damage")
plt.ylabel("Count")
plt.show()