from column_analization import inspect_column
import dataloading as dl

for col in dl.df.select_dtypes(include=[float,int]).columns: # select_dtypes lets us choose between what type of data I need
    inspect_column(col, dl.df)

# the boxplot is used to see the outliers; the middle shows the median and of any points exist outside the risk of error, then they are outliers
# the histograph shows the shape of the data; semitrical = good
# the value printed shows numerically the symitry of the data lim=0 gets better

