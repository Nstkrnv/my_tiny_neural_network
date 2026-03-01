import matplotlib
# For Data loading, Exploraotry Data Analysis, Graphing
import numpy as np    # Numpy for mathematical functions

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt # Matplotlib for visualization tasks

import seaborn as sns # Seaborn for data visualization library based on matplotlib.

import resources

advertising_df = resources.advertising_df

advertising_df.info() # get a concise summary of the dataframe
print(advertising_df.describe()) # Get summary of statistics of the data
print(advertising_df.shape)
print(advertising_df.isnull().sum()) # isnull() method is used to check and manage NULL values in a data frame


## Plot the heatmap so the values are shown
plt.figure(figsize=(10,5))
corr = advertising_df.corr()
sns.heatmap(corr,annot=True,vmin=0,vmax=1,cmap='grey')

#create a correlation matrix
plt.figure(figsize=(10, 5))
sns.heatmap(corr[(corr >= 0.5) | (corr <= -0.7)],
            cmap='viridis', vmax=1.0, vmin=-1.0, linewidths=0.1,
            annot=True, annot_kws={"size": 8}, square=True)
plt.tight_layout()
plt.show()


'''=== Show the linear relationship between features  and sales Thus, it provides that how the scattered
      they are and which features has more impact in prediction of house price. ==='''
plt.figure(figsize=(18, 18))

for i, col in enumerate(advertising_df.columns[0:13]): #iterates over all columns except for price column (last one)
    plt.subplot(5, 5, i+1) # each row three figure
    x = advertising_df[col] #x-axis
    y = advertising_df['sales'] #y-axis
    plt.plot(x, y, 'o')

    # Create regression line
    plt.plot(np.unique(x), np.poly1d(np.polyfit(x, y, 1)) (np.unique(x)), color='red')
    plt.xlabel(col) # x-label
    plt.ylabel('sales') # y-label

plt.show()