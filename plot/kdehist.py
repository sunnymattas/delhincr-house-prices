import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.ticker import StrMethodFormatter

data = pd.read_csv("../data/Delhi_house_prices.csv")
print(data['price'].dtype)
print(data['price'].isna().sum())
print(data['price'].describe())
x = data.price
fig, ax = plt.subplots(2, 1, figsize=(20, 20), sharex=True,
                       gridspec_kw={'height_ratios': [3, 1]})

sns.histplot(data=data, x='price', bins=50, kde=True, ax=ax[0])
sns.violinplot(x=data['price'], ax=ax[1])

# Format both axes
for axis in ax:
    axis.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))

ax[0].set_title('Histogram + KDE')
ax[1].set_title('Violin plot')

plt.tight_layout()
plt.show()
