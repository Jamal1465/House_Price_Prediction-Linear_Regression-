import pandas as pd
import numpy as np
import matplotlib.pyplot as plt



data=pd.read_csv("AmesHousing.csv")
# print(data.head()
print(data.shape)
print(data.isnull().sum())