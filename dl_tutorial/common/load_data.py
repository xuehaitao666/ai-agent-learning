import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

def get_data():
    data = pd.read_csv('C:\\Users\\xuehaitao\\Desktop\\ai agent学习\\dl_tutorial\\data\\train.csv')


    X = data.drop('label', axis=1)
    y = data['label']
    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    scaler = MinMaxScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)


    y_train = y_train.values
    y_test = y_test.values

    return x_train, x_test, y_train, y_test