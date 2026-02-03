import pandas as pd

import numpy as np 
from sklearn.model_selection import  train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import LinearRegression

X=np.array([2,4,6,8,10]).reshape(-1,1)
Y=np.array([30,50,70,90,110])

X_train,X_test,Y_train,Y_test= train_test_split(X,Y,test_size=0.2,random_state=42)
print("X_value:",X_test)
model=LinearRegression()
model.fit(X_train,Y_train)

y_pred=model.predict(X_test)
mse=mean_squared_error(Y_test,y_pred)
print("MSE:",mse)
print("Prediction:",y_pred)
print(model.coef_)
print(model.intercept_)

