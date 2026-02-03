import numpy as np
import pandas as pd

X =np.array([2,4,6,8,10])
Y= np.array([30,50,70,90,110])

# I want to find the coefficient for prediction
# for m = summation(x-xbar)(y-ybar)/summation(x-xbar)^2
xbar=np.mean(X)
ybar=np.mean(Y)
# To find the summation
s=X-xbar
t=Y-ybar
numerator =np.sum(s*t)
print(numerator)
# find the m value
m= numerator/np.sum((s)**2)
print(m)

# To find the value of c
c=ybar-m*xbar
print(c)
# to find the prediction
X=np.array([3,5,7,9])
y_pred=10*X+c
print(y_pred)