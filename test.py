import numpy as np
import matplotlib.pyplot as plt

np.random.seed(100)

def plot(x,y, y_hat=None):
    plt.plot(x,y,'b.')
    if y_hat is not None:
        plt.plot(x,y_hat,'r*')
    plt.title('Data')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.show()

m = 20 # number of data points
n = 1 #number of features

x = np.random.rand(m,1) #independent variable
y = 2*x + 1 + 0.3*np.random.randn(m,1) # dependent variable
X = np.append(x,np.ones([m,1]), axis = 1)

Y = X.T # transpose of X
Z = np.linalg.inv(np.dot(Y,X))
DX = np.dot(Y,y) #X transpose with y vector

theta = np.dot(Z,DX)
print(theta) #~2,~1 print as data as y has

y_hat = np.dot(X,theta)
plot(x,y,y_hat)
#print(x.shape, y.shape, X.shape)

mse = np.mean((y - y_hat)**2) #mean square error
print(mse)
