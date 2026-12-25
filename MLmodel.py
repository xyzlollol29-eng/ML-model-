#ML Model--->
import numpy as np
x = np.array[1, 2, 3, 4, 5]        
y = np.array[3, 5, 7, 9, 11]

W=0
B=0
Lr=0.02
n=len(x)

for i in range(1000):
   dw=0
   db=0
   for j in range(n):
       error = (W*x[j]+B)-y[j]     #  <---- error
       dw=dw+ error*x[j] #  <-----gradient descent 
       db=db+ error
   W=W-Lr*dw/n   
   B=B-Lr*db/n
print(W," ",B," ")



# for i in range(1000):
#    error = (W*x + B) - y          # predict and compare
#    dw = np.mean(error * x)        # gradients
#    db = np.mean(error)
#    W -= Lr * dw                   # update
#    B -= Lr * db
#    if i % 100 == 0:
#        print(i, np.mean(error**2) / 2)   # check
