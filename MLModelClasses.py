import numpy as np

x = np.array([1, 2, 3, 4, 5])
y = np.array([5, 7, 9, 11, 13])      # y = 2x + 3

class LinearRegression:
    def __init__(self):
        self.w=0
        self.b=0
        pass

    def predict(self, x):
        return self.w * x + self.b


    def fit(self, x, y, Lr=0.05, epochs=2000):
        for i in range(epochs):
            error = self.predict(x) - y
            dw=np.mean(error * x)
            db=np.mean(error)
            self.w -= Lr * dw
            self.b -= Lr * db
            if i % 100 == 0:
                print(self.w,self.b)
            pass

model = LinearRegression()
model.fit(x, y)
print("W =", model.w, "B =", model.b)
print("x = 6 gives", model.predict(6))
