import matplotlib.pyplot as plt

xs = [1, 2, 3, 4, 5, 6, 7, 8]
ys = [2.9, 3.4, 4.9, 4.7, 6.2, 6.9, 7.3, 8.6]
w, b = 0.0, 0.0  
lr = 0.01        

for epoch in range(2001):
    dw, db = 0.0, 0.0
    mse = 0.0

    for x, y in zip(xs, ys):
      
        pred = w * x + b

        err = pred - y
        mse += (err ** 2) / len(xs)

        
        dw += 2 * err * x / len(xs)
        db += 2 * err / len(xs)

    w -= lr * dw
    b -= lr * db

    if epoch % 100 == 0:
        print(f"epoch {epoch:4d} | mse: {mse:.4f} | w: {w:.4f} | b: {b:.4f}")

plt.scatter(xs, ys, color='blue', label='Data points')
x_line = [0, 9]
plt.plot(x_line, [w * x + b for x in x_line], color='red', label='Fitted line')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Linear Regression using Gradient Descent')
plt.grid()
plt.legend()
plt.savefig("results/fit_plot.png", dpi=200, bbox_inches="tight")
plt.show()