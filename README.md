# PINNs Research Foundations

My first machine learning script: 1D linear regression using gradient descent from scratch in Python, as I start building up toward PINNs research.

## What's Currently Here
- `src/01_linear_regression_gd.py`: Fits a straight line (`y = w*x + b`) to 8 data points using batch gradient descent and manually derived MSE gradients.
- `results/fit_plot.png`: Plot of the data points and fitted line (generated when you run the script).

## How to Run
![Linear regression fit](results/fit_plot.png)
```bash
pip install -r requirements.txt
python src/01_linear_regression_gd.py
