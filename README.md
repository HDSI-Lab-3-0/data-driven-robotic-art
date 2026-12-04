# Data Driven Robotic Art


### 1. Printing your data
```python
import pandas as pd  # Import pandas library

# Load the CSV file into variable named my_data
my_data = pd.read_csv("my_data_choice.csv")
print(my_data.head())
```

### 2. Plotting your data
```python
import matplotlib.pyplot as plt

# Create scatter plot using existing my_data DataFrame
plt.figure(figsize=(8, 6))
plt.scatter(my_data['x'], my_data['y'], color='blue', alpha=0.7)

# Labels and title
plt.xlabel("X values")
plt.ylabel("Y values")
plt.title("Scatter Plot of My Data")
plt.grid(True)

# Show plot
plt.show()
```

### 3. Running Linear Regression
```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Extract x and y values from the DataFrame
X = my_data[['x']].values  # Reshape to 2D array for sklearn
y = my_data['y'].values

# Create and fit the linear regression model
model = LinearRegression()
model.fit(X, y)

# Get the slope (coefficient) and intercept
slope = model.coef_[0]
intercept = model.intercept_

# Print the linear equation
print(f"Linear Regression Equation: y = {slope:.2f}x + {intercept:.2f}")

# Generate predictions for plotting the regression line
x_range = np.linspace(min(X), max(X), 100).reshape(-1, 1)
y_pred = model.predict(x_range)

# Plot the scatter plot
plt.figure(figsize=(8, 6))
plt.scatter(my_data['x'], my_data['y'], color='blue', alpha=0.7, label="Data Points")

# Plot the regression line
plt.plot(x_range, y_pred, color='red', linestyle='--', label="Regression Line")

# Labels and title
plt.xlabel("X values")
plt.ylabel("Y values")
plt.title("Linear Regression Model")
plt.legend()
plt.grid(True)

# Show plot
plt.show()
```
