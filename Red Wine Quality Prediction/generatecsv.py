import pandas as pd
import numpy as np

# Set a seed for reproducibility
np.random.seed(42)

# Define the number of rows
num_rows = 10000

# Define meaningful feature names for red wine properties
features = {
    "Fixed_Acidity": np.random.uniform(4, 15, num_rows),  # Typical range for fixed acidity
    "Volatile_Acidity": np.random.uniform(0, 1.5, num_rows),  # Typical range for volatile acidity
    "Citric_Acid": np.random.uniform(0, 1, num_rows),  # Citric acid content
    "Residual_Sugar": np.random.uniform(0.1, 15, num_rows),  # Residual sugar content
    "Chlorides": np.random.uniform(0.01, 0.1, num_rows),  # Chloride levels
    "Free_Sulfur_Dioxide": np.random.uniform(1, 75, num_rows),  # Free SO2 levels
    "Total_Sulfur_Dioxide": np.random.uniform(6, 300, num_rows),  # Total SO2 levels
    "Density": np.random.uniform(0.990, 1.005, num_rows),  # Density of wine
    "pH": np.random.uniform(2.8, 4, num_rows),  # pH levels
    "Sulphates": np.random.uniform(0.3, 2, num_rows),  # Sulphate levels
    "Alcohol": np.random.uniform(8, 15, num_rows),  # Alcohol percentage
}

# Generate a target column for wine quality (1 to 10)
features["Wine_Quality"] = np.random.randint(1, 11, num_rows)

# Create a DataFrame
wine_quality_data = pd.DataFrame(features)

# Save the dataset to a CSV file
file_name = "red_wine_quality.csv"
wine_quality_data.to_csv(file_name, index=False)

print(f"Dataset generated and saved as '{file_name}'")
