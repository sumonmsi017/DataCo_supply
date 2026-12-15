# All extracted code cells from DataCo_SMART_SUPPLY_CHAIN.ipynb
# Total code cells: 37

# ==========================================
# Code Cell 1
# ==========================================
readme_content = """# DataCo Supply Chain Analysis & Predictive Modeling

This repository features a comprehensive, end-to-end data science and machine learning pipeline applied to the **DataCo Supply Chain Dataset**. The project analyzes supply chain logistics, operations, and efficiency, specifically building models to predict **Late Delivery Risks** and estimate **Sales Volumes**.

## Table of Contents
- [Project Overview](#project-overview)
- [Dataset Description](#dataset-description)
- [Key Features & Analysis](#key-features--analysis)
- [Data Preprocessing & Cleaning](#data-preprocessing--cleaning)
- [Feature Engineering](#feature-engineering)
- [Machine Learning Pipelines](#machine-learning-pipelines)
  - [Classification: Late Delivery Risk](#classification-late-delivery-risk)
  - [Regression: Sales Forecasting](#regression-sales-forecasting)
- [Results & Performance Summary](#results--performance-summary)
- [How to Run the Project](#how-to-run-the-project)

---

## Project Overview
Supply chain disruptions and delays lead to severe financial penalties and degraded customer satisfaction. This project addresses these challenges by:
1. Performing exploratory data analysis (EDA) to understand purchasing patterns, popular product categories, and logistical delivery states.
2. Conducting rigorous statistical hypothesis testing to evaluate operational factors (e.g., late-delivery risk and its association with profit margins).
3. Engineering critical temporal and customer-centric indicators.
4. Deploying high-performing machine learning classifiers (XGBoost, LightGBM, Random Forest) to predict delivery delays before they occur.
5. Implementing a regression baseline to forecast customer transaction sales.

---

## Dataset Description
The dataset used is the **DataCo Supply Chain Dataset**, which contains transaction details, shipping information, order statuses, product categories, and customer locations.
* **Total Records:** 180,519 rows
* **Features analyzed include:** `Days for shipping (real)`, `Days for shipment (scheduled)`, `Benefit per order`, `Sales`, `Late_delivery_risk`, `Category Name`, `Customer Segment`, and `Shipping Mode`.

---

## Data Preprocessing & Cleaning
* **Null Value Handling:** Analyzed columns with extreme missingness; removed entirely missing columns like `Product Description` and sparsely filled columns such as `Order Zipcode`.
* **Critical Records Filtering:** Pruned rows with critical missing items in crucial fields like `Product Name` and `Shipping Mode`.
* **Temporal Formatting:** Standardized date features (`order date (DateOrders)` and `shipping date (DateOrders)`) to explicit `datetime64[ns]` schemas.

---

## Feature Engineering
Ten predictive, domain-specific features were constructed from the raw dataset:
1. **Shipping Delay Days:** Absolute divergence between scheduled and actual delivery timelines.
2. **Temporal Splitting:** Extracted Year, Month, and Day of Week from transaction timelines.
3. **Profit Margin %:** Relative profit metrics normalized against overall sales numbers.
4. **Is Late (Binary):** A binary indicator of late deliveries.
5. **Discount Percentage:** Calculated proportional discount values per item price.
6. **Customer Purchase Frequency & Lifetime Spend:** Quantified historical engagement behaviors per client.
7. **Product Popularity Score:** Popularity rating based on historical order volumes.

---

## Machine Learning Pipelines

### Classification: Late Delivery Risk
Predicts whether an order will be delayed (`Late_delivery_risk` = 1).
* **Algorithms compared:** Baseline Logistic Regression, Standardized Logistic Regression, Decision Tree, Random Forest, XGBoost, and LightGBM.
* **Performance:** The gradient-boosted models (XGBoost & LightGBM) achieved an exceptional **97.50% overall accuracy** and F1-score.

### Regression: Sales Forecasting
Models order transaction values using key operational determinants.
* **Framework:** Baseline Linear Regression.
* **Evaluation metrics:** Established baseline Mean Absolute Error (MAE) and R-squared metric of **60.95%**.

---

## Results & Performance Summary

| Model | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression (Baseline)** | 93.92 | 94.11 | 93.92 | 93.89 |
| **Logistic Regression (Scaled)** | 97.49 | 97.60 | 97.49 | 97.48 |
| **Decision Tree** | 97.48 | 97.56 | 97.48 | 97.47 |
| **Random Forest** | 97.49 | 97.60 | 97.49 | 97.48 |
| **LightGBM** | 97.49 | 97.60 | 97.49 | 97.48 |
| **XGBoost (Fine-tuned)** | **97.50** | **97.60** | **97.50** | **97.48** |

---

## How to Run the Project

### Requirements
Verify you have the following Python libraries installed:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn xgboost lightgbm scipy
```

### Execution
1. Clone this repository:
   ```bash
   git clone https://github.com/your-username/your-repo-name.git
   ```
2. Run the Jupyter Notebook step-by-step or run the python script directly to download the dataset, execute data processing, train models, and view the final visual performance dashboards.

---

*Developed as part of an advanced portfolio project in supply chain operations and business analytics.*
"""

with open('README.md', 'w', encoding='utf-8') as f:
    f.write(readme_content)

print("README.md file created successfully in the workspace!")


# ==========================================
# Code Cell 2
# ==========================================
#@title GitHub Complete Deployment Cell (Fixed with .gitignore to support GDrive)
import os

USERNAME = "sumonmsi017"
TOKEN = "YOUR_GITHUB_TOKEN"
REPO_NAME = "DataCo_supply"
EMAIL = "sumonmsi017@gmail.com"

# Writing .gitignore to ignore drive links, cache, and large dataset if needed
gitignore_content = """
drive/
sample_data/
.config/
"""
with open('.gitignore', 'w') as f:
    f.write(gitignore_content)
print(".gitignore file created successfully!")

!git config --global user.name "{USERNAME}"
!git config --global user.email "{EMAIL}"

if not os.path.exists('.git'):
    !git init
    print("New Git repository initialized.")

print("Adding all project files to stage...")
!git add .gitignore README.md
# Adding all workspace analytics files safely now
!git add .

print("Committing files...")
!git commit -m "Update clean supply chain analytics code and pipeline" 2>/dev/null || echo "No new changes to commit"

!git branch -M main

remote_url = f"https://{USERNAME}:{TOKEN}@github.com/{USERNAME}/{REPO_NAME}.git"
!git remote remove origin 2>/dev/null || true
!git remote add origin {remote_url}

print("Pushing all files to branch 'main'...")
try:
    !git push -f -u origin main
    print("Success: Your project has been successfully uploaded to GitHub!")
except Exception as e:
    print(f"Error: Push failed. Check your token scopes.")


# ==========================================
# Code Cell 3
# ==========================================
# Step 1.1: System Environment & Requirements Verification
libs = ['pandas', 'numpy', 'sklearn', 'matplotlib', 'seaborn', 'scipy', 'statsmodels']
for lib in libs:
    try:
        imported = __import__(lib)
        version = getattr(imported, '__version__', 'Installed')
        print(f"{lib:<12} : {version}")
    except ImportError:
        print(f"{lib:<12} : Not Installed")


# ==========================================
# Code Cell 4
# ==========================================
# Step 1.2: Check DataFrame Availability in Local Runtime Memory
try:
    print(f"df_cleaned is active! Shape: {df_cleaned.shape[0]} rows, {df_cleaned.shape[1]} columns")
    display(df_cleaned.head(3))
except NameError:
    print("DataFrame not found in memory. Please run previous cells or restart runtime.")


# ==========================================
# Code Cell 5
# ==========================================
import os
import pandas as pd

dataset_url = 'https://raw.githubusercontent.com/sharmasaurabh68/DataCo-Supply-Chain-Analysis/main/DataCoSupplyChainDataset.csv'
local_path = 'DataCoSupplyChainDataset.csv'

if not os.path.exists(local_path):
    print("Downloading dataset, please wait...")
    import urllib.request
    try:
        urllib.request.urlretrieve(dataset_url, local_path)
        print("Dataset downloaded successfully!")
    except Exception as e:
        print(f"Download failed: {e}")
else:
    print("Dataset already downloaded locally!")

try:
    df_supply_chain = pd.read_csv(local_path, encoding='latin1')
    print(f"Dataset loaded successfully! Shape: {df_supply_chain.shape}")
except Exception as e:
    print(f"Failed to load dataset: {e}")


# ==========================================
# Code Cell 6
# ==========================================
# Step 1.3: Locally Cached Dataset Verification
import os

file_path = 'DataCoSupplyChainDataset.csv'
if os.path.exists(file_path):
    file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
    print("File found successfully!")
    print(f"File Name: {file_path}")
    print(f"File Size: {file_size_mb:.2f} MB")
else:
    print("File not found in the directory. Please run the download cell first.")


# ==========================================
# Code Cell 7
# ==========================================
# Step 1.4: Workspace File Directory Inspection
import os

print("--- Directory File List ---")
files = os.listdir('.')
for file in files:
    if os.path.isfile(file):
        size_mb = os.path.getsize(file) / (1024 * 1024)
        print(f"Ὄ4 {file:<30} | Size: {size_mb:.2f} MB")
    else:
        print(f"Ὄ1 {file}")


# ==========================================
# Code Cell 8
# ==========================================
# Step 1.5: Deprecated Raw Source Download Attempt (Backup)
import urllib.request
import os

dataset_url = 'https://raw.githubusercontent.com/sharmasaurabh68/DataCo-Supply-Chain-Analysis/main/DataCoSupplyChainDataset.csv'
local_path = 'DataCoSupplyChainDataset.csv'

try:
    print("Initiating download, please wait...")
    urllib.request.urlretrieve(dataset_url, local_path)
    file_size = os.path.getsize(local_path) / (1024 * 1024)
    print(f"Download successful! File Name: '{local_path}' (Size: {file_size:.2f} MB)")
except Exception as e:
    print(f"Download failed: {e}")


# ==========================================
# Code Cell 9
# ==========================================
# Step 1.6: Corrected Dataset Download Stream with User-Agent Headers
import urllib.request
import os

dataset_url = 'https://raw.githubusercontent.com/sharmasaurabh68/DataCo-Supply-Chain-Analysis/refs/heads/main/DataCoSupplyChainDataset.csv'
local_path = 'DataCoSupplyChainDataset.csv'

try:
    print("Downloading from correct source, please wait...")
    opener = urllib.request.build_opener()
    opener.addheaders = [('User-agent', 'Mozilla/5.0')]
    urllib.request.install_opener(opener)

    urllib.request.urlretrieve(dataset_url, local_path)
    file_size = os.path.getsize(local_path) / (1024 * 1024)
    print(f"Download successful! File Name: '{local_path}' (Size: {file_size:.2f} MB)")
except Exception as e:
    print(f"Download failed: {e}")


# ==========================================
# Code Cell 10
# ==========================================
# Step 1.7: Preliminary Dataset Structure Inspection
# 1. Dataset Shape (Rows & Columns)
print("Dataset Shape (Rows, Columns):", df_supply_chain.shape)

# 2. General Information & Schema
print("\n--- General Dataset Info ---")
df_supply_chain.info()

# 3. Display First 5 Rows
print("\n--- First 5 Rows (Head) ---")
display(df_supply_chain.head())

# 4. Descriptive Statistics
print("\n--- Descriptive Statistics (Describe) ---")
display(df_supply_chain.describe())

# 5. Missing Values (Top 10 columns)
print("\n--- Missing Values Summary (Top 10 Columns) ---")
display(df_supply_chain.isnull().sum().sort_values(ascending=False).head(10))

# 6. Duplicate Rows Check
print("\nDuplicate rows count:", df_supply_chain.duplicated().sum())


# ==========================================
# Code Cell 11
# ==========================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

try:
    df_supply_chain.head(1)
except NameError:
    print("Loading df_supply_chain from local CSV...")
    df_supply_chain = pd.read_csv('DataCoSupplyChainDataset.csv', encoding='latin1')

# 1. Missing values analysis and percentages
missing_count = df_supply_chain.isnull().sum()
missing_percent = (df_supply_chain.isnull().sum() / len(df_supply_chain)) * 100

missing_df = pd.DataFrame({
    'Missing Values': missing_count,
    'Percentage (%)': missing_percent
}).sort_values(by='Missing Values', ascending=False)

print("--- Missing Values Report (Top Columns) ---")
display(missing_df[missing_df['Missing Values'] > 0])

# 2. Duplicate records check
duplicates = df_supply_chain.duplicated().sum()
print(f"\n--- Duplicate Rows ---\nTotal duplicate rows: {duplicates} ({(duplicates/len(df_supply_chain))*100:.2f}%)")

# 3. Check for datetime format inconsistencies
date_cols = [col for col in df_supply_chain.columns if 'date' in col.lower() or 'time' in col.lower()]
print("\n--- Datetime Columns Current Data Type ---")
for col in date_cols:
    print(f"{col}: {df_supply_chain[col].dtype}")


# ==========================================
# Code Cell 12
# ==========================================
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

try:
    df_supply_chain.head(1)
except NameError:
    df_supply_chain = pd.read_csv('DataCoSupplyChainDataset.csv', encoding='latin1')

try:
    missing_df.head(1)
except NameError:
    missing_count = df_supply_chain.isnull().sum()
    missing_percent = (df_supply_chain.isnull().sum() / len(df_supply_chain)) * 100
    missing_df = pd.DataFrame({
        'Missing Values': missing_count,
        'Percentage (%)': missing_percent
    }).sort_values(by='Missing Values', ascending=False)

# Create subplots
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# 1. Missing Values Barplot
active_missing = missing_df[missing_df['Missing Values'] > 0]
if not active_missing.empty:
    sns.barplot(x=active_missing['Percentage (%)'], y=active_missing.index, ax=axes[0], color='orange')
    axes[0].set_title('Percentage of Missing Values per Column')
    axes[0].set_xlabel('Percentage (%)')
else:
    axes[0].text(0.5, 0.5, 'No Missing Values Found', dict(size=15), ha='center')
    axes[0].set_title('Missing Values Chart')

# 2. Boxplot for Sales & Profit Outliers
sns.boxplot(data=df_supply_chain[['Sales', 'Benefit per order']], ax=axes[1], color='skyblue')
axes[1].set_title('Outlier Detection (Sales & Profit)')
axes[1].set_ylabel('Value')

plt.tight_layout()
plt.show()


# ==========================================
# Code Cell 13
# ==========================================
# Create a copy of the raw dataset
df_cleaned = df_supply_chain.copy()

# Step 1: Drop columns with > 80% missing values
cols_to_drop = ['Product Description', 'Order Zipcode']
df_cleaned = df_cleaned.drop(columns=cols_to_drop)
print(f"1. Dropped columns: {cols_to_drop}")

# Step 2: Drop rows with missing values in critical columns
small_missing_cols = ['Product Name', 'Product Price', 'Product Status', 'shipping date (DateOrders)', 'Shipping Mode']
df_cleaned = df_cleaned.dropna(subset=small_missing_cols)
print(f"2. Removed rows with missing values in critical columns.")

# Step 3: Convert date columns to datetime format
df_cleaned['order date (DateOrders)'] = pd.to_datetime(df_cleaned['order date (DateOrders)'])
df_cleaned['shipping date (DateOrders)'] = pd.to_datetime(df_cleaned['shipping date (DateOrders)'])
print(f"3. Converted date columns to datetime format.\n")

# Verification of the cleaning process
print("--- Post-Cleaning Dataset Summary ---")
print("New dataset shape (Rows, Columns):", df_cleaned.shape)
print("Remaining missing values:", df_cleaned.isnull().sum().sum())
print("Updated date column types:")
print("order date:", df_cleaned['order date (DateOrders)'].dtype)
print("shipping date:", df_cleaned['shipping date (DateOrders)'].dtype)


# ==========================================
# Code Cell 14
# ==========================================
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

try:
    df_cleaned.head(1)
except NameError:
    try:
        df_supply_chain.head(1)
    except NameError:
        df_supply_chain = pd.read_csv('DataCoSupplyChainDataset.csv', encoding='latin1')
    df_cleaned = df_supply_chain.copy()
    cols_to_drop = ['Product Description', 'Order Zipcode']
    df_cleaned = df_cleaned.drop(columns=cols_to_drop)
    small_missing_cols = ['Product Name', 'Product Price', 'Product Status', 'shipping date (DateOrders)', 'Shipping Mode']
    df_cleaned = df_cleaned.dropna(subset=small_missing_cols)
    df_cleaned['order date (DateOrders)'] = pd.to_datetime(df_cleaned['order date (DateOrders)'])
    df_cleaned['shipping date (DateOrders)'] = pd.to_datetime(df_cleaned['shipping date (DateOrders)'])

# Set plot style
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(18, 12))

# 1. Customer Segment Distribution (Univariate Analysis)
sns.countplot(data=df_cleaned, x='Customer Segment', ax=axes[0, 0], palette='Set2', hue='Customer Segment', legend=False)
axes[0, 0].set_title('Customer Segment Distribution')
axes[0, 0].set_xlabel('Segment')
axes[0, 0].set_ylabel('Count')

# 2. Delivery Status Distribution (Univariate Analysis)
sns.countplot(data=df_cleaned, x='Delivery Status', ax=axes[0, 1], palette='pastel', hue='Delivery Status', legend=False)
axes[0, 1].set_title('Delivery Status Distribution')
axes[0, 1].set_xlabel('Delivery Status')
axes[0, 1].set_ylabel('Count')

# 3. Total Sales by Shipping Mode (Bivariate Analysis)
sns.barplot(data=df_cleaned, x='Shipping Mode', y='Sales', ax=axes[1, 0], estimator=sum, errorbar=None, palette='coolwarm', hue='Shipping Mode', legend=False)
axes[1, 0].set_title('Total Sales by Shipping Mode')
axes[1, 0].set_xlabel('Shipping Mode')
axes[1, 0].set_ylabel('Total Sales')

# 4. Top 10 Most Profitable Product Categories (Bivariate Analysis)
top_categories = df_cleaned.groupby('Category Name')['Benefit per order'].sum().nlargest(10).reset_index()
sns.barplot(data=top_categories, x='Benefit per order', y='Category Name', ax=axes[1, 1], palette='viridis', hue='Category Name', legend=False)
axes[1, 1].set_title('Top 10 Most Profitable Product Categories')
axes[1, 1].set_xlabel('Total Profit (Benefit per order)')
axes[1, 1].set_ylabel('Category Name')

plt.tight_layout()
plt.show()


# ==========================================
# Code Cell 15
# ==========================================
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

try:
    df_cleaned.head(1)
except NameError:
    try:
        df_supply_chain.head(1)
    except NameError:
        df_supply_chain = pd.read_csv('DataCoSupplyChainDataset.csv', encoding='latin1')
    df_cleaned = df_supply_chain.copy()
    cols_to_drop = ['Product Description', 'Order Zipcode']
    df_cleaned = df_cleaned.drop(columns=cols_to_drop)
    small_missing_cols = ['Product Name', 'Product Price', 'Product Status', 'shipping date (DateOrders)', 'Shipping Mode']
    df_cleaned = df_cleaned.dropna(subset=small_missing_cols)

numeric_cols = ['Sales', 'Benefit per order', 'Days for shipping (real)', 'Days for shipment (scheduled)', 'Order Item Quantity', 'Order Item Discount']
corr_matrix = df_cleaned[numeric_cols].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, cmap='RdYlBu', fmt=".2f", linewidths=0.5)
plt.title('Correlation Matrix of Key Numerical Variables')
plt.show()


# ==========================================
# Code Cell 16
# ==========================================
# Step 5.1: Fail-safe Local Pipeline & Key Feature Descriptive Statistics
import pandas as pd

try:
    df_cleaned.head(1)
except NameError:
    print("Variables missing! Reloading and cleaning data...")
    df_supply_chain = pd.read_csv('DataCoSupplyChainDataset.csv', encoding='latin1')
    df_cleaned = df_supply_chain.copy()

    cols_to_drop = ['Product Description', 'Order Zipcode']
    df_cleaned = df_cleaned.drop(columns=cols_to_drop)
    small_missing_cols = ['Product Name', 'Product Price', 'Product Status', 'shipping date (DateOrders)', 'Shipping Mode']
    df_cleaned = df_cleaned.dropna(subset=small_missing_cols)
    df_cleaned['order date (DateOrders)'] = pd.to_datetime(df_cleaned['order date (DateOrders)'])
    df_cleaned['shipping date (DateOrders)'] = pd.to_datetime(df_cleaned['shipping date (DateOrders)'])
    print("Data reloaded and cleaned successfully!\n")

stats_summary = df_cleaned[['Sales', 'Benefit per order', 'Order Item Discount', 'Days for shipping (real)']].describe()
display(stats_summary)


# ==========================================
# Code Cell 17
# ==========================================
from scipy import stats

try:
    df_cleaned.head(1)
except NameError:
    print("df_cleaned not found! Please run cell a798d2f0 first.")
else:
    risk_group = df_cleaned[df_cleaned['Late_delivery_risk'] == 1]['Benefit per order']
    no_risk_group = df_cleaned[df_cleaned['Late_delivery_risk'] == 0]['Benefit per order']

    t_stat, p_val = stats.ttest_ind(risk_group, no_risk_group, equal_var=False)

    print("--- T-Test Results ---")
    print(f"T-statistic: {t_stat:.4f}")
    print(f"P-value: {p_val:.4e}")

    alpha = 0.05
    if p_val < alpha:
        print("\nDecision: Reject Null Hypothesis (H0).")
        print("Conclusion: There is a statistically significant difference in profit (Benefit per order) between orders with late delivery risk and those without.")
    else:
        print("\nDecision: Fail to Reject Null Hypothesis (H0).")
        print("Conclusion: There is no significant difference in profit between the two groups.")


# ==========================================
# Code Cell 18
# ==========================================
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

try:
    df_cleaned.head(1)
except NameError:
    try:
        df_supply_chain.head(1)
    except NameError:
        df_supply_chain = pd.read_csv('DataCoSupplyChainDataset.csv', encoding='latin1')
    df_cleaned = df_supply_chain.copy()
    cols_to_drop = ['Product Description', 'Order Zipcode']
    df_cleaned = df_cleaned.drop(columns=cols_to_drop)
    small_missing_cols = ['Product Name', 'Product Price', 'Product Status', 'shipping date (DateOrders)', 'Shipping Mode']
    df_cleaned = df_cleaned.dropna(subset=small_missing_cols)

sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 3, figsize=(20, 6))

sns.histplot(data=df_cleaned, x='Sales', bins=40, kde=True, ax=axes[0], color='#2b5c8f')
axes[0].set_title('1. Distribution of Sales', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Sales (USD)')
axes[0].set_ylabel('Number of Orders')

sns.histplot(data=df_cleaned, x='Benefit per order', bins=40, kde=True, ax=axes[1], color='#2ca02c')
axes[1].set_title('2. Distribution of Profit', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Profit per Order (USD)')
axes[1].set_ylabel('Number of Orders')

sns.histplot(data=df_cleaned, x='Order Item Discount', bins=30, kde=True, ax=axes[2], color='#d62738')
axes[2].set_title('3. Distribution of Discounts', fontsize=13, fontweight='bold')
axes[2].set_xlabel('Discount (USD)')
axes[2].set_ylabel('Number of Orders')

plt.suptitle('Visualization of Key Numerical Variables', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()


# ==========================================
# Code Cell 19
# ==========================================
import numpy as np
import pandas as pd

try:
    df_cleaned.head(1)
except NameError:
    print("df_cleaned not found! Reloading and cleaning data...")
    try:
        df_supply_chain = pd.read_csv('/content/DataCoSupplyChainDataset.csv', encoding='latin1')
    except FileNotFoundError:
        df_supply_chain = pd.read_csv('DataCoSupplyChainDataset.csv', encoding='latin1')

    df_cleaned = df_supply_chain.copy()

    cols_to_drop = ['Product Description', 'Order Zipcode']
    df_cleaned = df_cleaned.drop(columns=cols_to_drop)
    small_missing_cols = ['Product Name', 'Product Price', 'Product Status', 'shipping date (DateOrders)', 'Shipping Mode']
    df_cleaned = df_cleaned.dropna(subset=small_missing_cols)
    df_cleaned['order date (DateOrders)'] = pd.to_datetime(df_cleaned['order date (DateOrders)'])
    df_cleaned['shipping date (DateOrders)'] = pd.to_datetime(df_cleaned['shipping date (DateOrders)'])
    print("Data successfully reloaded and cleaned!\n")

df_cleaned['Shipping_Delay_Days'] = df_cleaned['Days for shipping (real)'] - df_cleaned['Days for shipment (scheduled)']
df_cleaned['Order_Year'] = df_cleaned['order date (DateOrders)'].dt.year
df_cleaned['Order_Month'] = df_cleaned['order date (DateOrders)'].dt.month
df_cleaned['Order_DayOfWeek'] = df_cleaned['order date (DateOrders)'].dt.day_name()
df_cleaned['Profit_Margin_Percent'] = (df_cleaned['Benefit per order'] / df_cleaned['Sales'].replace(0, np.nan)) * 100
df_cleaned['Profit_Margin_Percent'] = df_cleaned['Profit_Margin_Percent'].fillna(0)
df_cleaned['Is_Late'] = (df_cleaned['Shipping_Delay_Days'] > 0).astype(int)
df_cleaned['Discount_Percentage'] = (df_cleaned['Order Item Discount'] / df_cleaned['Product Price'].replace(0, np.nan)) * 100
df_cleaned['Customer_Order_Frequency'] = df_cleaned.groupby('Customer Id')['Order Id'].transform('count')
df_cleaned['Customer_Total_Spend'] = df_cleaned.groupby('Customer Id')['Sales'].transform('sum')
df_cleaned['Product_Popularity_Score'] = df_cleaned.groupby('Product Card Id')['Order Item Id'].transform('count')

engineered_columns = [
    'Shipping_Delay_Days', 'Order_Year', 'Order_Month', 'Order_DayOfWeek',
    'Profit_Margin_Percent', 'Is_Late', 'Discount_Percentage',
    'Customer_Order_Frequency', 'Customer_Total_Spend', 'Product_Popularity_Score'
]

print("All Feature Engineering steps completed successfully!")
display(df_cleaned[engineered_columns].head(5))


# ==========================================
# Code Cell 20
# ==========================================
# Step 5.3: Machine Learning Model Pre-processing & Feature Formatting
import pandas as pd
import numpy as np

try:
    df_cleaned.head(1)
except NameError:
    print("Loading df_cleaned...")
    df_cleaned = pd.read_csv('DataCoSupplyChainDataset.csv', encoding='latin1')

df_cleaned['order date (DateOrders)'] = pd.to_datetime(df_cleaned['order date (DateOrders)'], errors='coerce')
df_cleaned['shipping date (DateOrders)'] = pd.to_datetime(df_cleaned['shipping date (DateOrders)'], errors='coerce')

required_engineered = [
    'Shipping_Delay_Days', 'Order_Month', 'Profit_Margin_Percent',
    'Is_Late', 'Discount_Percentage', 'Customer_Order_Frequency',
    'Customer_Total_Spend', 'Product_Popularity_Score'
]

missing_cols = [col for col in required_engineered if col not in df_cleaned.columns]
if missing_cols:
    print(f"Re-engineering missing features: {missing_cols}")

    df_cleaned['Shipping_Delay_Days'] = df_cleaned['Days for shipping (real)'] - df_cleaned['Days for shipment (scheduled)']
    df_cleaned['Order_Year'] = df_cleaned['order date (DateOrders)'].dt.year
    df_cleaned['Order_Month'] = df_cleaned['order date (DateOrders)'].dt.month
    df_cleaned['Order_DayOfWeek'] = df_cleaned['order date (DateOrders)'].dt.day_name()
    df_cleaned['Profit_Margin_Percent'] = (df_cleaned['Benefit per order'] / df_cleaned['Sales'].replace(0, np.nan)) * 100
    df_cleaned['Profit_Margin_Percent'] = df_cleaned['Profit_Margin_Percent'].fillna(0)
    df_cleaned['Is_Late'] = (df_cleaned['Shipping_Delay_Days'] > 0).astype(int)
    df_cleaned['Discount_Percentage'] = (df_cleaned['Order Item Discount'] / df_cleaned['Product Price'].replace(0, np.nan)) * 100
    df_cleaned['Customer_Order_Frequency'] = df_cleaned.groupby('Customer Id')['Order Id'].transform('count')
    df_cleaned['Customer_Total_Spend'] = df_cleaned.groupby('Customer Id')['Sales'].transform('sum')
    df_cleaned['Product_Popularity_Score'] = df_cleaned.groupby('Product Card Id')['Order Item Id'].transform('count')

features_to_use = [
    'Days for shipment (scheduled)', 'Late_delivery_risk', 'Benefit per order',
    'Sales', 'Order Item Quantity', 'Order Item Discount',
    'Shipping_Delay_Days', 'Order_Month', 'Profit_Margin_Percent',
    'Is_Late', 'Discount_Percentage', 'Customer_Order_Frequency',
    'Customer_Total_Spend', 'Product_Popularity_Score',
    'Customer Segment', 'Shipping Mode'
]

df_ml = df_cleaned[features_to_use].copy()
df_ml = pd.get_dummies(df_ml, columns=['Customer Segment', 'Shipping Mode'], drop_first=True)

print("df_ml prepared successfully for modeling!")
print(f"DataFrame Shape: {df_ml.shape}")
display(df_ml.head(3))


# ==========================================
# Code Cell 21
# ==========================================
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np

try:
    df_ml.head(1)
except NameError:
    try:
        df_cleaned.head(1)
    except NameError:
        try:
            df_supply_chain.head(1)
        except NameError:
            df_supply_chain = pd.read_csv('DataCoSupplyChainDataset.csv', encoding='latin1')
        df_cleaned = df_supply_chain.copy()
        cols_to_drop = ['Product Description', 'Order Zipcode']
        df_cleaned = df_cleaned.drop(columns=cols_to_drop)
        small_missing_cols = ['Product Name', 'Product Price', 'Product Status', 'shipping date (DateOrders)', 'Shipping Mode']
        df_cleaned = df_cleaned.dropna(subset=small_missing_cols)
        df_cleaned['order date (DateOrders)'] = pd.to_datetime(df_cleaned['order date (DateOrders)'])
        df_cleaned['shipping date (DateOrders)'] = pd.to_datetime(df_cleaned['shipping date (DateOrders)'])

    # Re-apply complete feature engineering to ensure matching dimension schema
    df_cleaned['Shipping_Delay_Days'] = df_cleaned['Days for shipping (real)'] - df_cleaned['Days for shipment (scheduled)']
    df_cleaned['Order_Year'] = df_cleaned['order date (DateOrders)'].dt.year
    df_cleaned['Order_Month'] = df_cleaned['order date (DateOrders)'].dt.month
    df_cleaned['Order_DayOfWeek'] = df_cleaned['order date (DateOrders)'].dt.day_name()
    df_cleaned['Profit_Margin_Percent'] = (df_cleaned['Benefit per order'] / df_cleaned['Sales'].replace(0, np.nan)) * 100
    df_cleaned['Profit_Margin_Percent'] = df_cleaned['Profit_Margin_Percent'].fillna(0)
    df_cleaned['Is_Late'] = (df_cleaned['Shipping_Delay_Days'] > 0).astype(int)
    df_cleaned['Discount_Percentage'] = (df_cleaned['Order Item Discount'] / df_cleaned['Product Price'].replace(0, np.nan)) * 100
    df_cleaned['Customer_Order_Frequency'] = df_cleaned.groupby('Customer Id')['Order Id'].transform('count')
    df_cleaned['Customer_Total_Spend'] = df_cleaned.groupby('Customer Id')['Sales'].transform('sum')
    df_cleaned['Product_Popularity_Score'] = df_cleaned.groupby('Product Card Id')['Order Item Id'].transform('count')

    features_to_use = [
        'Days for shipment (scheduled)', 'Late_delivery_risk', 'Benefit per order',
        'Sales', 'Order Item Quantity', 'Order Item Discount',
        'Shipping_Delay_Days', 'Order_Month', 'Profit_Margin_Percent',
        'Is_Late', 'Discount_Percentage', 'Customer_Order_Frequency',
        'Customer_Total_Spend', 'Product_Popularity_Score',
        'Customer Segment', 'Shipping Mode'
    ]
    df_ml = df_cleaned[features_to_use].copy()
    df_ml = pd.get_dummies(df_ml, columns=['Customer Segment', 'Shipping Mode'], drop_first=True)

X_class = df_ml.drop(columns=['Late_delivery_risk', 'Days for shipping (real)', 'Delivery Status'], errors='ignore')
y_class = df_ml['Late_delivery_risk']
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_class, y_class, test_size=0.2, random_state=42)

X_reg = df_ml.drop(columns=['Sales', 'Sales per customer', 'Order Item Total'], errors='ignore')
y_reg = df_ml['Sales']
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

print("Train-Test Split successfully executed!")
print(f"Classification - Train set size: {X_train_c.shape[0]}, Test set size: {X_test_c.shape[0]}")
print(f"Regression     - Train set size: {X_train_r.shape[0]}, Test set size: {X_test_r.shape[0]}")


# ==========================================
# Code Cell 22
# ==========================================
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

try:
    X_train_c.head(1)
except NameError:
    print("Training variables missing. Restoring split variables...")
    from sklearn.model_selection import train_test_split
    X_class = df_ml.drop(columns=['Late_delivery_risk', 'Days for shipping (real)', 'Delivery Status'], errors='ignore')
    y_class = df_ml['Late_delivery_risk']
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_class, y_class, test_size=0.2, random_state=42)

lr_model = LogisticRegression(max_iter=300, random_state=42)
lr_model.fit(X_train_c, y_train_c)
y_pred_lr = lr_model.predict(X_test_c)
lr_acc = accuracy_score(y_test_c, y_pred_lr)

print(f"Baseline Model Accuracy: {lr_acc * 100:.2f}%")
print("\n--- Classification Report ---")
print(classification_report(y_test_c, y_pred_lr))
print("--- Confusion Matrix ---")
print(confusion_matrix(y_test_c, y_pred_lr))


# ==========================================
# Code Cell 23
# ==========================================
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

try:
    X_train_c.head(1)
except NameError:
    print("Training variables missing. Restoring split variables...")
    from sklearn.model_selection import train_test_split
    X_class = df_ml.drop(columns=['Late_delivery_risk', 'Days for shipping (real)', 'Delivery Status'], errors='ignore')
    y_class = df_ml['Late_delivery_risk']
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_class, y_class, test_size=0.2, random_state=42)

scaled_lr_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)
scaled_lr_model.fit(X_train_c, y_train_c)
y_pred_scaled = scaled_lr_model.predict(X_test_c)
scaled_lr_acc = accuracy_score(y_test_c, y_pred_scaled)

print(f"Improved Model Accuracy: {scaled_lr_acc * 100:.2f}%")


# ==========================================
# Code Cell 24
# ==========================================
readme_content = """# DataCo Supply Chain Analysis & Predictive Modeling

This repository features a comprehensive, end-to-end data science and machine learning pipeline applied to the **DataCo Supply Chain Dataset**.
"""
with open('README.md', 'w', encoding='utf-8') as f:
    f.write(readme_content)

print("README.md file created successfully in the workspace!")


# ==========================================
# Code Cell 25
# ==========================================
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

try:
    X_train_c.head(1)
except NameError:
    print("Training variables missing. Restoring split variables...")
    from sklearn.model_selection import train_test_split
    X_class = df_ml.drop(columns=['Late_delivery_risk', 'Days for shipping (real)', 'Delivery Status'], errors='ignore')
    y_class = df_ml['Late_delivery_risk']
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_class, y_class, test_size=0.2, random_state=42)

dt_model = DecisionTreeClassifier(max_depth=12, random_state=42)
dt_model.fit(X_train_c, y_train_c)
y_pred_dt = dt_model.predict(X_test_c)
dt_acc = accuracy_score(y_test_c, y_pred_dt)
print(f"Decision Tree Model Accuracy: {dt_acc * 100:.2f}%")


# ==========================================
# Code Cell 26
# ==========================================
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

try:
    X_train_c.head(1)
except NameError:
    print("Training variables missing. Restoring split variables...")
    from sklearn.model_selection import train_test_split
    X_class = df_ml.drop(columns=['Late_delivery_risk', 'Days for shipping (real)', 'Delivery Status'], errors='ignore')
    y_class = df_ml['Late_delivery_risk']
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_class, y_class, test_size=0.2, random_state=42)

rf_model = RandomForestClassifier(n_estimators=100, max_depth=18, min_samples_split=5, random_state=42, n_jobs=-1)
rf_model.fit(X_train_c, y_train_c)
y_pred_rf = rf_model.predict(X_test_c)
rf_acc = accuracy_score(y_test_c, y_pred_rf)
print(f"Random Forest Model Accuracy: {rf_acc * 100:.2f}%")


# ==========================================
# Code Cell 27
# ==========================================
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score

try:
    X_train_c.head(1)
except NameError:
    print("Training variables missing. Restoring split variables...")
    from sklearn.model_selection import train_test_split
    X_class = df_ml.drop(columns=['Late_delivery_risk', 'Days for shipping (real)', 'Delivery Status'], errors='ignore')
    y_class = df_ml['Late_delivery_risk']
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_class, y_class, test_size=0.2, random_state=42)

xgb_model = XGBClassifier(n_estimators=150, max_depth=10, learning_rate=0.15, random_state=42, n_jobs=-1)
xgb_model.fit(X_train_c, y_train_c)
y_pred_xgb = xgb_model.predict(X_test_c)
xgb_acc = accuracy_score(y_test_c, y_pred_xgb)
print(f"XGBoost Model Accuracy: {xgb_acc * 100:.2f}%")


# ==========================================
# Code Cell 28
# ==========================================
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score

try:
    X_train_c.head(1)
except NameError:
    print("Training variables missing. Restoring split variables...")
    from sklearn.model_selection import train_test_split
    X_class = df_ml.drop(columns=['Late_delivery_risk', 'Days for shipping (real)', 'Delivery Status'], errors='ignore')
    y_class = df_ml['Late_delivery_risk']
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_class, y_class, test_size=0.2, random_state=42)

fine_tuned_xgb = XGBClassifier(
    n_estimators=300,
    max_depth=12,
    learning_rate=0.08,
    subsample=0.9,
    colsample_bytree=0.9,
    random_state=42,
    n_jobs=-1
)
fine_tuned_xgb.fit(X_train_c, y_train_c)
y_pred_ft_xgb = fine_tuned_xgb.predict(X_test_c)
ft_xgb_acc = accuracy_score(y_test_c, y_pred_ft_xgb)
print(f"Fine-tuned XGBoost Accuracy: {ft_xgb_acc * 100:.2f}%")


# ==========================================
# Code Cell 29
# ==========================================
import lightgbm as lgb
from sklearn.metrics import accuracy_score

try:
    X_train_c.head(1)
except NameError:
    print("Training variables missing. Restoring split variables...")
    from sklearn.model_selection import train_test_split
    X_class = df_ml.drop(columns=['Late_delivery_risk', 'Days for shipping (real)', 'Delivery Status'], errors='ignore')
    y_class = df_ml['Late_delivery_risk']
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_class, y_class, test_size=0.2, random_state=42)

lgb_model = lgb.LGBMClassifier(
    n_estimators=300,
    learning_rate=0.08,
    max_depth=12,
    num_leaves=64,
    random_state=42,
    n_jobs=-1,
    verbose=-1
)
lgb_model.fit(X_train_c, y_train_c)
y_pred_lgb = lgb_model.predict(X_test_c)
lgb_acc = accuracy_score(y_test_c, y_pred_lgb)
print(f"LightGBM Model Accuracy: {lgb_acc * 100:.2f}%")


# ==========================================
# Code Cell 30
# ==========================================
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

try:
    X_train_c.head(1)
except NameError:
    print("Training variables missing. Restoring split variables...")
    from sklearn.model_selection import train_test_split
    X_class = df_ml.drop(columns=['Late_delivery_risk', 'Days for shipping (real)', 'Delivery Status'], errors='ignore')
    y_class = df_ml['Late_delivery_risk']
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_class, y_class, test_size=0.2, random_state=42)

try:
    y_pred_lr
except NameError:
    print("Re-building model predictions...")
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier
    import lightgbm as lgb
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    # Logistic Regression (Baseline)
    m_lr = LogisticRegression(max_iter=300, random_state=42).fit(X_train_c, y_train_c)
    y_pred_lr = m_lr.predict(X_test_c)

    # Logistic Regression (Scaled)
    m_scaled = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)).fit(X_train_c, y_train_c)
    y_pred_scaled = m_scaled.predict(X_test_c)

    # Decision Tree
    m_dt = DecisionTreeClassifier(max_depth=12, random_state=42).fit(X_train_c, y_train_c)
    y_pred_dt = m_dt.predict(X_test_c)

    # Random Forest
    m_rf = RandomForestClassifier(n_estimators=100, max_depth=18, min_samples_split=5, random_state=42, n_jobs=-1).fit(X_train_c, y_train_c)
    y_pred_rf = m_rf.predict(X_test_c)

    # LightGBM
    m_lgb = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.08, max_depth=12, num_leaves=64, random_state=42, n_jobs=-1, verbose=-1).fit(X_train_c, y_train_c)
    y_pred_lgb = m_lgb.predict(X_test_c)

    # XGBoost
    m_xgb = XGBClassifier(n_estimators=300, max_depth=12, learning_rate=0.08, subsample=0.9, colsample_bytree=0.9, random_state=42, n_jobs=-1).fit(X_train_c, y_train_c)
    y_pred_ft_xgb = m_xgb.predict(X_test_c)

models = {
    'Logistic Regression (Baseline)': y_pred_lr,
    'Logistic Regression (Scaled)': y_pred_scaled,
    'Decision Tree': y_pred_dt,
    'Random Forest': y_pred_rf,
    'LightGBM': y_pred_lgb,
    'Fine-tuned XGBoost': y_pred_ft_xgb
}

evaluation_results = []
for model_name, predictions in models.items():
    precision, recall, f1, _ = precision_recall_fscore_support(y_test_c, predictions, average='weighted')
    acc = accuracy_score(y_test_c, predictions)
    evaluation_results.append({
        'Model': model_name,
        'Accuracy (%)': acc * 100,
        'Precision (%)': precision * 100,
        'Recall (%)': recall * 100,
        'F1-Score (%)': f1 * 100
    })

df_eval = pd.DataFrame(evaluation_results)
print("--- Model Performance Comparison Summary ---")
display(df_eval.round(2))

df_melted = pd.melt(df_eval, id_vars='Model', var_name='Metric', value_name='Score')

plt.figure(figsize=(14, 8))
sns.barplot(data=df_melted, x='Score', y='Model', hue='Metric', palette='viridis')
plt.title('Step-by-Step Model Performance Comparison', fontsize=16, fontweight='bold')
plt.xlabel('Score (%)', fontsize=12)
plt.ylabel('Machine Learning Model', fontsize=12)
plt.xlim(0, 105)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()


# ==========================================
# Code Cell 31
# ==========================================
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

try:
    X_train_r.head(1)
except NameError:
    print("Regression variables missing. Restoring split variables...")
    from sklearn.model_selection import train_test_split
    X_reg = df_ml.drop(columns=['Sales', 'Sales per customer', 'Order Item Total'], errors='ignore')
    y_reg = df_ml['Sales']
    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

lr_regressor = LinearRegression()
lr_regressor.fit(X_train_r, y_train_r)
y_pred_reg_lr = lr_regressor.predict(X_test_r)

mae = mean_absolute_error(y_test_r, y_pred_reg_lr)
mise = mean_squared_error(y_test_r, y_pred_reg_lr)
rmse = np.sqrt(mise)
r2 = r2_score(y_test_r, y_pred_reg_lr)

print("\n--- Baseline Linear Regression Results ---")
print(f"Mean Absolute Error (MAE)  : {mae:.2f} USD")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f} USD")
print(f"R-squared (R2) Score        : {r2:.4f} ({(r2 * 100):.2f}%)")


# ==========================================
# Code Cell 32
# ==========================================
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

try:
    df_eval.head(1)
except NameError:
    print("Evaluation dataframe not initialized. Re-running comparison process...")
    from sklearn.metrics import precision_recall_fscore_support, accuracy_score
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier
    import lightgbm as lgb
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    X_class = df_ml.drop(columns=['Late_delivery_risk', 'Days for shipping (real)', 'Delivery Status'], errors='ignore')
    y_class = df_ml['Late_delivery_risk']
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_class, y_class, test_size=0.2, random_state=42)

    m_lr = LogisticRegression(max_iter=300, random_state=42).fit(X_train_c, y_train_c)
    y_pred_lr = m_lr.predict(X_test_c)
    m_scaled = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)).fit(X_train_c, y_train_c)
    y_pred_scaled = m_scaled.predict(X_test_c)
    m_dt = DecisionTreeClassifier(max_depth=12, random_state=42).fit(X_train_c, y_train_c)
    y_pred_dt = m_dt.predict(X_test_c)
    m_rf = RandomForestClassifier(n_estimators=100, max_depth=18, min_samples_split=5, random_state=42, n_jobs=-1).fit(X_train_c, y_train_c)
    y_pred_rf = m_rf.predict(X_test_c)
    m_lgb = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.08, max_depth=12, num_leaves=64, random_state=42, n_jobs=-1, verbose=-1).fit(X_train_c, y_train_c)
    y_pred_lgb = m_lgb.predict(X_test_c)
    m_xgb = XGBClassifier(n_estimators=300, max_depth=12, learning_rate=0.08, subsample=0.9, colsample_bytree=0.9, random_state=42, n_jobs=-1).fit(X_train_c, y_train_c)
    y_pred_ft_xgb = m_xgb.predict(X_test_c)

    models = {
        'Logistic Regression (Baseline)': y_pred_lr,
        'Logistic Regression (Scaled)': y_pred_scaled,
        'Decision Tree': y_pred_dt,
        'Random Forest': y_pred_rf,
        'LightGBM': y_pred_lgb,
        'Fine-tuned XGBoost': y_pred_ft_xgb
    }
    evaluation_results = []
    for model_name, predictions in models.items():
        precision, recall, f1, _ = precision_recall_fscore_support(y_test_c, predictions, average='weighted')
        acc = accuracy_score(y_test_c, predictions)
        evaluation_results.append({
            'Model': model_name,
            'Accuracy (%)': acc * 100,
            'Precision (%)': precision * 100,
            'Recall (%)': recall * 100,
            'F1-Score (%)': f1 * 100
        })
    df_eval = pd.DataFrame(evaluation_results)

try:
    y_test_r.head(1)
    y_pred_reg_lr
except NameError:
    print("Regression targets/predictions missing. Re-fitting regression baseline...")
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LinearRegression
    X_reg = df_ml.drop(columns=['Sales', 'Sales per customer', 'Order Item Total'], errors='ignore')
    y_reg = df_ml['Sales']
    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)
    lr_regressor = LinearRegression()
    lr_regressor.fit(X_train_r, y_train_r)
    y_pred_reg_lr = lr_regressor.predict(X_test_r)

sns.set_theme(style='whitegrid')
fig, axes = plt.subplots(1, 2, figsize=(18, 8))

# Plot 1: Classification Comparison
df_melted = pd.melt(df_eval, id_vars='Model', var_name='Metric', value_name='Score')
sns.barplot(data=df_melted, x='Score', y='Model', hue='Metric', palette='viridis', ax=axes[0])
axes[0].set_title('Classification Performance (Late Delivery)', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Score (%)')
axes[0].set_ylabel('Model')
axes[0].set_xlim(0, 105)
axes[0].legend(loc='lower left')

# Plot 2: Regression Actual vs Predicted
sample_indices = np.random.choice(len(y_test_r), size=min(1000, len(y_test_r)), replace=False)
actual_sample = y_test_r.iloc[sample_indices]
pred_sample = y_pred_reg_lr[sample_indices]

sns.scatterplot(x=actual_sample, y=pred_sample, alpha=0.6, color='darkblue', ax=axes[1])
axes[1].plot([actual_sample.min(), actual_sample.max()], [actual_sample.min(), actual_sample.max()], 'r--', lw=2)
axes[1].set_title('Regression Performance: Actual vs Predicted Sales (Sample)', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Actual Sales (USD)')
axes[1].set_ylabel('Predicted Sales (USD)')

plt.suptitle('Supply Chain Predictive Modeling Dashboard', fontsize=18, fontweight='bold', y=0.98)
plt.tight_layout()
plt.show()


# ==========================================
# Code Cell 33
# ==========================================
#@title GitHub Complete Deployment Cell (English Comments)
import os

# Configure GitHub account and repository details
USERNAME = "sumonmsi017"
TOKEN = "YOUR_GITHUB_TOKEN"  # Revoke or rotate this token after pushing
REPO_NAME = "DataCo_supply"
EMAIL = "sumonmsi017@gmail.com"

# Create .gitignore to exclude unwanted directories
gitignore_content = """drive/
sample_data/
.config/
"""
with open('.gitignore', 'w', encoding='utf-8') as f:
    f.write(gitignore_content)
print(".gitignore file created successfully!")

# Set Git user name and email globally
!git config --global user.name "{USERNAME}"
!git config --global user.email "{EMAIL}"

# Initialize a new Git repository if one does not already exist
if not os.path.exists('.git'):
    !git init
    print("New Git repository initialized.")

# Stage core project files first
print("Adding all project files to stage...")
!git add .gitignore README.md

# Stage remaining workspace files
!git add .

# Commit staged changes to the local repository
print("Committing files...")
!git commit -m "Update clean supply chain analytics code and pipeline" 2>/dev/null || echo "No new changes to commit"

# Rename or set the active branch to 'main'
!git branch -M main

# Build authenticated remote URL and configure 'origin'
remote_url = f"https://{USERNAME}:{TOKEN}@github.com/{USERNAME}/{REPO_NAME}.git"
!git remote remove origin 2>/dev/null || true
!git remote add origin {remote_url}

# Push commits to the 'main' branch on GitHub
print("Pushing all files to branch 'main'...")
try:
    !git push -f -u origin main
    print("Success: Your project has been successfully uploaded to GitHub!")
except Exception as e:
    print("Error: Push failed. Check your token scopes.")


# ==========================================
# Code Cell 34
# ==========================================
!git status


# ==========================================
# Code Cell 35
# ==========================================
#@title A to Z Complete GitHub Push Cell (Notebook with Outputs + Code + CSV + README)
import os
import re
import json
import shutil
import subprocess

# 1. Account & Repository Details
USERNAME = "sumonmsi017"
TOKEN = "YOUR_GITHUB_TOKEN"
REPO_NAME = "DataCo_supply"
EMAIL = "sumonmsi017@gmail.com"
NOTEBOOK_NAME = "DataCo SMART SUPPLY CHAIN.ipynb"
EXPORTED_PY_FILE = "all_code_cells.py"

token_pattern = re.compile(r"ghp_[A-Za-z0-9_]+|github_pat_[A-Za-z0-9_]+")

# 2. Locate notebook from current workspace or Google Drive
notebook_candidates = [
    f"/content/{NOTEBOOK_NAME}",
    f"/content/drive/MyDrive/Colab Notebooks/{NOTEBOOK_NAME}",
    f"/content/drive/MyDrive/{NOTEBOOK_NAME}",
]

found_nb = None
for path in notebook_candidates:
    if os.path.exists(path):
        found_nb = path
        break

if found_nb:
    if os.path.abspath(found_nb) != os.path.abspath(NOTEBOOK_NAME):
        shutil.copy(found_nb, NOTEBOOK_NAME)
    print(f"Notebook located: {found_nb}")

    # Clean sensitive tokens from notebook but KEEP the execution outputs
    with open(NOTEBOOK_NAME, "r", encoding="utf-8") as f:
        nb_data = json.load(f)

    cleaned_cells = []
    code_cell_count = 0

    for cell in nb_data.get("cells", []):
        if "source" in cell:
            cell["source"] = [token_pattern.sub("YOUR_GITHUB_TOKEN", line) for line in cell["source"]]

        # Output preservation logic: We make sure we completely retain all existing output dictionaries
        cleaned_cells.append(cell)

        if cell.get("cell_type") == "code":
            code_cell_count += 1

    nb_data["cells"] = cleaned_cells
    with open(NOTEBOOK_NAME, "w", encoding="utf-8") as f:
        json.dump(nb_data, f, indent=1, ensure_ascii=False)

    with open(EXPORTED_PY_FILE, "w", encoding="utf-8") as py_out:
        py_out.write(f"# All extracted code cells from {NOTEBOOK_NAME}\n")
        py_out.write(f"# Total code cells: {code_cell_count}\n\n")
        cell_num = 0
        for cell in cleaned_cells:
            if cell.get("cell_type") == "code":
                cell_num += 1
                code_str = "".join(cell.get("source", []))
                py_out.write("# ==========================================\n")
                py_out.write(f"# Code Cell {cell_num}\n")
                py_out.write("# ==========================================\n")
                py_out.write(code_str.rstrip() + "\n\n\n")

    print(f"Cleaned notebook (preserving outputs) and exported {code_cell_count} code cells to {EXPORTED_PY_FILE}.")
else:
    print(f"Warning: '{NOTEBOOK_NAME}' not found in workspace or Google Drive.")

# 3. Create .gitignore (keeps data files, notebook, script, and README)
gitignore_text = """drive/
sample_data/
.config/
__pycache__/
*.pyc
.ipynb_checkpoints/
"""
with open(".gitignore", "w", encoding="utf-8") as f:
    f.write(gitignore_text)

# 4. Create README.md if missing
if not os.path.exists("README.md"):
    readme_text = """# DataCo Smart Supply Chain Analytics\n\nThis repository contains the project notebook with rich execution outputs, extracted code cells, dataset files, and documentation for the DataCo Smart Supply Chain project.\n"""
    with open("README.md", "w", encoding="utf-8") as f:
        f.write(readme_text)

# 5. Reset local .git to ensure clean commit history without old tokens
if os.path.exists(".git"):
    shutil.rmtree(".git")

def run_cmd(cmd):
    result = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.stdout:
        print(result.stdout.strip())
    if result.stderr:
        print(result.stderr.strip())

print("Initializing Git repository...")
run_cmd(f'git config --global user.name "{USERNAME}"')
run_cmd(f'git config --global user.email "{EMAIL}"')
run_cmd('git init')
run_cmd('git branch -M main')
run_cmd('git add .')
run_cmd('git commit -m "Complete upload of notebook with outputs, code cells, dataset files, and README"')

remote_url = f"https://{USERNAME}:{TOKEN}@github.com/{USERNAME}/{REPO_NAME}.git"
run_cmd(f'git remote add origin {remote_url}')

print("Pushing to GitHub (main)... Please wait...")
run_cmd('git push -f -u origin main')


# ==========================================
# Code Cell 36
# ==========================================
#@title Push All Project Files to GitHub (Notebook with Outputs + Code + CSV + README)
import os
import re
import json
import shutil
import subprocess
from getpass import getpass

# GitHub repository and user configuration
USERNAME = "sumonmsi017"
REPO_NAME = "DataCo_supply"
EMAIL = "sumonmsi017@gmail.com"
NOTEBOOK_NAME = "Copy of DataCo SMART SUPPLY CHAIN.ipynb"
EXPORTED_PY_FILE = "all_code_cells.py"

# Prompt securely for the GitHub Personal Access Token at runtime
TOKEN = getpass("Enter your GitHub Personal Access Token (input hidden): ").strip()
if not TOKEN:
    raise ValueError("Token cannot be empty. Please enter a valid GitHub token.")

token_pattern = re.compile(r"ghp_[A-Za-z0-9_]+|github_pat_[A-Za-z0-9_]+")

# 1. Locate the notebook file from /content or Google Drive
candidates = [
    f"/content/{NOTEBOOK_NAME}",
    f"/content/drive/MyDrive/Colab Notebooks/{NOTEBOOK_NAME}",
    f"/content/drive/MyDrive/{NOTEBOOK_NAME}",
]
found_nb = next((p for p in candidates if os.path.exists(p)), None)

if found_nb:
    if os.path.abspath(found_nb) != os.path.abspath(NOTEBOOK_NAME):
        shutil.copy(found_nb, NOTEBOOK_NAME)
    print(f"Found notebook: {found_nb}")

    with open(NOTEBOOK_NAME, "r", encoding="utf-8") as f:
        nb_data = json.load(f)

    # Mask exposed tokens in cell sources while preserving all execution outputs and charts
    code_cell_count = 0
    for cell in nb_data.get("cells", []):
        if "source" in cell:
            cell["source"] = [token_pattern.sub("YOUR_GITHUB_TOKEN", line) for line in cell["source"]]
        if cell.get("cell_type") == "code":
            code_cell_count += 1

    with open(NOTEBOOK_NAME, "w", encoding="utf-8") as f:
        json.dump(nb_data, f, indent=1, ensure_ascii=False)

    # Export all code cells into a standalone Python script
    with open(EXPORTED_PY_FILE, "w", encoding="utf-8") as py_out:
        py_out.write(f"# All extracted code cells from {NOTEBOOK_NAME}\n")
        py_out.write(f"# Total code cells: {code_cell_count}\n\n")
        idx = 0
        for cell in nb_data.get("cells", []):
            if cell.get("cell_type") == "code":
                idx += 1
                code_str = "".join(cell.get("source", []))
                py_out.write("# ==========================================\n")
                py_out.write(f"# Code Cell {idx}\n")
                py_out.write("# ==========================================\n")
                py_out.write(code_str.rstrip() + "\n\n\n")

    print(f"Notebook updated (outputs & charts preserved) and exported {code_cell_count} cells to {EXPORTED_PY_FILE}.")
else:
    print(f"Warning: '{NOTEBOOK_NAME}' not found in /content or Google Drive.")
    print("Tip: Download via File > Download > Download .ipynb and upload it to /content in the Files panel.")

# 2. Create .gitignore to exclude temporary directories while keeping project files
gitignore_content = """drive/
sample_data/
.config/
__pycache__/
*.pyc
.ipynb_checkpoints/
"""
with open(".gitignore", "w", encoding="utf-8") as f:
    f.write(gitignore_content)

# 3. Create a default README.md if one does not already exist
if not os.path.exists("README.md"):
    with open("README.md", "w", encoding="utf-8") as f:
        f.write("# DataCo Smart Supply Chain Analytics\n\nComplete notebook with outputs/charts, Python script, datasets, and documentation.\n")

# 4. Reset local Git history to avoid leaking old tokens and push to main
if os.path.exists(".git"):
    shutil.rmtree(".git")

def run(cmd):
    p = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    if p.stdout.strip():
        print(p.stdout.strip())
    if p.stderr.strip():
        print(p.stderr.strip())
    return p.returncode

run(f'git config --global user.name "{USERNAME}"')
run(f'git config --global user.email "{EMAIL}"')
run("git init")
run("git branch -M main")
run("git add .")
run('git commit -m "Upload notebook with outputs/charts, code script, datasets, and README"')

remote_url = f"https://{USERNAME}:{TOKEN}@github.com/{USERNAME}/{REPO_NAME}.git"
run(f'git remote add origin "{remote_url}"')

print("\nPushing all files to GitHub (main)...")
code = run("git push -f -u origin main")

if code == 0:
    print("\nSuccess! All files pushed to main:")
    run("git ls-tree -r --name-only main")
else:
    print("\nPush failed. Check that your token has repository read/write permissions and is active.")


# ==========================================
# Code Cell 37
# ==========================================
#@title Direct Auto-Save & Push Everything to GitHub (Notebook + Outputs + Charts + Data)
import os
import re
import json
import shutil
import subprocess
from getpass import getpass
from google.colab import _message

# 1. Configuration
USERNAME = "sumonmsi017"
REPO_NAME = "DataCo_supply"
EMAIL = "sumonmsi017@gmail.com"
NOTEBOOK_NAME = "DataCo_SMART_SUPPLY_CHAIN.ipynb"
EXPORTED_PY_FILE = "all_code_cells.py"

# 2. Prompt securely for GitHub Token
TOKEN = getpass("Enter your GitHub Personal Access Token (input hidden): ").strip()
if not TOKEN:
    raise ValueError("Token cannot be empty.")

token_pattern = re.compile(r"ghp_[A-Za-z0-9_]+|github_pat_[A-Za-z0-9_]+")

# 3. Automatically fetch current live notebook (with all outputs & charts) directly from Colab
print("Fetching live notebook with all outputs and charts...")
response = _message.blocking_request("get_ipynb", timeout_sec=30)
nb_data = response.get("ipynb")

if not nb_data:
    raise RuntimeError("Could not fetch notebook from Colab. Please retry.")

# Mask any exposed tokens inside cell sources while keeping all outputs & charts intact
code_cell_count = 0
for cell in nb_data.get("cells", []):
    if "source" in cell:
        if isinstance(cell["source"], list):
            cell["source"] = [token_pattern.sub("YOUR_GITHUB_TOKEN", line) for line in cell["source"]]
        elif isinstance(cell["source"], str):
            cell["source"] = token_pattern.sub("YOUR_GITHUB_TOKEN", cell["source"])
    if cell.get("cell_type") == "code":
        code_cell_count += 1

# Save the complete notebook (.ipynb) locally with all outputs and charts
with open(NOTEBOOK_NAME, "w", encoding="utf-8") as f:
    json.dump(nb_data, f, indent=1, ensure_ascii=False)

# Also extract all code cells into a single clean .py file
with open(EXPORTED_PY_FILE, "w", encoding="utf-8") as py_out:
    py_out.write(f"# All extracted code cells from {NOTEBOOK_NAME}\n")
    py_out.write(f"# Total code cells: {code_cell_count}\n\n")
    idx = 0
    for cell in nb_data.get("cells", []):
        if cell.get("cell_type") == "code":
            idx += 1
            src = cell.get("source", [])
            code_str = "".join(src) if isinstance(src, list) else src
            py_out.write("# ==========================================\n")
            py_out.write(f"# Code Cell {idx}\n")
            py_out.write("# ==========================================\n")
            py_out.write(code_str.rstrip() + "\n\n\n")

print(f"Saved '{NOTEBOOK_NAME}' (with all outputs & charts) and '{EXPORTED_PY_FILE}' ({code_cell_count} cells).")

# 4. Create .gitignore
gitignore_content = """drive/
sample_data/
.config/
__pycache__/
*.pyc
.ipynb_checkpoints/
"""
with open(".gitignore", "w", encoding="utf-8") as f:
    f.write(gitignore_content)

# 5. Reset Git and push all project files to main
if os.path.exists(".git"):
    shutil.rmtree(".git")

def run(cmd):
    p = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    if p.stdout.strip():
        print(p.stdout.strip())
    if p.stderr.strip():
        print(p.stderr.strip())
    return p.returncode

run(f'git config --global user.name "{USERNAME}"')
run(f'git config --global user.email "{EMAIL}"')
run("git init")
run("git branch -M main")
run("git add .")
run('git commit -m "Push complete notebook with outputs/charts, Python script, datasets, and README"')

remote_url = f"https://{USERNAME}:{TOKEN}@github.com/{USERNAME}/{REPO_NAME}.git"
run(f'git remote add origin "{remote_url}"')

print("\nPushing all files to GitHub (main)...")
code = run("git push -f -u origin main")

if code == 0:
    print("\nSuccess! All 7 files pushed to main:")
    run("git ls-tree -r --name-only main")
else:
    print("\nPush failed. Please verify your GitHub Personal Access Token.")


