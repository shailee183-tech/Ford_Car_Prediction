# Ford_Car_Prediction
🚗 Ford Car Price Prediction

!Python !Scikit-Learn !Pandas !Dataset

An end-to-end Machine Learning regression project that analyzes 17,966 used Ford car listings and predicts their resale prices based on vehicle specifications, mileage, fuel efficiency, and road tax.

This project also compares One-Hot Encoding and Label Encoding to understand how different categorical encoding techniques affect Linear Regression performance.

📊 Dataset Overview
Source: Kaggle – Ford Car Price Prediction (ford.csv)
Total Records: 17,966
Total Features: 9
Missing Values: 0
Target Variable: price
Minimum Price: £495
Maximum Price: £54,995
Average Price: £12,280
Features Description
Feature	Type	Description
model	Categorical	Ford vehicle model (Fiesta, Focus, Kuga, Mustang, etc.)
year	Numerical	Vehicle registration year (1996–2060)
transmission	Categorical	Gearbox type (Manual, Automatic, Semi-Auto)
mileage	Numerical	Total distance driven in miles
fuelType	Categorical	Fuel category (Petrol, Diesel, Hybrid, Electric, Other)
tax	Numerical	Annual road tax in £
mpg	Numerical	Fuel efficiency in miles per gallon
engineSize	Numerical	Engine displacement in liters

Note: Exploratory Data Analysis revealed a few unusual values, including year = 2060 and engineSize = 0.0. These are discussed in Future Improvements.

🔍 Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed using Pandas, Matplotlib, and Seaborn to understand the dataset and identify important factors affecting used car prices.

Key Insights

1. Price Distribution

Car prices follow a right-skewed distribution.
Most vehicles are priced between £8,999 and £15,299.
Premium models such as Mustang and Edge reach prices of up to £54,995.

2. Strongest Positive Correlations with Price

year (0.64): Newer vehicles generally have higher resale prices.
engineSize (0.41): Vehicles with larger engines tend to be more expensive.
tax (0.41): Higher road tax is associated with higher-priced vehicles.

3. Strongest Negative Correlations with Price

mileage (-0.53): Vehicles with higher mileage generally have lower resale prices.
mpg (-0.35): Higher fuel efficiency is associated with lower prices in this dataset.

4. Categorical Feature Insights

Automatic and Semi-Automatic vehicles generally have higher median prices than manual vehicles.
Hybrid and Diesel vehicles show relatively higher median prices.
Premium and SUV models such as Edge, Mustang, and Kuga are generally more expensive than compact models such as KA and Fiesta.
⚙️ Data Preprocessing & Feature Engineering

Two different preprocessing approaches were implemented to compare the impact of categorical encoding on Linear Regression performance.

Pipeline 1: One-Hot Encoding
Applied pd.get_dummies() to categorical columns:
model
transmission
fuelType
Used drop_first=True to remove one reference category from each categorical feature.
Expanded the feature space from 8 to 34 features.
Applied StandardScaler to the five numerical columns:
year
mileage
tax
mpg
engineSize

Result: 34 features after One-Hot Encoding.

Pipeline 2: Label Encoding
Applied LabelEncoder to the categorical columns:
model
transmission
fuelType
Converted categorical values into numerical integer labels.
Retained the original 8 features.
Applied StandardScaler to all 8 features.

Result: 8 features after Label Encoding.

🧪 Train-Test Split

Both preprocessing pipelines used the same train-test split to ensure a fair comparison.

Training Data: 12,037 samples (67%)
Testing Data: 5,929 samples (33%)
Random State: 42

The training dataset was used to train the Linear Regression models, while the testing dataset was used to evaluate their performance on unseen data.

📈 Model Evaluation & Results

Both models were trained using Scikit-Learn's LinearRegression algorithm.

Performance was evaluated using:

R² Score: Measures how much variation in car prices is explained by the model. Higher values indicate better performance.
Adjusted R² Score: Measures model performance while accounting for the number of input features.
Adjusted R² Calculation

Adjusted R² accounts for the number of predictors and the number of observations.

Adjusted R² = 1 - [(1 - R²) × (n - 1) / (n - p - 1)]

Where:

R² = R² score of the model
n = Number of test samples (5,929)
p = Number of input features
Model Comparison
Experiment	Encoding Method	Features	R² Score	Adjusted R²
Model 1	One-Hot Encoding + StandardScaler	34	0.8397	0.8387
Model 2	Label Encoding + StandardScaler	8	0.7310	0.7307
Key Takeaway

One-Hot Encoding performed significantly better than Label Encoding.

One-Hot Encoding achieved an R² score of 0.8397.
Label Encoding achieved an R² score of 0.7310.
One-Hot Encoding improved the R² score by 0.1087 (10.87 percentage points).

The reason is that model, transmission, and fuelType are nominal categorical variables without any natural numerical ordering.

Label Encoding assigns integer values to these categories, which can introduce artificial relationships between them.

One-Hot Encoding avoids this problem by creating separate binary columns for each category, allowing Linear Regression to learn independent coefficients for different categories.

Conclusion: One-Hot Encoding is a more suitable approach for this dataset when using Linear Regression.

🛠️ Tech Stack
Programming Language: Python 3.13
Data Manipulation: NumPy, Pandas
Data Visualization: Matplotlib, Seaborn
Machine Learning: Scikit-Learn
Algorithms: Linear Regression
Preprocessing: LabelEncoder, StandardScaler
Model Evaluation: R² Score, Adjusted R² Score
📂 Project Structure
text
Ford-Car-Price-Prediction/
│
├── ford-car-price-prediction.ipynb
│   └── Main Jupyter Notebook containing EDA,
│       data preprocessing, and model training.
│
├── ford.csv
│   └── Ford car dataset downloaded from Kaggle.
│
└── README.md
    └── Project documentation.

🚀 How to Run Locally
1. Clone the Repository
bash
git clone https://github.com/<your-username>/<your-repo-name>.git

cd <your-repo-name>

2. Install Dependencies
bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter

3. Download the Dataset
Download ford.csv from Kaggle.
Place the CSV file in the project root directory.
Update the dataset path in the notebook:
python
df = pd.read_csv('ford.csv')

4. Launch Jupyter Notebook
bash
jupyter notebook


Open ford-car-price-prediction.ipynb and run the notebook cells.

🔮 Future Improvements

The following improvements can make the project more accurate and reliable.

1. Data Cleaning

Investigate and correct the unusual year = 2060 value.
Handle records where engineSize = 0.0.
Check for additional outliers and inconsistent values.

2. Preserve Decimal Precision

Avoid converting the entire One-Hot Encoded dataset using astype(int).
Apply integer conversion only to binary dummy columns when necessary.
Preserve decimal values in numerical features such as mpg and engineSize.

3. Prevent Data Leakage

Fit StandardScaler only on the training dataset.
Use fit_transform() on training data.
Use transform() on testing data.
Consider using Scikit-Learn pipelines for a cleaner preprocessing workflow.

4. Advanced Models and Evaluation

Experiment with Ridge Regression and Lasso Regression.
Compare Linear Regression with Random Forest Regressor.
Explore XGBoost for potentially better predictive performance.
Evaluate models using MAE and RMSE alongside R² Score.
🎯 Project Conclusion

This project demonstrates an end-to-end Machine Learning workflow for predicting used Ford car prices.

It covers data exploration, visualization, feature engineering, categorical encoding, feature scaling, model training, and performance evaluation.

The comparison between One-Hot Encoding and Label Encoding highlights the importance of choosing an appropriate categorical encoding technique.

With an R² score of 0.8397, the One-Hot Encoding approach achieved better predictive performance than the Label Encoding approach, explaining approximately 84% of the variation in car prices on the test dataset.

The project provides practical experience in data preprocessing, regression modelling, and evaluating machine learning models using real-world automotive data.
