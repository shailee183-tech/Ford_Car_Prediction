🚗 Ford Car Price Prediction

!Python !Scikit-Learn !Pandas !Dataset

An end-to-end Machine Learning regression project that analyzes 17,966 used Ford car listings and predicts resale prices based on vehicle specifications, mileage, fuel efficiency, and road tax.

This project also compares One-Hot Encoding and Label Encoding to understand how categorical encoding techniques affect Linear Regression performance.

📊 Dataset Overview
Source: Kaggle – Ford Car Price Prediction (ford.csv)
Total Records: 17,966
Total Columns: 9
Missing Values: 0
Target Variable: price
Minimum Price: £495
Maximum Price: £54,995
Average Price: £12,280
Features Description
Feature	Type	Description
model	Categorical	Ford vehicle model
year	Numerical	Vehicle registration year
transmission	Categorical	Gearbox type
mileage	Numerical	Total distance driven in miles
fuelType	Categorical	Fuel category
tax	Numerical	Annual road tax
mpg	Numerical	Fuel efficiency
engineSize	Numerical	Engine displacement in liters

Note: EDA identified unusual values such as year = 2060 and engineSize = 0.0.

🔍 Exploratory Data Analysis (EDA)

EDA was performed using Pandas, Matplotlib, and Seaborn to understand the dataset and identify factors affecting used car prices.

1. Price Distribution
Car prices follow a right-skewed distribution.
Most vehicles are priced between £8,999 and £15,299.
Premium models such as Mustang and Edge reach prices of up to £54,995.
2. Positive Correlation with Price
Year (0.64): Newer vehicles generally have higher resale prices.
Engine Size (0.41): Larger engines tend to be associated with higher prices.
Tax (0.41): Higher road tax is associated with higher-priced vehicles.
3. Negative Correlation with Price
Mileage (-0.53): Higher mileage generally reduces resale value.
MPG (-0.35): Higher fuel efficiency is associated with lower prices in this dataset.
4. Categorical Insights
Automatic and Semi-Automatic vehicles generally have higher median prices.
Hybrid and Diesel vehicles show relatively higher median prices.
Models such as Edge, Mustang, and Kuga are generally more expensive than KA and Fiesta.
⚙️ Data Preprocessing & Feature Engineering

Two preprocessing approaches were implemented to compare the impact of categorical encoding on Linear Regression performance.

Pipeline 1: One-Hot Encoding
Applied pd.get_dummies() to categorical columns:
model
transmission
fuelType
Used drop_first=True to remove one reference category from each categorical feature.
Expanded the feature space from 8 to 34 features.
Applied StandardScaler to five numerical columns:
year
mileage
tax
mpg
engineSize

Final Features: 34

Pipeline 2: Label Encoding
Applied LabelEncoder to categorical columns:
model
transmission
fuelType
Converted categorical values into numerical integer labels.
Retained the original 8 features.
Applied StandardScaler to all 8 features.

Final Features: 8

🧪 Train-Test Split

Both preprocessing pipelines used the same train-test split to ensure a fair comparison.

Training Data: 12,037 samples (67%)
Testing Data: 5,929 samples (33%)
Random State: 42

The training dataset was used to train the Linear Regression models, while the testing dataset was used to evaluate performance on unseen data.

📈 Model Evaluation & Results

Both models were trained using Scikit-Learn's LinearRegression algorithm.

Evaluation Metrics
R² Score: Measures how much variation in car prices is explained by the model.
Adjusted R² Score: Evaluates model performance while accounting for the number of input features.
Adjusted R² Calculation

Adjusted R² = 1 - [(1 - R²) × (n - 1) / (n - p - 1)]

Where:

R² = R² score of the model
n = Number of test samples (5,929)
p = Number of input features
Model Comparison
Model	Encoding Method	Features	R² Score	Adjusted R²
Model 1	One-Hot Encoding + StandardScaler	34	0.8397	0.8387
Model 2	Label Encoding + StandardScaler	8	0.7310	0.7307
Key Takeaway

One-Hot Encoding performed significantly better than Label Encoding.

One-Hot Encoding achieved an R² score of 0.8397.
Label Encoding achieved an R² score of 0.7310.
One-Hot Encoding improved the R² score by 0.1087 (10.87 percentage points).

The reason is that model, transmission, and fuelType are nominal categorical variables without any natural numerical ordering.

Label Encoding assigns integer values to these categories, introducing artificial numerical relationships.

One-Hot Encoding avoids this issue by creating separate binary columns for each category.

Conclusion: One-Hot Encoding is more suitable for this dataset when using Linear Regression.

🛠️ Tech Stack
Programming Language: Python 3.13
Data Manipulation: NumPy, Pandas
Data Visualization: Matplotlib, Seaborn
Machine Learning: Scikit-Learn
Algorithm: Linear Regression
Preprocessing: LabelEncoder, StandardScaler
Evaluation: R² Score, Adjusted R² Score
📂 Project Structure
text
Ford-Car-Price-Prediction/
│
├── ford-car-price-prediction.ipynb
│
├── ford.csv
│
└── README.md

ford-car-price-prediction.ipynb – Main notebook containing EDA, preprocessing, and model training.
ford.csv – Ford car dataset downloaded from Kaggle.
README.md – Project documentation.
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
1. Data Cleaning
Investigate and correct the unusual year = 2060 value.
Handle records where engineSize = 0.0.
Check for additional outliers and inconsistent values.
2. Preserve Decimal Precision
Avoid converting the entire One-Hot Encoded dataset using astype(int).
Apply integer conversion only to binary dummy columns when necessary.
Preserve decimal values in mpg and engineSize.
3. Prevent Data Leakage
Fit StandardScaler only on the training dataset.
Use fit_transform() on training data.
Use transform() on testing data.
Implement Scikit-Learn pipelines for cleaner preprocessing.
4. Advanced Models and Evaluation
Experiment with Ridge and Lasso Regression.
Compare Linear Regression with Random Forest Regressor.
Explore XGBoost for potentially better performance.
Evaluate models using MAE and RMSE alongside R² Score.
🎯 Project Conclusion

This project demonstrates an end-to-end Machine Learning workflow for predicting used Ford car prices.

It covers:

Exploratory Data Analysis
Data Visualization
Data Preprocessing
Feature Engineering
Categorical Encoding
Feature Scaling
Linear Regression
Model Evaluation

The comparison between One-Hot Encoding and Label Encoding highlights the importance of selecting an appropriate categorical encoding technique.

With an R² score of 0.8397, One-Hot Encoding achieved better predictive performance than Label Encoding, explaining approximately 84% of the variation in car prices on the test dataset.

This project provides practical experience in data preprocessing, regression modelling, and evaluating Machine Learning models using real-world automotive data.
