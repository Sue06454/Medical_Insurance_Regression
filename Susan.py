## ASSIGNMENT 1
##Predicting medical insurance charges using linear regression.

#PART A. Data acquisition and understanding.
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#Load the dataset
df = pd.read_csv("Medical Cost Personal Dataset.csv")

#Display the first 5 observations
print("First 5 observations:")
print(df.head())

#Number of observations and varibales
print("\nShape of dataset:")
print(df.shape)

#Data types
print("\nData types:")
print(df.info())

#Summary statistics and description
print("\nSummary statistics:")
print(df.describe())


#PART B. Data cleaning and preprocessing.
#Misssing values 
print("\nMissing values:")
print(df.isnull().sum())

#Duplicate records
print("Number of duplicate rows:")
print(df.duplicated().sum())
#Remove the duplicates
df = df.drop_duplicates()
print("shape after removing duplicates:", df.shape)

#Outliers
#boxplots for outlier visualization
plt.figure()
sns.boxplot(x = df['bmi'])
plt.title("Boxplot of BMI")
plt.show()

plt.figure()
sns.boxplot(x = df['charges'])
plt.title("Boxplot of Charges")
plt.show()
#IQR method
Q1 = df['bmi'].quantile(0.25)
Q3 = df['bmi'].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
print("BMI lower bound:",lower)
print("BMI upper bound:",upper)

Q1 = df['charges'].quantile(0.25)
Q3 = df['charges'].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
print("Charges lower bound:",lower)
print("Charges upper bound:",upper)

#Encoding categorical variables
df_encoded = pd.get_dummies(df,drop_first=True)
print(df_encoded.head())


#PART C. Exploratory data analysis (EDA)
#Summary statistics
print("\nSummary statistics:")
print(df.describe())

#Histogram of Charges
plt.figure()
sns.histplot(df['charges'], kde=True)
plt.title("Distribution of medical charges")
plt.show()

#Relationship analysis
#Scatter plots
plt.figure()
sns.scatterplot(x=df['age'], y=df['charges'])
plt.title("Age vs Charges")
plt.show()

plt.figure()
sns.scatterplot(x=df['bmi'], y=df['charges'])
plt.title("BMI vs charges")
plt.show()

#Box plot
plt.figure()
sns.boxplot(x=df['smoker'], y=df['charges'])
plt.title("Charges by smoking status")
plt.show()

#Correlation matrix
plt.figure()
sns.heatmap(df_encoded.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation matrix")
plt.show()


#PART D. Linear regression modeling
##section 1: linear regression
from sklearn.linear_model import LinearRegression
X = df_encoded[['smoker_yes']]
y = df_encoded['charges']
model = LinearRegression()
model.fit(X, y)
intercept = model.intercept_
slope = model.coef_[0]
print("Intercept:", intercept)
print("Slope (smoker_yes):", slope)
r_squared = model.score(X, y)
print("R-squared:", r_squared)

##Section 2: Multiple regression
X = df_encoded.drop('charges', axis=1)
y = df_encoded['charges']
model_multiple = LinearRegression()
model_multiple.fit(X, y)
coefficients = pd.DataFrame({
    'Variable': X.columns,
    'Coefficients': model_multiple.coef_
})
print(coefficients)
print("Intercept:", model_multiple.intercept_)
print("R_squared:", model_multiple.score(X, y))

print(X.dtypes)
X = X.astype(float)
import statsmodels.api as sm
X = X.apply(pd.to_numeric)
y = pd.to_numeric(y)
X_sm = sm.add_constant(X)
model_sm = sm.OLS(y, X_sm).fit()
print(model_sm.summary())


#PART E. Model evaluation and assumption
#Computations
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
model =  LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("RMSE:", rmse)
print("MAE:", mae)
print("R^2:", r2)

#Checking regression assumptions
#Homoscedasticity & linearity(residual plot)
residuals = y_test - y_pred
plt.figure()
sns.scatterplot(x=y_pred, y=residuals)
plt.axhline(0)
plt.title("Residual plot")
plt.show()
#Normality check
plt.figure()
sns.histplot(residuals, kde=True)
plt.title("Residual distribution")
plt.show()
#VIF
from statsmodels.stats.outliers_influence import variance_inflation_factor
X_vif = sm.add_constant(X)
vif_data = pd.DataFrame()
vif_data["Variable"] = X_vif.columns
vif_data["VIF"] = [
    variance_inflation_factor(X_vif.values, i)
    for i in range(X_vif.shape[1])
]
print(vif_data)




########################################################THANK YOU:)