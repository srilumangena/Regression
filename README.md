# Regression
Overview

The notebook analyses a country-level "World Happiness" dataset (happiness.csv, about 155 countries). It has two parts:

Q2.1 is exploratory data analysis: it plots every variable against happiness_score.
Q2.2 is predictive modelling: it fits three Kernel Ridge Regression models (linear, quadratic, Gaussian/RBF) to predict happiness_score and compares them.

The dataset has the original happiness-report columns (rank, score, economy, family, health, freedom, generosity, corruption, dystopia residual) plus extra indicators: internet access, cellular subscriptions, budget surplus/deficit, Gini coefficient, GDP per capita, inflation, military expenditure, language, and population.

Part 1 (Q2.1): Exploratory scatter plots

Steps

Import matplotlib, numpy, pandas and csv, then load the CSV with pd.read_csv.
Print the column names.
For each feature, draw data.plot.scatter(x=feature, y='happiness_score') and write a short comment on the visible trend.

Observations recorded

Feature	Trend noted
happiness_rank	Strong linear (expected, since rank is derived from score)
economy	Clear linear, with some outliers
family	Linear
health	Possibly quadratic
freedom	Linear
generosity	Weak/unclear (the notebook guesses "exponential")
corruption	Weak linear
internet_access, cellular_subscriptions	Linear
dystopia_residual	Quadratic-looking
surplus_deficit, gini coefficient, military expenditure	Possibly quadratic
GDP per capita	Logarithmic-like at low values
inflation, population	No visible trend

Conclusion drawn:

Most useful: rank, economy, family, freedom, internet access.
Moderately useful: military expenditure, GDP, Gini, surplus/deficit, cellular, generosity.
Probably useless: population and inflation.
Part 2 (Q2.2): Regression modelling

1. Missing-value check. isnull().sum() shows missing values in:

internet_access_population[%] (3)
familiy_income_gini_coeff (14)
GDP_per_capita[$] (1)
military_expenditures[%] (15)

The code fills internet access, Gini and military expenditure with their column means. It does not fill the single missing GDP value.

2. Preprocessing. The data is reloaded and every column is passed through LabelEncoder. Features are columns 3 to 17 (15 features, from economy to map_reference) and the target is happiness_score. Both are standardised with preprocessing. scale. A Normalizer is also applied to the whole DataFrame, but its output is never used in the models.

3. Train/test split. train_test_split(test_size=0.4, random_state=1) gives 93 training and 62 test samples.

4. Models (all KernelRidge):

Linear: kernel='linear'
Quadratic: kernel='polynomial', degree=2
Gaussian: kernel='rbf'

5. Evaluation. Each model is fitted on the training set and its test-set MSE computed. R² is the mean of cross_val_score(..., scoring='r2') using RepeatedKFold(n_splits=5). A predicted-vs-actual scatter plot is drawn for the linear model.

Results

Model	Test MSE	Mean CV R²
Linear	0.0347	0.954
Quadratic	0.0374	0.958
Gaussian (RBF)	0.0950	0.904

Notebook's conclusion: the linear and quadratic models score about the same on R². Linear has the lowest MSE, so it is preferred. RBF is clearly worse.
