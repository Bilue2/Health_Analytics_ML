# CDC Diabetes Health Indicators - Data Documentation

## Project Data

- **Source:** CDC Behavioral Risk Factor Surveillance System (BRFSS), 2015 annual survey
- **Acquisition:** Official CDC SAS Transport/XPT archive
- **Source URL:** https://www.cdc.gov/brfss/annual_data/2015/files/LLCP2015XPT.zip
- **Final observations:** Approximately 190,570
- **Final variables:** 22
- **Storage format:** Apache Parquet

The project does not rely on the pre-built UCI CSV mirror. It downloads the official CDC BRFSS archive and reads only the 22 survey variables needed for the data product.

## Data Product Structure

The cleaned dataset contains 21 predictors and one diabetes target.

| Variable | Type | Description |
|---|---|---|
| Diabetes_012 | Target | 0 = no diabetes, 1 = prediabetes, 2 = diabetes |
| HighBP | Categorical | High blood pressure indicator |
| HighChol | Categorical | High cholesterol indicator |
| CholCheck | Categorical | Cholesterol check in the past five years |
| BMI | Numeric | Body mass index |
| Smoker | Categorical | Smoking indicator |
| Stroke | Categorical | History of stroke |
| HeartDiseaseorAttack | Categorical | Heart disease or heart attack history |
| PhysActivity | Numeric | Physical activity measure |
| Fruits | Numeric | Fruit servings consumed per day |
| Veggies | Numeric | Vegetable servings consumed per day |
| HvyAlcoholConsump | Categorical | Heavy alcohol consumption indicator |
| AnyHealthcare | Categorical | Healthcare coverage/access indicator |
| NoDocbcCost | Categorical | Unable to see a doctor because of cost |
| GenHlth | Ordinal | General health rating, 1 = excellent to 5 = poor |
| MentHlth | Numeric | Poor mental health days in the past 30 days |
| PhysHlth | Numeric | Poor physical health days in the past 30 days |
| DiffWalk | Categorical | Difficulty walking or climbing stairs |
| Sex | Categorical | Survey sex indicator |
| Age | Numeric | Age, top-coded at 80+ |
| Education | Ordinal | Education category |
| Income | Numeric | Income category midpoint |

## Acquisition and Processing Workflow

1. Download the official CDC BRFSS 2015 ZIP archive.
2. Extract the SAS Transport/XPT file.
3. Select the required survey variables.
4. Recoded CDC special and missing values where applicable.
5. Engineered the cleaned target and predictor fields.
6. Wrote the resulting dataset to `health/data/health_indicators.parquet`.
7. Exposed the data through the `health.load()` package interface.

## Modeling Uses

- Binary and multiclass diabetes classification
- High blood pressure classification
- BMI regression
- Physical health regression
- Polynomial feature analysis
- Feature reduction with PCA and feature selection
- K-nearest-neighbor and ensemble model comparison

## Evaluation Methods

- Train/test splitting
- Stratified cross-validation
- Five-fold cross-validation
- Grid search
- Accuracy and macro-F1 for classification
- MSE and RMSE for regression
- Majority-class baseline comparisons
- Held-out test-set evaluation

## Limitations

- The observations are from a survey and should not be treated as a randomized clinical sample.
- BRFSS variables may contain self-reporting bias.
- Cross-sectional survey data supports associations, not causation.
- Age is top-coded at 80+, and income is represented through category-derived values.
- Models are for portfolio and educational use and are not medical diagnosis systems.
- Cleaning and source descriptions should be verified against CDC documentation before operational use.

## References

- CDC BRFSS 2015: https://www.cdc.gov/brfss/annual_data/annual_2015.html
- Direct archive: https://www.cdc.gov/brfss/annual_data/2015/files/LLCP2015XPT.zip
- UCI reference dataset: https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators
