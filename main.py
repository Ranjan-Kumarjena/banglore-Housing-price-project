from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import joblib
import pandas as pd
from sklearn.metrics import root_mean_squared_error
import numpy as np
from sklearn.model_selection import cross_val_score


# --- load data (example) ---
df = pd.read_csv("Bengaluru_House_Data.csv") 
#----EDA(Explore Data Analisys)
print(df.describe)# it is used to summerize the statistical data
print(df.info)# find which types of object will be there 
print(df.head())# first 5 rows 
print(df.tail())# last 5 rows
print(df.isnull().sum())# find the null value of all column
# adjust path
target_col = "price" # replace with your target
df = df.dropna(subset=[target_col])
X = df.drop(columns=[target_col])# Feature 
y = df[target_col]#it is the labeld

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- detect column types ---
numeric_cols = X_train.select_dtypes(include=["number"]).columns.tolist()
cat_cols = X_train.select_dtypes(include=["object","category","bool"]).columns.tolist()

# --- basic preprocessors ---
num_pipe = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler())
])

cat_pipe = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),# this is th emode
    ("ohe", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", num_pipe, numeric_cols),
    ("cat", cat_pipe, cat_cols)
], remainder="drop")

# --- full pipeline --- choose  model and train it 
rnf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1)  # use n_jobs=1 in some environments
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", rnf)
])

pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)
# rmse = root_mean_squared_error(y_test, y_pred)
# print(f"Random Forest RMSE: {rmse:.4f}")
forest_rmse =-cross_val_score(
    pipeline,
    X_train,
    y_train,
    scoring="neg_root_mean_squared_error",
    cv=10)
print(pd.Series(forest_rmse).describe())
 



# rnf_pred=rnf.predict(pipeline)
# forest_rmse=root_mean_squared_error(y,rnf_pred)
# print("Random forest RMSE:",forest_rmse)


# --- save the whole pipeline ---
joblib.dump(pipeline, "rnf_pipe.joblib")             # small models: no compression
# or with compression:
joblib.dump(pipeline, "rnf_pipe.joblib", compress=3) # compress: 0..9 (higher = smaller file slower save/load)

# --- load later and predict ---
loaded = joblib.load("rnf_pipe.joblib")
preds = loaded.predict(X_test.iloc[:5])
print(preds)
print("Actual :",y_test.iloc[:5].values)
print("predicted",preds)
print(df)

new_data=pd.read_csv("Bengaluru_House_Data.csv")
predictions=loaded.predict(new_data)

new_data["price"]=predictions
new_data.to_csv("output.csv",index=False)
print("Inference is complete Enjoy !")
