from sklearn.datasets import fetch_california_housing
import pandas as pd

data = fetch_california_housing(as_frame=True)
df = data.frame
df.to_csv('C:/docs_personal/docs/mtech docs/semester_3/MLOPs/assignment1/mlops-california-housing/data/raw/housing.csv', index=False)