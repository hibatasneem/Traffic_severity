import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

def load_data(path):
    df = pd.read_csv(path)
    return df

def preprocess(df, save_path=None):
    # Basic cleaning: drop columns with all nulls, strip column names
    df = df.copy()
    df.columns = [c.strip().replace(' ', '_') for c in df.columns]
    # Identify target
    if 'Accident_severity' not in df.columns:
        raise ValueError('Dataset must contain Accident_severity column')
    X = df.drop(columns=['Accident_severity'])
    y = df['Accident_severity']
    # Separate numerical and categorical
    num_cols = X.select_dtypes(include=['int64','float64']).columns.tolist()
    cat_cols = X.select_dtypes(include=['object','category','bool']).columns.tolist()
    # Simple pipelines
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse=False))
    ])
    preprocessor = ColumnTransformer([
        ('num', num_pipeline, num_cols),
        ('cat', cat_pipeline, cat_cols)
    ], remainder='drop')
    X_transformed = preprocessor.fit_transform(X)
    # Label encode target
    le = LabelEncoder()
    y_enc = le.fit_transform(y.astype(str))
    if save_path:
        # save processed as numpy + encoder
        import numpy as np
        np.savez_compressed(save_path, X=X_transformed, y=y_enc)
        joblib.dump(preprocessor, save_path.replace('.npz','.preprocessor.pkl'))
        joblib.dump(le, save_path.replace('.npz','.label_encoder.pkl'))
    return X_transformed, y_enc, preprocessor, le