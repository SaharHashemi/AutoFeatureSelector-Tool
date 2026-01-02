
import pandas as pd
import numpy as np
from sklearn.feature_selection import SelectKBest, chi2, SelectFromModel
from sklearn.linear_model import LassoCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

def auto_feature_selector(dataset_path, target_column, k=10):
    df = pd.read_csv(dataset_path)
    threshold = len(df) * 0.5
    df = df.dropna(thresh=threshold, axis=1)

    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].fillna(df[col].mode()[0])
        else:
            df[col] = df[col].fillna(df[col].mean())

    X = df.drop(columns=[target_column])
    y = df[target_column]

    for col in X.select_dtypes(include=['object']).columns:
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))

    if y.dtype == 'object':
        y = LabelEncoder().fit_transform(y.astype(str))

    selected_features = {}

    # Pearson Correlation
    cor = df.corr(numeric_only=True)[target_column].abs().sort_values(ascending=False)
    selected_features['Pearson'] = cor.index[1:k+1].tolist()

    # Chi2
    chi2_selector = SelectKBest(score_func=chi2, k=k)
    chi2_selector.fit(X, y)
    chi2_support = chi2_selector.get_support()
    selected_features['Chi2'] = X.loc[:, chi2_support].columns.tolist()

    # Fast Embedded using SelectFromModel with RandomForest
    sfm = SelectFromModel(RandomForestClassifier(n_estimators=50))
    sfm.fit(X, y)
    selected_features['FastEmbedded_RF'] = X.columns[sfm.get_support()].tolist()[:k]

    # Embedded (Lasso)
    model_lasso = LassoCV(cv=5)
    model_lasso.fit(X, y)
    importance = np.abs(model_lasso.coef_)
    embedded = pd.Series(importance, index=X.columns).sort_values(ascending=False)
    selected_features['Embedded'] = embedded.head(k).index.tolist()

    # Random Forest
    rf = RandomForestClassifier(n_estimators=100)
    rf.fit(X, y)
    importances = pd.Series(rf.feature_importances_, index=X.columns)
    selected_features['RandomForest'] = importances.sort_values(ascending=False).head(k).index.tolist()

    return selected_features

if __name__ == '__main__':
    results = auto_feature_selector('fifa19.csv', target_column='Overall', k=10)
    for method, features in results.items():
        print(f"{method} selected features: {features}")
