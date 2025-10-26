import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_selection import mutual_info_classif
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib


def load_dataset():

    df = pd.read_csv('survey_lung_cancer.csv')
    print(df.head())

    df['LUNG_CANCER'] = df['LUNG_CANCER'].str.strip()
    df['LUNG_CANCER'] = df['LUNG_CANCER'].map({'YES': 1, 'NO': 0})

    df['GENDER'] = df['GENDER'].str.strip()
    df['GENDER'] = df['GENDER'].map({'MALE': 1, 'FEMALE': 0})

  

    print(df.columns.to_list())
    print(df.info())
    df = df.dropna()

    return df

def correlation_analysis(df, threshold=0.8): 
    n = df.drop(columns=['LUNG_CANCER'], axis=1) 
    corr_matrix = n.corr()
    plt.figure(figsize=(12,10))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f")
    plt.show()

    col_corr = set()
    for i in range(len(corr_matrix.columns)):
        for j in range(i):
            if abs(corr_matrix.iloc[i, j]) > threshold:
                col_corr.add(corr_matrix.columns[i])
    
    print("\nHighly correlated features removed (> {}): {}".format(threshold, col_corr))

    df = df.drop(columns=col_corr)
    print("\nColumns after dropping correlated features:")
    print(df.columns.to_list())

    return df, col_corr

def mutual_information(df,threshold=0.8, top_k=15):

    X = df.drop(columns='LUNG_CANCER',axis=1)
    y= df['LUNG_CANCER']
    mi = mutual_info_classif(X,y,random_state=42)
    mi_series = pd.Series(mi, index=X.columns).sort_values(ascending=False)

    print("\nMutual Information Scores :\n")
    print(mi_series)

    if threshold is not None:
        selected_features = mi_series[mi_series >= threshold].index.tolist()
        print(f"\nFeatures with MI ≥ {threshold}:\n", selected_features)
    else:
        top_features = mi_series.head(top_k).index.tolist()
        print(f"\nTop {top_k} Features:\n", top_features)

    top_plot = mi_series.head(top_k)
    plt.figure(figsize=(12, 6))
    plt.bar(top_plot.index, top_plot.values)
    plt.xticks(rotation=90)
    plt.title('Mutual Information Scores vs Features')
    plt.xlabel('Feature')
    plt.ylabel('Mutual Information Score')
    plt.tight_layout()
    plt.show()

    return X,y,mi_series

def model(X, y, mi_series):
    results = []  # to store accuracy results for each feature subset
    best_acc = 0
    best_model = None
    best_features = None

    for i in range(len(mi_series)):
        selected_features = mi_series.index[:i+1].tolist()
        X_selected = X[selected_features]

        X_train, X_test, y_train, y_test = train_test_split(
            X_selected, y, test_size=0.2, random_state=42
        )

        model = RandomForestClassifier(random_state=42)
        param_grid = {
            'n_estimators': [100, 200, 300,500],
            'max_depth': [None,10, 20, 30, 50]
        }

        ran_search = RandomizedSearchCV(
            model,
            param_distributions=param_grid,
            n_iter=10,
            cv=5,
            random_state=42,
            n_jobs=-1
        )

        ran_search.fit(X_train, y_train)

        # Predictions
        y_train_pred = ran_search.predict(X_train)
        y_test_pred = ran_search.predict(X_test)

        # Accuracy
        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc = accuracy_score(y_test, y_test_pred)

        print(f"\n=== Random Forest with Top {i+1} Features ===")
        print("Selected Features:", list(selected_features))
        print(f"Train Accuracy: {train_acc:.4f}")
        print(f"Test Accuracy:  {test_acc:.4f}")
        print("\nClassification Report (Test Data):\n", classification_report(y_test, y_test_pred))
        print("Confusion Matrix (Test Data):\n", confusion_matrix(y_test, y_test_pred))
        print("-" * 80)

        results.append((i+1, train_acc, test_acc))

        # Save best model
        if test_acc > best_acc:
            best_acc = test_acc
            best_model = ran_search
            best_features = selected_features

    # Plot performance trend
    plt.figure(figsize=(10, 5))
    x_vals = [r[0] for r in results]
    train_vals = [r[1] for r in results]
    test_vals = [r[2] for r in results]
    plt.plot(x_vals, train_vals, label='Train Accuracy', marker='o')
    plt.plot(x_vals, test_vals, label='Test Accuracy', marker='s')
    plt.xlabel("Number of Features")
    plt.ylabel("Accuracy")
    plt.title("Random Forest Accuracy vs Number of Features")
    plt.legend()
    plt.grid(True)
    plt.show()

    print("\n✅ Best Random Forest Model")
    print(f"Best Test Accuracy: {best_acc:.4f}")
    print("Best Selected Features:", best_features)

    return best_model, best_features

def xgb_classifier(X, y, mi_series):
    results = []  # to store accuracy results for each feature subset
    best_acc = 0
    best_model = None
    best_features = None

    for i in range(len(mi_series)):
        selected_features = mi_series.index[:i+1].tolist()
        X_selected = X[selected_features]

        X_train, X_test, y_train, y_test = train_test_split(X_selected, y, test_size=0.2, random_state=42)
    
       

    # Model
        model = XGBClassifier(objective="binary:logistic",eval_metric="logloss",random_state=42)

    # Train
        model.fit(X_train, y_train)

    # Predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)

    # Accuracy
        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc = accuracy_score(y_test, y_test_pred)

        print(f"\n=== XGBOOST with Top {i+1} Features ===")
        print("Selected Features:", list(selected_features))
        print(f"Train Accuracy: {train_acc:.4f}")
        print(f"Test Accuracy:  {test_acc:.4f}")
        print("\nClassification Report (Test Data):\n", classification_report(y_test, y_test_pred))
        print("Confusion Matrix (Test Data):\n", confusion_matrix(y_test, y_test_pred))
        print("-" * 80)

        results.append((i+1, train_acc, test_acc))

        # Save best model
        if test_acc > best_acc:
            best_acc = test_acc
            best_model = model
            best_features = selected_features

    # Plot performance trend
    plt.figure(figsize=(10, 5))
    x_vals = [r[0] for r in results]
    train_vals = [r[1] for r in results]
    test_vals = [r[2] for r in results]
    plt.plot(x_vals, train_vals, label='Train Accuracy', marker='o')
    plt.plot(x_vals, test_vals, label='Test Accuracy', marker='s')
    plt.xlabel("Number of Features")
    plt.ylabel("Accuracy")
    plt.title("XGBOOST Accuracy vs Number of Features")
    plt.legend()
    plt.grid(True)
    plt.show()

    print("\n✅ Best XGBOOST Model")
    print(f"Best Test Accuracy: {best_acc:.4f}")
    print("Best Selected Features:", best_features)
    joblib.dump(best_model, "lung_cancer_ml_model.pkl")
    print("\nModel saved as 'lung_cancer_ml_model.pkl'")

    return best_model, best_features


if __name__ == "__main__":
    df = load_dataset()
    df, col_corr = correlation_analysis(df, threshold=0.8)
    X, y, mi_series = mutual_information(df, threshold=0.8, top_k=15)
    best_model, best_features = model(X, y, mi_series)
    best_model, best_features = xgb_classifier(X, y, mi_series)