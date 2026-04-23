import matplotlib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
matplotlib.use('TkAgg')
import seaborn as sns

sns.set_theme(style='darkgrid')
sns.set_palette('viridis')
import xgboost as xgb

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn import metrics

import joblib


def printModelAnalysis(model, y_proba):
    fig, axs = plt.subplots(1, 2, figsize=(15, 5))

    xgb.plot_importance(model, ax=axs[0])
    axs[0].set_title("XGBoost - Feature Importance")

    axs[1].hist(y_proba, bins=20, color='skyblue', edgecolor='black')
    axs[1].set_title("Histogram of Churn Probabilities")
    axs[1].set_xlabel("Churn Probability")
    axs[1].set_ylabel("Number of Customers")
    axs[1].grid(True)

    plt.tight_layout()
    plt.show()


def printGeneralStatistic(df):
    g_labels = ['Male', 'Female']
    c_labels = ['No', 'Yes']

    g_values = df['Gender'].value_counts()
    c_values = df['Exited'].value_counts()

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    axes[0].pie(g_values, labels=g_labels, autopct='%1.1f%%',
                startangle=90, wedgeprops=dict(width=0.4))
    axes[0].set_title("Customer Gender (Male/Female), %")

    axes[1].pie(c_values, labels=c_labels, autopct='%1.1f%%',
                startangle=90, wedgeprops=dict(width=0.4))
    axes[1].set_title("Customer Churn (Stayed/Churned), %")

    fig.suptitle("Gender and Churn Distributions", fontsize=16, weight='bold')

    plt.show()


def printHistogram(df):
    stayed_scores = df['CreditScore'][df['Exited'] == 0]
    churned_scores = df['CreditScore'][df['Exited'] == 1]

    plt.figure(figsize=(8, 5))

    plt.hist(stayed_scores, bins=20, color='skyblue', edgecolor='black', alpha=0.7, label='Stayed')

    plt.hist(churned_scores, bins=20, color='lightcoral', edgecolor='black', alpha=0.7, label='Churned')

    plt.xlabel('CreditScore')
    plt.ylabel('Number of Customers')
    plt.title('Distribution of Credit Score by Churn')
    plt.legend()
    plt.show()


def printChurnByGender(df):
    gender_churn = df.groupby(["Gender", "Exited"]).size().unstack()

    male_values = gender_churn.loc["Male"]
    female_values = gender_churn.loc["Female"]

    print(df["Exited"][df["Exited"] == 0].groupby(by=df["Gender"]).count())
    print(df["Exited"][df["Exited"] == 1].groupby(by=df["Gender"]).count())

    labels = ["Stayed", "Churned"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    axes[0].pie(male_values, labels=labels, autopct='%1.1f%%',
                startangle=90, wedgeprops=dict(width=0.4),
                colors=["skyblue", "lightcoral"])
    axes[0].set_title("Male")

    axes[1].pie(female_values, labels=labels, autopct='%1.1f%%',
                startangle=90, wedgeprops=dict(width=0.4),
                colors=["lightgreen", "orange"])
    axes[1].set_title("Female")

    fig.suptitle("Churn Distribution by Gender", fontsize=16, weight='bold')
    plt.show()


def printChurnByCountry(df):
    churn_labels = df['Exited'].unique()
    contract_labels = df['Geography'].unique()

    counts = []
    for c in contract_labels:
        counts.append(df[df['Geography'] == c]['Exited'].value_counts().values)

    counts = np.array(counts)

    x = np.arange(len(churn_labels))
    width = 0.2
    fig, ax = plt.subplots(figsize=(7, 5))

    for i, contract in enumerate(contract_labels):
        ax.bar(x + i * width, counts[i], width, label=contract)

    ax.set_xticks(x + width * (len(contract_labels) - 1) / 2)
    ax.set_xticklabels(['Stayed', 'Churned'])
    ax.set_ylabel('Number of Customers')
    ax.set_xlabel('Churn')
    ax.set_title("Customer contract distribution")
    ax.legend(title='Contract')
    plt.show()


def printKDECreditScoreByChurn(df):
    sns.set_context("paper", font_scale=1.1)

    ax = sns.kdeplot(df.CreditScore[(df["Exited"] == 0)],
                     color="Red", fill=True)
    ax = sns.kdeplot(df.CreditScore[(df["Exited"] == 1)],
                     ax=ax, color="Blue", fill=True)

    ax.legend(["Not Churn", "Churn"], loc='upper right')
    ax.set_ylabel('Density')
    ax.set_xlabel('CreditScore')
    ax.set_title('Distribution of Credit Score by churn')
    plt.show()


def printCorrelationHeatmap(df):
    print(df.corr()['Exited'].sort_values(ascending=False))
    plt.figure(figsize=(20, 17))
    corr = df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    ax = sns.heatmap(corr, mask=mask, xticklabels=corr.columns, yticklabels=corr.columns, annot=True, linewidths=.2,
                     cmap='coolwarm', vmin=-1, vmax=1)
    plt.show()


def printBoxplot(df):
    sns.boxplot(
        data=df,
        x="Exited",
        y="CreditScore",
        hue="Exited",
        palette=["red", "blue"],
        legend=False
    )
    plt.title("Boxplot of CreditScore by Exited")
    plt.show()


def printSkewness(df):
    plt.figure(figsize=(8, 5))

    sns.histplot(df['EstimatedSalary'], bins=20, color="skyblue", alpha=0.6)
    sns.kdeplot(df['EstimatedSalary'], color="red", linewidth=2)

    plt.title("Distribution of EstimatedSalary")
    plt.xlabel("EstimatedSalary")
    plt.ylabel("Count")
    plt.show()

    print("Skewness: %f" % df['EstimatedSalary'].skew())


def main():
    df = pd.read_csv('dataset/Churn_Modelling.csv')

    print(df.head(10))
    print(df.info())
    print(df.isnull().sum())




    # printGeneralStatistic(df)
    # printHistogram(df)
    # printChurnByGender(df)
    # printChurnByCountry(df)
    # printKDECreditScoreByChurn(df)
    # printCorrelationHeatmap(df_cleaned)
    # printBoxplot(df)
    # printSkewness(df)



    X = df.drop(columns=['CustomerId', 'RowNumber', 'Exited'])
    y = df['Exited']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1
    )

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, make_column_selector(dtype_include="number")),
        ("cat", categorical_pipeline, make_column_selector(dtype_include="object"))
    ])

    pipeline = Pipeline([
        ("preprocess", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    print("Accuracy:", metrics.accuracy_score(y_test, y_pred))
    print("F1:", metrics.f1_score(y_test, y_pred))
    print("ROC-AUC:", metrics.roc_auc_score(y_test, y_proba))










    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=1)

    scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy")

    print("CV scores:", scores)
    print("Mean:", scores.mean())

    params = {
        "classifier__C": [0.1, 1, 10],
        "classifier__penalty": ["l2"],
        "classifier__solver": ["liblinear"]
    }

    grid = GridSearchCV(pipeline, param_grid=params, cv=5, scoring="accuracy")
    grid.fit(X_train, y_train)

    print("Best parameters:", grid.best_params_)
    print("Best score:", grid.best_score_)

    joblib.dump(grid.best_estimator_, "model.pkl")

    model_loaded = joblib.load("model.pkl")
    y_pred_loaded = model_loaded.predict(X_test)

    print("Loaded model accuracy:",
          metrics.accuracy_score(y_test, y_pred_loaded))





    custom_user = {
        'Surname': 'Test',
        'CreditScore': 673,
        'Gender': 'Male',
        'Age': 47,
        'Tenure': 1,
        'Balance': 183579.54,
        'NumOfProducts': 2,
        'HasCrCard': 0,
        'IsActiveMember': 1,
        'EstimatedSalary': 34047.54,
        'Geography': 'Germany'
    }

    user_df = pd.DataFrame([custom_user])

    user_pred = pipeline.predict(user_df)[0]
    user_prob = pipeline.predict_proba(user_df)[0][1]

    print("Churn Prediction Report")
    print("Prediction:", "Yes" if user_pred == 1 else "No")
    print(f"Probability: {user_prob:.2%}")


if __name__ == '__main__':
    main()


