import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt
import matplotlib

matplotlib.use('TkAgg')
import seaborn as sns

sns.set_theme(style='darkgrid')
sns.set_palette('viridis')


def dataCleaning(df):
    df = df.copy()

    df.drop(['RowNumber', 'CustomerId', 'Surname'], axis=1, inplace=True)

    df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})

    geography_dummies = pd.get_dummies(df['Geography'], prefix='Geography', drop_first=True)
    df = pd.concat([df.drop('Geography', axis=1), geography_dummies], axis=1)

    return df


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
    # print(df.head(10))

    df_cleaned = dataCleaning(df)
    # print(df_cleaned.head(10))

    # printGeneralStatistic(df)
    # printHistogram(df)
    # printChurnByGender(df)
    # printChurnByCountry(df)
    # printKDECreditScoreByChurn(df)
    # printCorrelationHeatmap(df_cleaned)
    # printBoxplot(df)
    # printSkewness(df)




    X = df_cleaned.drop(columns=['Exited'])
    y = df_cleaned['Exited']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

    model = xgb.XGBClassifier(eval_metric='logloss', random_state=1)
    # # model = LogisticRegression(class_weight='balanced', random_state=1)
    # # model = RandomForestClassifier(class_weight='balanced', random_state=1)
    # # model = GradientBoostingClassifier(random_state=1)
    # # model = DecisionTreeClassifier(random_state=1)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("Model Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    test_indices = X_test.index
    # print('--')
    # print(X_test.index)
    # print('--')
    df_test = df.loc[test_indices, ['CustomerId', 'Surname', 'CreditScore', 'Age', 'Balance']]
    df_test['Churn_Probability'] = y_proba
    df_test['Churn_Predicted'] = ['Yes' if pred == 1 else 'No' for pred in y_pred]
    print(df_test.sort_values(by='Churn_Probability', ascending=False).head(10))


    # custom_user = {
    #     'CreditScore': 709,
    #     'Gender': 0,
    #     'Age': 36,
    #     'Tenure': 7,
    #     'Balance': 0,
    #     'NumOfProducts': 1,
    #     'HasCrCard': 0,
    #     'IsActiveMember': 1,
    #     'EstimatedSalary': 42085.58,
    #     'Geography_Germany': 0,
    #     'Geography_Spain': 0
    # }
    #
    # custom_user = {
    #     'CreditScore': 841,
    #     'Gender': 1,
    #     'Age': 28,
    #     'Tenure': 4,
    #     'Balance': 0,
    #     'NumOfProducts': 2,
    #     'HasCrCard': 1,
    #     'IsActiveMember': 1,
    #     'EstimatedSalary': 179436.6,
    #     'Geography_Germany': 0,
    #     'Geography_Spain': 1
    # }

    custom_user = {
        'CreditScore': 673,
        'Gender': 1,
        'Age': 47,
        'Tenure': 1,
        'Balance': 183579.54,
        'NumOfProducts': 2,
        'HasCrCard': 0,
        'IsActiveMember': 1,
        'EstimatedSalary': 34047.54,
        'Geography_Germany': 1,
        'Geography_Spain': 0
    }

    user_df = pd.DataFrame([custom_user])
    user_pred = model.predict(user_df)[0]
    user_prob = model.predict_proba(user_df)[0][1]

    print("Churn Prediction Report")
    print(f"Prediction: {'Yes' if user_pred == 1 else 'No'}")
    print(f"Churn Probability: {user_prob:.2%}")

    # printModelAnalysis(model, y_proba)


if __name__ == '__main__':
    main()
