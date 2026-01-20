import numpy as np
import pandas as pd
import seaborn as sns # type: ignore
import matplotlib.pyplot as plt # type: ignore
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report,f1_score,recall_score,precision_score,mean_squared_error,r2_score,mean_absolute_error

from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier,AdaBoostClassifier,GradientBoostingClassifier,VotingRegressor,StackingRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from xgboost import XGBClassifier # type: ignore
import warnings
warnings.filterwarnings('ignore')

df=pd.read_csv("diabetes.csv")

df.isnull().sum()

df.dtypes


df.describe()

target_col=["Outcome"]
feature_cols = df.select_dtypes(include=['int64','float64']).columns.drop(target_col).tolist()

for c in feature_cols:
  df[c].hist(bins=20,figsize=(8,6))
  plt.xlabel(c)
  plt.tight_layout()
  plt.show()


#Handalling Missing and 0 values

mean_gl=df.loc[df['Glucose']!=0,'Glucose'].mean()
df['Glucose']=df['Glucose'].replace(0,mean_gl)

mean_bp=df.loc[df['BloodPressure']!=0,'BloodPressure'].mean()
df['BloodPressure']=df['BloodPressure'].replace(0,mean_bp)

mean_sk=df.loc[df['SkinThickness']!=0,'SkinThickness'].mean()
df['SkinThickness']=df['SkinThickness'].replace(0,mean_sk)

mean_bmi=df.loc[df['BMI']!=0,'BMI'].mean()
df['BMI']=df['BMI'].replace(0,mean_bmi)

median_insulin=df.loc[df['Insulin']!=0,'Insulin'].median()
df['Insulin']=df['Insulin'].replace(0,median_insulin)


#Scaling features
scale=StandardScaler()
df[feature_cols]=scale.fit_transform(df[feature_cols])

X=df.drop(target_col,axis=1)
y=df[target_col]
X_train,X_test,y_train,y_test=train_test_split(
    X,y,
    test_size=0.25,
    random_state=42
)

#Base learner
knn=KNeighborsClassifier()
rf=RandomForestClassifier()
xg=XGBClassifier()
gb=GradientBoostingClassifier()

from sklearn.ensemble import VotingClassifier
voting_classifier=VotingClassifier(
    estimators=[
        ('knn',knn),
        ('rf',rf),
    ],
    voting='hard'
)


from sklearn.ensemble import StackingClassifier
stacking_classifier=StackingClassifier(
    estimators=[
        ('knn',knn),
        ('rf',rf),
    ],
    final_estimator=gb,
    cv=5
)


models={
    "SVM":SVC(),
    "Logistic Regression":LogisticRegression(),
    "KNN":knn,
    "Random Forest":rf,
    "XGBoost":xg,
    "Gradient Boosting":gb,
    "Voting Classifier":voting_classifier,
    "Stacking Classifier":stacking_classifier
}


results=[]
for name,model in models.items():
  model.fit(X_train,y_train)
  y_pred=model.predict(X_test)
  accuracy=accuracy_score(y_test,y_pred)
  prescision=precision_score(y_test,y_pred)
  recall=recall_score(y_test,y_pred)
  f1_scor1=f1_score(y_test,y_pred)
  results.append(
      {
          "Model Name":name,
          "Accuracy":accuracy,
          "Prescision":prescision,
          "Recall":recall,
          "F1 Score":f1_scor1
      }
  )
result=pd.DataFrame(results)
print(result)


from sklearn.model_selection import cross_val_score
model=RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    min_samples_split=2,
    random_state=42
)

cv_score=cross_val_score(
    model,X_train,y_train,cv=5,scoring="accuracy"
)
print(cv_score)
print(cv_score.std())


param_grid={
    'model_n_estimators':[50,100,150,200],
    'model_max_depth':[None,5,10,15],
    'model_min_samples_split':[2,5],
}


Grid_search_cv=GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
    verbose=2
)


param_grid={
    'n_estimators':[50,100,150,200],
    'max_depth':[None,5,10,15],
    'min_samples_split':[2,5],
}

Grid_search_cv=GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
    verbose=2
)

Grid_search_cv.fit(X_train,y_train)

print(-Grid_search_cv.best_score_)
print(Grid_search_cv.best_params_)
best_model_estimator=Grid_search_cv.best_estimator_
best_model_estimator.fit(X_train,y_train)
y_pred=best_model_estimator.predict(X_test)
accuracy=accuracy_score(y_test,y_pred)
print(accuracy)

import pickle
filename="model.pkl"
with open(filename,'wb') as file:
  pickle.dump(best_model_estimator,file)