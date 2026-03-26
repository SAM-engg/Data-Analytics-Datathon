from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
import joblib
import pandas as pd

df=pd.read_csv('movie_metadata.csv')
print(df.head())

# categorical columns
cat_cols = df.select_dtypes(include='object').columns
for col in cat_cols:
    if df[col].isnull().sum() > 0:
        mode_val = df[col].mode()
        if not mode_val.empty:
            df[col] = df[col].fillna(mode_val[0])
        else:
            df[col] = df[col].fillna("Unknown")

# numerical columns
num_cols = df.select_dtypes(include=['int64', 'float64']).columns
for col in num_cols:
    if df[col].isnull().sum() > 0:
        df[col] = df[col].fillna(df[col].median())

print(df.isnull().sum())

le=LabelEncoder()
label_columns=["genres", "content_rating","language", "imdb_score"]
for col in label_columns:
    df[col]=le.fit_transform(df[col])

features = [
    'budget',
    'gross',
    'num_voted_users',
    'duration',
    'num_critic_for_reviews',
    'num_user_for_reviews',
    'movie_facebook_likes',
    'cast_total_facebook_likes',
    'genres',
    'content_rating',
    'language'
]

df['hit'] = df['imdb_score'].apply(lambda x: 1 if x >= 7 else 0)

x=df[features]
y=df['hit']

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,  random_state=42)
scaler=StandardScaler()
x_train=scaler.fit_transform(x_train)
x_test=scaler.fit_transform(x_test)

log_reg=LogisticRegression(class_weight='balanced', max_iter=1000)
log_reg.fit(x_train,y_train)
y_pred=log_reg.predict(x_test)
print("classification report of logistic regression: ", classification_report(y_test, y_pred))
print("Confusion matrix of logistic regression: ", confusion_matrix(y_test, y_pred))

knn_model=KNeighborsClassifier(n_neighbors=5)
knn_model.fit(x_train,y_train)
y_pred_knn=knn_model.predict(x_test)
print("classification report of KNN: ", classification_report(y_test, y_pred_knn))
print("Confusion matrix of KNN: ", confusion_matrix(y_test, y_pred_knn))


joblib.dump(log_reg, r"models/log_reg_model.pkl")
joblib.dump(knn_model, r"models/knn_model.pkl")
joblib.dump(scaler, r"models/scaler.pkl")

trained_columns = x.columns

joblib.dump(list(trained_columns), "models/trained_columns.pkl")

