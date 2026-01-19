import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
import os

df = pd.read_csv('data/policies.csv')
df['payment_freq'] = LabelEncoder().fit_transform(df['payment_freq'])

X = df[['premium', 'payment_freq', 'total_claims']]
y = df['lapsed']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
clf = RandomForestClassifier()
clf.fit(X_train, y_train)

os.makedirs('models', exist_ok=True)
joblib.dump(clf, 'models/lapse_model.pkl')
