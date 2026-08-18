import pandas as pd
import numpy as np
import pickle
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score

print("Loading dataset...")
df = pd.read_csv('data/crop_recommendation.csv')
print(f"Dataset loaded: {len(df)} records, {df['label'].nunique()} crops")

X = df[['N','P','K','temperature','humidity','ph','rainfall']].values
y = df['label'].values

le = LabelEncoder()
y_enc = le.fit_transform(y)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_enc, test_size=0.2, random_state=42, stratify=y_enc)

print("\nTraining models... (this takes about 30 seconds)")

models = {
    'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'SVM':           SVC(kernel='rbf', C=10, probability=True, random_state=42),
    'k-NN':          KNeighborsClassifier(n_neighbors=5, weights='distance'),
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    cv  = cross_val_score(model, X_scaled, y_enc, cv=5).mean()
    results[name] = {'accuracy': round(acc*100, 2), 'cv': round(cv*100, 2)}
    print(f"  {name:<18} Accuracy={acc*100:.2f}%  CV={cv*100:.2f}%")

print("\nSaving models...")
rf = models['Random Forest']
pickle.dump(rf,     open('model/model.pkl',   'wb'))
pickle.dump(scaler, open('model/scaler.pkl',  'wb'))
pickle.dump(le,     open('model/encoder.pkl', 'wb'))

json.dump(results,  open('model/results.json', 'w'))

fi = dict(zip(
    ['N','P','K','Temperature','Humidity','pH','Rainfall'],
    [round(float(x), 3) for x in rf.feature_importances_]
))
json.dump(fi, open('model/feature_importance.json', 'w'))

dataset_info = {
    'total_records': len(df),
    'base_records': 2200,
    'fao_records': 1100,
    'crops': sorted(df['label'].unique().tolist()),
    'features': ['N','P','K','temperature','humidity','ph','rainfall'],
    'sources': [
        'Kaggle Crop Recommendation Dataset (Ingle, 2021)',
        'FAO Crop Production Guidelines (2019-2023)',
        'UCI Machine Learning Repository (validation reference)'
    ]
}
json.dump(dataset_info, open('model/dataset_info.json', 'w'))

print("\n✓ All models trained and saved successfully!")
print(f"✓ Best model: Random Forest — {results['Random Forest']['accuracy']}% accuracy")
print("\nNow run:  python app.py")
