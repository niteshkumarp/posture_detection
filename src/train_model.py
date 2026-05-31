import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

def train_posture_model(csv_path, model_save_path):
    """
    Trains a Random Forest classifier on landmark data.
    """
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found. Run data_collection.py first.")
        return

    # 1. Load Data
    df = pd.read_csv(csv_path)
    X = df.drop('label', axis=1) # Features (landmarks)
    y = df['label']              # Target (Correct/Incorrect)

    # 2. Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Train Model
    print("Training Random Forest model...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # 4. Evaluate
    y_pred = model.predict(X_test)
    print("\nModel Evaluation:")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # 5. Save Model
    joblib.dump(model, model_save_path)
    print(f"Model saved to {model_save_path}")

if __name__ == "__main__":
    train_posture_model('dataset/landmarks_data.csv', 'src/posture_model.pkl')
