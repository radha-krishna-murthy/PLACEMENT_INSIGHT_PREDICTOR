import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

class PlacementPredictor:
    def __init__(self):
        self.model = LogisticRegression(random_state=42)
        self.scaler = StandardScaler()
        self.is_trained = False
        
    def load_and_prepare_data(self, csv_file_path):
        """Load and prepare the dataset for training"""
        try:
            # Load the dataset
            df = pd.read_csv(csv_file_path)
            print(f"Dataset loaded successfully. Shape: {df.shape}")
            print(f"Columns: {list(df.columns)}")
            
            # Display basic info about the dataset
            print("\nDataset Info:")
            print(df.info())
            print("\nFirst few rows:")
            print(df.head())
            
            return df
        except Exception as e:
            print(f"Error loading dataset: {e}")
            return None
    
    def train_model(self, df, target_column='PlacementStatus'):
        """Train the logistic regression model"""
        try:
            # Separate features and target
            if target_column in df.columns:
                X = df.drop(columns=[target_column])
                y = df[target_column]
            else:
                # If no target column specified, assume last column is target
                X = df.iloc[:, :-1]
                y = df.iloc[:, -1]
            
            # Handle categorical variables (simple encoding for demo)
            X = pd.get_dummies(X, drop_first=True)
            
            # Split the data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Scale the features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Train the model
            self.model.fit(X_train_scaled, y_train)
            
            # Make predictions and evaluate
            y_pred = self.model.predict(X_test_scaled)
            accuracy = accuracy_score(y_test, y_pred)
            
            print(f"\nModel trained successfully!")
            print(f"Accuracy: {accuracy:.4f}")
            print(f"\nClassification Report:")
            print(classification_report(y_test, y_pred))
            
            self.is_trained = True
            
            # Save the model and scaler
            joblib.dump(self.model, 'placement_model.pkl')
            joblib.dump(self.scaler, 'placement_scaler.pkl')
            joblib.dump(list(X.columns), 'feature_columns.pkl')
            
            print(f"\nModel saved successfully!")
            return True
            
        except Exception as e:
            print(f"Error training model: {e}")
            return False
    
    def load_trained_model(self):
        """Load pre-trained model and scaler"""
        try:
            self.model = joblib.load('placement_model.pkl')
            self.scaler = joblib.load('placement_scaler.pkl')
            self.feature_columns = joblib.load('feature_columns.pkl')
            self.is_trained = True
            print("Pre-trained model loaded successfully!")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def predict_placement(self, input_data):
        """Predict placement probability for given input"""
        if not self.is_trained:
            return None, "Model not trained yet"
        
        try:
            # Convert input to DataFrame
            input_df = pd.DataFrame([input_data])
            
            # Handle categorical variables (same as training)
            input_df = pd.get_dummies(input_df, drop_first=True)
            
            # Ensure all training features are present
            for col in self.feature_columns:
                if col not in input_df.columns:
                    input_df[col] = 0
            
            # Reorder columns to match training data
            input_df = input_df[self.feature_columns]
            
            # Scale the input
            input_scaled = self.scaler.transform(input_df)
            
            # Make prediction
            probability = self.model.predict_proba(input_scaled)[0]
            prediction = self.model.predict(input_scaled)[0]
            
            # Get placement probability (assuming class 1 is "placed")
            placement_probability = probability[1] if len(probability) > 1 else probability[0]
            
            return prediction, placement_probability
            
        except Exception as e:
            return None, f"Prediction error: {e}"

# Example usage and testing
if __name__ == "__main__":
    predictor = PlacementPredictor()
    
    # You can uncomment and modify this section when you provide the dataset
    # df = predictor.load_and_prepare_data('your_dataset.csv')
    # if df is not None:
    #     predictor.train_model(df)
    
    print("Placement Predictor initialized successfully!")
