# predict.py
import sys
import pickle
import numpy as np

def load_model():
    with open('model/house_model.pkl', 'rb') as f:
        data = pickle.load(f)
    return data['model'], data['scaler'], data['label_encoder'], data['feature_columns']

if __name__ == "__main__":
    if len(sys.argv) != 7:
        print("Usage: python predict.py <area> <bedrooms> <bathrooms> <age> <parking> <location>")
        sys.exit(1)
    
    area = float(sys.argv[1])
    bedrooms = int(sys.argv[2])
    bathrooms = int(sys.argv[3])
    age = int(sys.argv[4])
    parking = int(sys.argv[5])
    location = sys.argv[6]
    
    model, scaler, le, features = load_model()
    
    try:
        loc_enc = le.transform([location])[0]
    except ValueError:
        print(f"Location '{location}' not recognized. Available: {le.classes_.tolist()}")
        sys.exit(1)
    
    features = np.array([[area, bedrooms, bathrooms, age, parking, loc_enc]])
    features_scaled = scaler.transform(features)
    pred = model.predict(features_scaled)[0]
    print(f"Predicted Price: ${pred:,.2f}")