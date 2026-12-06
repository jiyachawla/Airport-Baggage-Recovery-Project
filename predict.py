# Step 1: Import required libraries
import pandas as pd
import joblib

# Step 2: Load the saved model
model = joblib.load("best_model.joblib")


def predict_baggage_recovery(bag_details):
    """Predict whether a lost bag will be found within 48 hours."""
    # Convert the dictionary into a single-row DataFrame
    input_df = pd.DataFrame([bag_details])

    # Predict class (1 = Yes, 0 = No) and probabilities
    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]

    result = "Yes" if prediction == 1 else "No"
    found_probability = probabilities[1] * 100
    not_found_probability = probabilities[0] * 100

    return result, found_probability, not_found_probability


# Step 3: Test with a sample new bag
if __name__ == "__main__":
    sample_bag = {
        "Airport": "BOM",
        "RouteType": "Domestic",
        "IsConnecting": 1,
        "ConnectionTimeMinutes": 45.0,
        "ArrivalDelayMinutes": 25.0,
        "ScanGapHours": 2.0,
        "LastScanStage": "Arrived",
        "WeatherSeverity": "Clear",
        "StaffingLevel": "High",
        "AirportLoad": "Low",
        "TransferChanges": 1,
        "ClaimFiledHoursAfterArrival": 1.0,
        "FlightDistanceKm": 1150,
        "BaggageWeightKg": 19.5,
        "NumberOfTransfers": 1,
        "Airline": "Vistara",
        "ClaimHour": 13,
    }

    result, found_prob, not_found_prob = predict_baggage_recovery(sample_bag)

    print("===== BAGGAGE RECOVERY PREDICTION =====")
    print(f"Bag Found Within 48 Hours: {result}")
    print(f"Chance of Finding Bag (Yes): {found_prob:.2f}%")
    print(f"Chance of Not Finding (No):  {not_found_prob:.2f}%")
