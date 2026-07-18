import joblib
import pandas as pd

MODEL_PATH = "models/best_model.pkl"


def load_model():
    return joblib.load(MODEL_PATH)


def predict_claim(model, input_data):

    input_df = pd.DataFrame([input_data])

    prediction = model.predict(input_df)[0]

    probability = model.predict_proba(input_df)[0][1]

    print("=" * 60)

    if prediction == 1:
        print("Prediction : Claim Likely")
    else:
        print("Prediction : No Claim")

    print(f"Claim Probability : {probability:.4f}")

    print("=" * 60)


if __name__ == "__main__":

    model = load_model()

    sample_customer = {
        "policy_tenure": 0.52,
        "age_of_car": 0.05,
        "age_of_policyholder": 0.64,
        "area_cluster": 5,
        "population_density": 8794,
        "make": 1,
        "segment": 2,
        "model": 7,
        "fuel_type": 1,
        "max_torque": 3,
        "max_power": 4,
        "engine_type": 2,
        "airbags": 2,
        "is_esc": 1,
        "is_adjustable_steering": 1,
        "is_tpms": 1,
        "is_parking_sensors": 1,
        "is_parking_camera": 0,
        "rear_brakes_type": 1,
        "displacement": 1197,
        "cylinder": 4,
        "transmission_type": 1,
        "gear_box": 5,
        "steering_type": 0,
        "turning_radius": 4.85,
        "length": 3995,
        "width": 1745,
        "height": 1500,
        "gross_weight": 1410,
        "is_front_fog_lights": 1,
        "is_rear_window_wiper": 1,
        "is_rear_window_washer": 1,
        "is_rear_window_defogger": 1,
        "is_brake_assist": 1,
        "is_power_door_locks": 1,
        "is_central_locking": 1,
        "is_power_steering": 1,
        "is_driver_seat_height_adjustable": 1,
        "is_day_night_rear_view_mirror": 1,
        "is_ecw": 0,
        "is_speed_alert": 1,
        "ncap_rating": 2
    }

    predict_claim(model, sample_customer)