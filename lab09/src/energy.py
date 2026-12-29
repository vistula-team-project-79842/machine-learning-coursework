import pandas as pd
import torch
from codecarbon import OfflineEmissionsTracker

from bench import WARMUP, load_model, set_seed
from common import accuracy, load_data, make_baseline, train_model

EPOCHS = 5
COUNTRY = "POL"


def measure(function):
    tracker = OfflineEmissionsTracker(
        country_iso_code=COUNTRY, save_to_file=False, log_level="error"
    )
    tracker.start()
    function()
    tracker.stop()
    data = tracker.final_emissions_data
    energy = data.cpu_energy + data.ram_energy
    return {
        "seconds": data.duration,
        "cpu_kwh": data.cpu_energy,
        "ram_kwh": data.ram_energy,
        "energy_kwh": energy,
        "carbon_kg": energy * data.emissions / data.energy_consumed,
        "assumed_cpu_watts": data.cpu_power,
        "cpu_model": data.cpu_model,
    }


def run_inference(model, images):
    with torch.no_grad():
        for i in range(len(images)):
            model(images[i:i + 1])


set_seed()
train, validation, test = load_data()
model = make_baseline()
training = measure(lambda: train_model(model, train, validation, EPOCHS))
print(f"Test accuracy after training: {accuracy(model, test):.4f}")

model = load_model()
run_inference(model, test[0][:WARMUP])
inference = measure(lambda: run_inference(model, test[0]))

table = pd.DataFrame([
    {"run": f"training, {EPOCHS} epochs", "images": EPOCHS * len(train[1]), **training},
    {"run": "inference, 10000 single images", "images": len(test[1]), **inference},
])
table["joules_per_image"] = table["energy_kwh"] * 3.6e6 / table["images"]
table["grams_co2"] = table["carbon_kg"] * 1000
table.to_csv("lab09/results/energy.csv", index=False)

print(table.drop(columns=["carbon_kg", "cpu_model"]).to_string(index=False))
print("CPU:", training["cpu_model"])
print(f"Carbon intensity ({COUNTRY}): {training['carbon_kg'] / training['energy_kwh'] * 1000:.0f} g/kWh")
equal = training["energy_kwh"] / (inference["energy_kwh"] / len(test[1]))
print(f"Training uses the energy of about {equal:,.0f} single-image predictions")