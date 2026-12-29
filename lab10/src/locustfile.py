import csv
import json
import os
import random
import time

import numpy as np
from locust import FastHttpUser, constant, events, task

from preprocessing import normalize

with open("lab10/model/model_info.json", encoding="utf-8") as file:
    info = json.load(file)
images = normalize(np.load("lab10/tests/test_images.npz")["images"][:100], info["mean"], info["std"])
bodies = [json.dumps({"image": image.tolist()}) for image in images]
times = []


class ApiUser(FastHttpUser):
    wait_time = constant(0)

    @task
    def predict(self):
        body = random.choice(bodies)
        start = time.perf_counter()
        response = self.client.post(
            "/predict", data=body, headers={"Content-Type": "application/json"}
        )
        times.append(((time.perf_counter() - start) * 1000, response.status_code == 200))


@events.quitting.add_listener
def write_times(**_):
    with open(os.environ["TIMES_FILE"], "w", newline="") as file:
        csv.writer(file).writerows(times)