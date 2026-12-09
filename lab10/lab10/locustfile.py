import random

from locust import HttpUser, task, between


def random_pixels():
    return [[random.random() for _ in range(28)] for _ in range(28)]


class PredictUser(HttpUser):
    wait_time = between(0, 0)

    @task
    def predict(self):
        self.client.post("/predict", json={"pixels": random_pixels()})
