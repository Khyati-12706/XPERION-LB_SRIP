from locust import HttpUser, task, between

class WebUser(HttpUser):
    wait_time = between(0.1, 0.5)

    @task(3)
    def homepage(self):
        self.client.get("/")

    @task(1)
    def metrics(self):
        self.client.get("/metrics-sim")

    @task(1)
    def health(self):
        self.client.get("/health")