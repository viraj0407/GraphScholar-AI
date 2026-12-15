
import random

from locust import HttpUser, task, between


class GraphScholarUser(HttpUser):

    wait_time = between(1, 3)

    @task(6)
    def classify_cora(self):

        self.client.post(
            "/predict/dataset_node",
            json={
                "dataset": "cora",
                "node_id": random.randint(0, 2707)
            },
            name="Classification - Cora"
        )

    @task(3)
    def classify_citeseer(self):

        self.client.post(
            "/predict/dataset_node",
            json={
                "dataset": "citeseer",
                "node_id": random.randint(0, 3326)
            },
            name="Classification - CiteSeer"
        )

    @task(3)
    def classify_pubmed(self):

        self.client.post(
            "/predict/dataset_node",
            json={
                "dataset": "pubmed",
                "node_id": random.randint(0, 19716)
            },
            name="Classification - PubMed"
        )

    @task(2)
    def explore_citations(self):

        self.client.get(
            "/graph/neighborhood",
            params={
                "dataset": "cora",
                "node_id": random.randint(0, 2707),
                "hops": 2,
                "limit": 50
            },
            name="Citation exploration"
        )

    @task(1)
    def health_check(self):

        self.client.get("/health")

    @task(1)
    def datasets(self):

        self.client.get("/datasets")
