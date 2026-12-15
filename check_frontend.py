import requests

BASE_URL = "http://127.0.0.1:8000"

endpoints = [
    "/",
    "/health",
    "/datasets",
    "/metrics",
    "/api",
    "/static/style.css",
    "/static/script.js",
    "/graph/neighborhood?dataset=cora&node_id=100&hops=2"
]

for endpoint in endpoints:

    try:
        response = requests.get(
            BASE_URL + endpoint,
            timeout=30
        )

        status = (
            "PASS"
            if response.status_code == 200
            else "FAIL"
        )

        print(
            f"[{status}] "
            f"{endpoint} | "
            f"HTTP {response.status_code} | "
            f"{response.headers.get('Content-Type')}"
        )

    except requests.RequestException as error:

        print(f"[FAIL] {endpoint}: {error}")