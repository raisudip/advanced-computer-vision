import requests
r = requests.get("http://127.0.0.1:8000/health"); assert r.json()["status"] == "ok"
with open("tests/happy.jpeg", "rb") as f:
    r = requests.post("http://127.0.0.1:8000/predict", files={"file": f})
print(r.json()); assert r.status_code == 200