import sys

import uvicorn

sys.path.insert(0, "lab10/src")
from service import create_app

app = create_app("project/model", "project/logs/requests.jsonl")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001)