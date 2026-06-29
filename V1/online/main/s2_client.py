import requests
import json
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from data_exchange_center.config import settings

data = {
    "userid": 0
}

response = requests.post(
    f"{settings.flask.url}/ml/rec",
    json=data)
print(response.text)
