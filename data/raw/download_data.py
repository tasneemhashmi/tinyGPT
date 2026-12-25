import os
import requests

if not os.path.exists("data/raw/frankenstein.txt"):
    url = (
        "https://www.gutenberg.org/cache/epub/84/pg84.txt"
    )
    file_path = "data/raw/frankenstein.txt"
  
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    with open(file_path, "wb") as f:
        f.write(response.content)
