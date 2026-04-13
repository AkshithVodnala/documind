import os
from dotenv import load_dotenv

load_dotenv()

def get_hf_token() -> str:
    token = os.getenv("HF_TOKEN")
    if not token:
        raise ValueError("HF_TOKEN not found in .env file")
    return token