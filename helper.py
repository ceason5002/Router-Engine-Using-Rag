# helper.py
import os
from dotenv import load_dotenv

load_dotenv()  # reads .env in this folder

def get_groq_key() -> str:
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY missing. Add it to your .env file.")
    return key