# settings.py
from llama_index.core import Settings
from llama_index.llms.groq import Groq
from helper import get_groq_key
from embeddings import get_embed_model

def setup_models():
    Settings.llm = Groq(model="openai/gpt-oss-120b", api_key=get_groq_key(), max_retries=10)
    Settings.embed_model = get_embed_model()
