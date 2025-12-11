import os
from dotenv import load_dotenv

# 1. Cargar Variables de Entorno
load_dotenv()

# Constantes
PERSIST_DIRECTORY = "./chroma_db"
PDF_FILES = ["Proyectos.pdf", "Procedimientos.pdf"]
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBEDDING_MODEL = "models/text-embedding-004"
LLM_MODEL = "gemini-2.5-flash"
