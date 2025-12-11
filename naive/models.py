from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from .config import EMBEDDING_MODEL, LLM_MODEL

# Configuramos los Embeddings de Google (Transforma texto a números)
embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)

# Definimos el LLM (Gemini)
llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0)
