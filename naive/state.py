from typing import List
from typing_extensions import TypedDict
from langchain_core.documents import Document

# Definimos el "Estado" (La memoria que pasa de nodo a nodo)
class State(TypedDict):
    question: str       # La pregunta del usuario
    context: List[Document] # Los fragmentos de los PDFs encontrados
    answer: str         # La respuesta final
