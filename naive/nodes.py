from .state import State
from .ingestion import retriever
from .models import llm

def retrieve(state: State):
    """Nodo 1: Busca información relevante en los PDFs"""
    print(f"🔍 Buscando información para: '{state['question']}'")
    retrieved_docs = retriever.invoke(state["question"])
    return {"context": retrieved_docs}

def generate(state: State):
    """Nodo 2: Genera la respuesta usando Gemini"""
    print("🤖 Generando respuesta...")
    docs_content = "\n\n".join(doc.page_content for doc in state["context"])
    
    # Creamos un prompt simple
    prompt = f"""Eres un asistente útil. Usa el siguiente contexto para responder la pregunta.
    Si no sabes la respuesta basándote en el contexto, di que no lo sabes.
    
    Contexto:
    {docs_content}
    
    Pregunta: {state['question']}
    """
    
    response = llm.invoke(prompt)
    return {"answer": response.content}
