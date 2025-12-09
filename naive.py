import os
from typing import List
from typing_extensions import TypedDict
from dotenv import load_dotenv

# Librerías de LangChain y Google
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate

# Librerías de LangGraph
from langgraph.graph import START, END, StateGraph

# 1. Cargar Variables de Entorno
load_dotenv()

# --- FASE 1: INGESTIÓN DE DATOS (Indexar los PDFs) ---
print("📚 Configurando base de datos vectorial...")

# Configuramos los Embeddings de Google (Transforma texto a números)
embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
PERSIST_DIRECTORY = "./chroma_db"

if os.path.exists(PERSIST_DIRECTORY):
    print("♻️  Cargando base de datos existente desde disco...")
    vectorstore = Chroma(persist_directory=PERSIST_DIRECTORY, embedding_function=embeddings)
else:
    print("📚 Cargando PDFs y creando nueva base de datos...")
    # Lista de tus archivos
    pdf_files = ["Proyectos.pdf", "Procedimientos.pdf"]
    docs = []

    # Leemos los PDFs
    for pdf in pdf_files:
        if os.path.exists(pdf):
            loader = PyPDFLoader(pdf)
            docs.extend(loader.load())
        else:
            print(f"⚠️ Advertencia: No encontré el archivo {pdf}")

    # Dividimos el texto en pedazos (chunks) para que quepan en el modelo
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)

    # Ingestión por lotes para evitar errores de cuota (Rate Limit)
    import time
    batch_size = 5 # Reducido a 5 para ser conservador con la cuota gratuita
    print(f"🗂️  Procesando {len(splits)} fragmentos en lotes de {batch_size}...")

    if len(splits) > 0:
        # Crear el vectorstore con el primer lote
        vectorstore = Chroma.from_documents(
            documents=splits[:batch_size], 
            embedding=embeddings, 
            persist_directory=PERSIST_DIRECTORY
        )
        print(f"   Lote 1 procesado.")
        time.sleep(5) # Esperar 5 segundos para respetar el rate limit

        # Añadir el resto en lotes
        for i in range(batch_size, len(splits), batch_size):
            batch = splits[i:i+batch_size]
            print(f"   Procesando lote {i//batch_size + 1}...")
            vectorstore.add_documents(batch)
            time.sleep(5) # Esperar entre lotes
    else:
        vectorstore = Chroma.from_documents(documents=[], embedding=embeddings, persist_directory=PERSIST_DIRECTORY)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3}) # Traerá los 3 fragmentos más relevantes

print("✅ Base de conocimientos lista.")

# --- FASE 2: DEFINIR EL GRAFO DE LANGGRAPH ---

# Definimos el "Estado" (La memoria que pasa de nodo a nodo)
class State(TypedDict):
    question: str       # La pregunta del usuario
    context: List[Document] # Los fragmentos de los PDFs encontrados
    answer: str         # La respuesta final

# Definimos el LLM (Gemini)
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

# --- Nodos (Las funciones que hacen el trabajo) ---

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

# --- Construcción del Grafo ---

workflow = StateGraph(State)

# Agregamos los nodos
workflow.add_node("retrieve", retrieve)
workflow.add_node("generate", generate)

# Definimos el flujo (Lineal: Start -> Retrieve -> Generate -> End)
workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", END)

# Compilamos la aplicación
app = workflow.compile()

# --- FASE 3: EJECUCIÓN (Probar el sistema) ---

if __name__ == "__main__":
    # Cambia esta pregunta por algo que esté en tus PDFs
    pregunta_usuario = "¿Cuál es el alcance del documento POE-GP-01?" 
    
    inputs = {"question": pregunta_usuario}
    
    # Ejecutamos el grafo
    result = app.invoke(inputs)
    
    print("\n" + "="*50)
    print(f"❓ Pregunta: {result['question']}")
    print("-" * 50)
    print(f"💡 Respuesta generada:\n{result['answer']}")
    print("="*50)

    # Generar imagen del grafo
    print("\n🖼️  Generando imagen del grafo...")
    try:
        graph_png = app.get_graph().draw_mermaid_png()
        with open("graph.png", "wb") as f:
            f.write(graph_png)
        print("✅ Imagen guardada como 'graph.png'")
    except Exception as e:
        print(f"❌ Error al generar la imagen del grafo: {e}")