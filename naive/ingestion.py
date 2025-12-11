import os
import time
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from .config import PERSIST_DIRECTORY, PDF_FILES, CHUNK_SIZE, CHUNK_OVERLAP
from .models import embeddings

def get_retriever():
    print("📚 Configurando base de datos vectorial...")
    
    if os.path.exists(PERSIST_DIRECTORY):
        print("♻️  Cargando base de datos existente desde disco...")
        vectorstore = Chroma(persist_directory=PERSIST_DIRECTORY, embedding_function=embeddings)
    else:
        print("📚 Cargando PDFs y creando nueva base de datos...")
        docs = []

        # Leemos los PDFs
        for pdf in PDF_FILES:
            if os.path.exists(pdf):
                loader = PyPDFLoader(pdf)
                docs.extend(loader.load())
            else:
                print(f"⚠️ Advertencia: No encontré el archivo {pdf}")

        # Dividimos el texto en pedazos (chunks) para que quepan en el modelo
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        splits = text_splitter.split_documents(docs)

        # Ingestión por lotes para evitar errores de cuota (Rate Limit)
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
    return retriever

# Singleton-like access to retriever to avoid reloading
retriever = get_retriever()
