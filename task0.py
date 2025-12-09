import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# 1. Cargar la API Key
load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
    print("❌ Error: No se encontró la GOOGLE_API_KEY en el archivo .env")
else:
    print("✅ API Key detectada.")

# 2. Configurar el modelo (Usamos Flash porque es rápido y barato)
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)

# 3. Invocar al modelo
try:
    print("📡 Conectando con Gemini...")
    response = llm.invoke("Hola, responde solo con: 'Sistema RAG listo'.")
    print(f"🤖 Respuesta del modelo: {response.content}")
    print("🎉 ¡Todo configurado correctamente!")
except Exception as e:
    print(f"❌ Ocurrió un error: {e}")