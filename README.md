# RAG Architectures

Este repositorio está diseñado para explorar y probar diferentes arquitecturas de **Retrieval-Augmented Generation (RAG)**. El objetivo es comparar la eficacia de distintos enfoques al interactuar con una base de conocimientos específica.

## 📂 Estructura del Proyecto

El proyecto se organiza en carpetas según la arquitectura implementada:

- **`naive/`**: Implementación de un RAG "ingenuo" (Naive RAG). Esta es la arquitectura base que simplemente recupera fragmentos y genera una respuesta.
- **`corrective/`** *(Próximamente)*: Implementación de Corrective RAG (CRAG) para evaluar y corregir la recuperación de documentos.
- **`agentic/`** *(Próximamente)*: Implementación de RAG Agéntico, donde un agente toma decisiones sobre qué herramientas usar o cómo buscar información.

## 📄 Datos de Prueba

Para las pruebas se utilizan los siguientes documentos PDF ubicados en la raíz del proyecto:
- `Proyectos.pdf`
- `Procedimientos.pdf`

Estos documentos sirven como la base de conocimiento para los embeddings y la recuperación.

## 🚀 Uso

### Requisitos Previos

1.  Tener Python instalado.
2.  Configurar las variables de entorno (ver `.env.example`).
3.  Instalar las dependencias:
    ```bash
    pip install -r requirements.txt
    ```

### Ejecutar Naive RAG

La implementación actual de Naive RAG se ha modularizado. Para ejecutarla:

```bash
python -m naive.main
```

Esto procesará los documentos (si no se ha hecho antes), ejecutará una consulta de prueba y generará un gráfico del flujo en `graph.png`.
