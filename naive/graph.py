from langgraph.graph import START, END, StateGraph
from .state import State
from .nodes import retrieve, generate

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
