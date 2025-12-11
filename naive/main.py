from naive.graph import app

if __name__ == "__main__":
    # Cambia esta pregunta por algo que esté en tus PDFs
    pregunta_usuario = "¿Qué proyecto se encarga del Desarrollo de la ingeniería de detalle para modernizar la iluminación de un galpón de 5000 m²?" 
    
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
