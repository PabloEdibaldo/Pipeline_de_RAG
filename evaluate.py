import os
import pandas as pd
from datasets import Dataset
from dotenv import load_dotenv

# Importar las métricas de Ragas
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
)

# Importar nuestro pipeline existente
from retrieve import get_retriever, get_rag_chain

load_dotenv()

# Conjunto de datos de prueba de ejemplo
# En un escenario real, esto se cargaría de un archivo CSV o JSON curado por expertos.
# Nota: Modifica estas preguntas/respuestas para que coincidan con los PDFs que pongas en data/
TEST_DATA = [
    {
        "question": "¿Cómo maneja pgvector las distancias entre embeddings?",
        "ground_truth": "pgvector soporta varias funciones de distancia como distancia euclidiana (L2), producto punto (inner product), y similitud del coseno."
    },
    {
        "question": "¿Cuál es la principal ventaja del Parent Document Retrieval?",
        "ground_truth": "La ventaja principal es que permite buscar a través de fragmentos pequeños para mayor precisión y relevancia semántica, pero devuelve el documento padre más grande al LLM para proporcionar un contexto más completo y evitar la pérdida de información."
    }
]

def main():
    print("Inicializando pipeline para evaluación...")
    retriever = get_retriever()
    chain = get_rag_chain(retriever)
    
    questions = []
    answers = []
    contexts = []
    ground_truths = []
    
    print("Generando respuestas y recuperando contextos...")
    for item in TEST_DATA:
        query = item["question"]
        
        # 1. Recuperar contexto usando el base_retriever para la métrica
        # Nota: La cadena principal invoca el re-ranker. Usaremos el chain para la respuesta final.
        response = chain.invoke({"input": query})
        answer = response["answer"]
        
        # Extraemos el contenido de los documentos recuperados por el retriever (post re-ranking)
        retrieved_docs = retriever.invoke(query)
        doc_contents = [doc.page_content for doc in retrieved_docs]
        
        questions.append(query)
        answers.append(answer)
        contexts.append(doc_contents)
        ground_truths.append(item["ground_truth"])
        
        print(f"Procesada pregunta: {query}")

    # 2. Formatear datos para HuggingFace Dataset (formato requerido por Ragas)
    data = {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths
    }
    
    dataset = Dataset.from_dict(data)
    
    # 3. Ejecutar Evaluación
    print("\nIniciando evaluación con Ragas...")
    print("Métricas a evaluar: Faithfulness, Answer Relevancy")
    
    result = evaluate(
        dataset = dataset, 
        metrics=[
            faithfulness,
            answer_relevancy,
        ],
    )
    
    print("\n=== Resultados de Evaluación ===")
    print(result)
    
    # 4. Generar reporte
    df = result.to_pandas()
    report_path = "evaluation_report.csv"
    df.to_csv(report_path, index=False)
    
    print(f"\nReporte detallado guardado en: {report_path}")

if __name__ == "__main__":
    main()
