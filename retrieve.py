import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_postgres.vectorstores import PGVector
from langchain.retrievers import ParentDocumentRetriever
from langchain.storage import LocalFileStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_core.prompts import PromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

load_dotenv()

POSTGRES_URL = os.getenv("POSTGRES_URL", "postgresql+psycopg2://rag_user:rag_password@localhost:5432/rag_db")
STORE_DIR = "parent_store"

def get_retriever():
    """Configura y retorna el Retriever con Re-ranking"""
    embeddings = OpenAIEmbeddings()
    
    vectorstore = PGVector(
        embeddings=embeddings,
        collection_name="tech_docs",
        connection=POSTGRES_URL,
        use_jsonb=True,
    )

    store = LocalFileStore(STORE_DIR)
    
    # Se necesitan las mismas configuraciones de split que en ingest.py
    parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
    child_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)

    base_retriever = ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=store,
        child_splitter=child_splitter,
        parent_splitter=parent_splitter,
        search_kwargs={"k": 10} # Recuperamos más documentos iniciales (hijos -> padres)
    )

    # Configurar Re-ranking con un Cross-Encoder
    # bge-reranker-base es un modelo excelente para inglés y multilingüe
    model = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-base")
    compressor = CrossEncoderReranker(model=model, top_n=3) # Nos quedamos con los 3 mejores

    # Combinamos el base_retriever con el compresor (re-ranker)
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever
    )
    
    return compression_retriever

def get_rag_chain(retriever):
    """Crea la cadena de RAG con el LLM"""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    template = """Eres un asistente técnico experto. Utiliza el siguiente contexto para responder a la pregunta.
    Si no sabes la respuesta basándote en el contexto, simplemente di que no lo sabes.
    Responde de forma clara y detallada.

    Contexto:
    {context}

    Pregunta: {input}
    
    Respuesta:"""
    
    prompt = PromptTemplate.from_template(template)
    
    document_chain = create_stuff_documents_chain(llm, prompt)
    retrieval_chain = create_retrieval_chain(retriever, document_chain)
    
    return retrieval_chain

def main():
    print("Inicializando sistema de recuperación y LLM...")
    retriever = get_retriever()
    chain = get_rag_chain(retriever)
    
    print("\n--- Sistema Listo ---")
    print("Escribe 'salir' para terminar.\n")
    
    while True:
        query = input("Pregunta técnica: ")
        if query.lower() in ['salir', 'exit', 'quit']:
            break
            
        print("Buscando y razonando...")
        response = chain.invoke({"input": query})
        
        print("\n=== RESPUESTA ===")
        print(response["answer"])
        print("=================\n")
        
        # Para depuración, podríamos imprimir qué documentos fueron usados:
        # for i, doc in enumerate(response["context"]):
        #     print(f"Fuente {i+1}: (Score omitido en re-ranker básico) \n{doc.page_content[:150]}...")

if __name__ == "__main__":
    main()
