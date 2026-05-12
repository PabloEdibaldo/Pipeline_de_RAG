import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector
from langchain_postgres.vectorstores import PGVector
from langchain.retrievers import ParentDocumentRetriever
from langchain.storage import LocalFileStore
from langchain_core.documents import Document

load_dotenv()

# Configuración
POSTGRES_URL = os.getenv("POSTGRES_URL", "postgresql+psycopg2://rag_user:rag_password@localhost:5432/rag_db")
DATA_DIR = "data"
STORE_DIR = "parent_store"

def main():
    print(f"Iniciando ingesta desde el directorio: {DATA_DIR}")
    
    # Crear directorios si no existen
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(STORE_DIR, exist_ok=True)
    
    # 1. Cargar documentos PDF
    loader = PyPDFDirectoryLoader(DATA_DIR)
    docs = loader.load()
    
    if not docs:
        print("No se encontraron documentos en la carpeta data/. Por favor, añade algunos PDFs.")
        return

    print(f"Cargados {len(docs)} páginas de documentos.")

    # 2. Configurar Embeddings y Vector Store
    embeddings = OpenAIEmbeddings()
    
    vectorstore = PGVector(
        embeddings=embeddings,
        collection_name="tech_docs",
        connection=POSTGRES_URL,
        use_jsonb=True,
    )

    # 3. Configurar Almacenamiento para Documentos Padre
    store = LocalFileStore(STORE_DIR)
    
    # 4. Configurar Splitters (Parent Document Retrieval)
    # Los documentos padre son fragmentos grandes que proveen contexto al LLM
    parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
    
    # Los documentos hijo son fragmentos pequeños que se indexan en pgvector para búsqueda precisa
    child_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)

    # 5. Inicializar el Retriever
    retriever = ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=store,
        child_splitter=child_splitter,
        parent_splitter=parent_splitter,
    )

    # 6. Añadir documentos al retriever
    print("Dividiendo e indexando documentos... (esto puede tardar unos minutos)")
    # Nota: ParentDocumentRetriever se encarga de crear los chunks padre e hijo,
    # guardar los padres en el docstore, crear los embeddings para los hijos 
    # y guardarlos en el vectorstore vinculados a sus padres.
    retriever.add_documents(docs)
    
    print("¡Ingesta completada con éxito!")

if __name__ == "__main__":
    main()
