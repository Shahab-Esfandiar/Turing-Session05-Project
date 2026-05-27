import chromadb
from utils.logger import logger

class ChromaManager:
    def __init__(self, persist_directory: str = "./chroma_db"):
        """
        Initializes the connection to the local ChromaDB instance.
        Creates the collection if it does not exist.
        """
        try:
            self.client = chromadb.PersistentClient(path=persist_directory)
            self.collection = self.client.get_or_create_collection(name="news_evidence")
            logger.info("ChromaDB connected successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB: {e}")

    def search_evidence(self, query_text: str, n_results: int = 3) -> list[str]:
        """
        Performs a semantic similarity search in the vector database.
        
        Args:
            query_text: The augmented query string (text + image context).
            n_results: Number of top documents to retrieve.
            
        Returns:
            List of document strings.
        """
        try:
            results = self.collection.query(
                query_texts=[query_text],
                n_results=n_results
            )
            
            # ChromaDB returns a list of lists for documents. Extract the first one.
            documents = results.get("documents", [[]])[0]
            logger.debug(f"Retrieved {len(documents)} relevant documents from ChromaDB.")
            return documents
            
        except Exception as e:
            logger.error(f"ChromaDB search encountered an error: {e}")
            return []