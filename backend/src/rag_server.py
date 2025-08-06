import os
import logging
from typing import Optional, Tuple, List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from langchain.chat_models import ChatOpenAI
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
import uuid
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class Config:
    """Configuration management for the RAG system."""
    # OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    # MODEL_NAME: str = "gpt-3.5-turbo"
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    SEARCH_K: int = 4
    PERSIST_DIR: str = "../chroma_db"

class DocumentProcessor:
    """Handles PDF loading and processing."""
    
    def __init__(self, config: Config):
        self.config = config
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            length_function=len,
            add_start_index=True
        )

    def load_and_split(self, pdf_path: str) -> List:
        """Load and split PDF into chunks."""
        try:
            logger.info(f"Loading PDF from {pdf_path}")
            loader = PyPDFLoader(pdf_path)
            documents = loader.load()
            chunks = self.text_splitter.split_documents(documents)
            logger.info(f"Split PDF into {len(chunks)} chunks")
            return chunks
        except Exception as e:
            logger.error(f"Error processing PDF: {str(e)}")
            raise

class RAGSystem:
    """Manages the conversational RAG system."""
    
    def __init__(self, config: Config):
        self.config = config
        self.vectorstore = None
        self.rag_chain = None
        self.collection_name = f"pdf_collection_{uuid.uuid4().hex}"

    def initialize(self, pdf_path: str) -> None:
        """Initialize RAG system with PDF."""
        try:
            # Process documents
            processor = DocumentProcessor(self.config)
            chunks = processor.load_and_split(pdf_path)
            
            # Create embeddings and vector store
            embeddings = OpenAIEmbeddings()
            self.vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=embeddings,
                collection_name=self.collection_name,
                persist_directory=self.config.PERSIST_DIR
            )
            logger.info("Vector store initialized")

            # Initialize LLM
            llm = ChatOpenAI(
                model_name=self.config.MODEL_NAME,
                temperature=0.3,
                max_tokens=1000
            )

            # Set up conversation memory
            memory = ConversationBufferMemory(
                memory_key="chat_history",
                return_messages=True
            )

            # Define custom prompt
            prompt_template = PromptTemplate(
                input_variables=["chat_history", "question", "context"],
                template="""You are a helpful assistant answering questions based on the provided PDF document.
                Use the following context and chat history to provide accurate and concise answers.
                
                Context: {context}
                
                Chat History: {chat_history}
                
                Question: {question}
                
                Answer: """
            )

            # Create RAG chain
            self.rag_chain = ConversationalRetrievalChain.from_llm(
                llm=llm,
                retriever=self.vectorstore.as_retriever(
                    search_type="similarity",
                    search_kwargs={"k": self.config.SEARCH_K}
                ),
                memory=memory,
                combine_docs_chain_kwargs={"prompt": prompt_template}
            )
            logger.info("RAG chain initialized")
        except Exception as e:
            logger.error(f"Error initializing RAG system: {str(e)}")
            raise

    def query(self, question: str) -> str:
        """Query the RAG system with a question."""
        try:
            if not self.rag_chain:
                raise ValueError("RAG chain not initialized")
            response = self.rag_chain({"question": question})
            logger.info(f"Processed query: {question}")
            return response["answer"]
        except Exception as e:
            logger.error(f"Error processing query: {str(e)}")
            raise

    def cleanup(self) -> None:
        """Clean up vector store."""
        if self.vectorstore:
            self.vectorstore.delete_collection()
            logger.info(f"Deleted vector store collection: {self.collection_name}")

# FastAPI setup
app = FastAPI(title="Conversational RAG API")

class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    answer: str

# Global RAG system instance (in practice, use dependency injection)
rag_system = None

@app.on_event("startup")
async def startup_event():
    """Initialize RAG system on startup."""
    global rag_system
    config = Config()
    if not config.OPENAI_API_KEY:
        logger.error("OPENAI_API_KEY not set")
        raise RuntimeError("OPENAI_API_KEY environment variable is required")
    
    rag_system = RAGSystem(config)
    # Update to point to PDF in backend directory
    rag_system.initialize("../sample.pdf")
    logger.info("RAG system initialized on startup")

@app.on_event("shutdown")
async def shutdown_event():
    """Clean up on shutdown."""
    global rag_system
    if rag_system:
        rag_system.cleanup()
        logger.info("RAG system cleaned up on shutdown")

@app.post("/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest):
    """Handle query requests."""
    try:
        answer = rag_system.query(request.question)
        return QueryResponse(answer=answer)
    except Exception as e:
        logger.error(f"Error in query endpoint: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)