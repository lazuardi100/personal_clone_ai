import os
from dotenv import load_dotenv

from agno.vectordb.mongodb import MongoDb
from agno.document.reader.pdf_reader import PDFReader
from agno.knowledge.pdf import PDFKnowledgeBase
from agno.embedder.azure_openai import AzureOpenAIEmbedder

load_dotenv()

azure_embedding = AzureOpenAIEmbedder(
  azure_endpoint=os.getenv("AZURE_EMBEDDER_OPENAI_ENDPOINT"),
  api_key=os.getenv("AZURE_OPENAI_API_KEY"),
  azure_deployment=os.getenv("AZURE_EMBEDDER_DEPLOYMENT")
)


connection_string = os.getenv("MONGO_CONNECTION")

vector_db = MongoDb(
  collection_name="cv_data",
  db_url=connection_string,
  wait_until_index_ready_in_seconds=60,
  wait_after_insert_in_seconds=300,
  embedder=azure_embedding
)

knowledge_base = PDFKnowledgeBase(
  path="pdf_data/resume.pdf",
  vector_db=vector_db,
  reader=PDFReader()
)