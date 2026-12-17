from helper import get_groq_key
from llama_index.llms.groq import Groq
from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core import Settings
from embeddings import get_embed_model
from llama_index.core import SummaryIndex, VectorStoreIndex
from llama_index.core.tools import QueryEngineTool
from llama_index.core.query_engine.router_query_engine import RouterQueryEngine
from llama_index.core.selectors import LLMSingleSelector
from settings import setup_models
setup_models()

# Set the embedding model to use for the index
Settings.embed_model = get_embed_model()

# Initialize the language model

llm = Groq(model="llama-3.3-70b-versatile", api_key=get_groq_key())

#Load documents from a PDF file in parsed document format
documents = SimpleDirectoryReader(r"C:\Users\christopher.eason\Projects\ChrisAi\Documents").load_data()

#split parsed documents into chunks
splitter = SentenceSplitter(chunk_size=1024)
nodes = splitter.get_nodes_from_documents(documents)

#define summary & vector store indexes
summary_index = SummaryIndex(nodes)
vector_index = VectorStoreIndex(nodes)

#Define a query engine for the indexes and set the llm to use for the query engine
summary_query_engine = summary_index.as_query_engine(
    response_mode="tree_summarize",
    use_async=False, # allow async queries to speed up processing
)
vector_query_engine = vector_index.as_query_engine()

summary_tool = QueryEngineTool.from_defaults(
    query_engine=summary_query_engine,
    description=(
        "Useful for summarization questions related to Groq"
    ),
)

vector_tool = QueryEngineTool.from_defaults(
    query_engine=vector_query_engine,
    description=(
        "Useful for retrieving specific context from the Groq paper."
    ),
)

#deine the router engine 

query_engine = RouterQueryEngine(
    selector=LLMSingleSelector.from_defaults(),
    query_engine_tools=[
        summary_tool,
        vector_tool,
    ],
    verbose=True
)
response = query_engine.query("What is the summary of the document?")

print(str(response))

print(len(response.source_nodes))

