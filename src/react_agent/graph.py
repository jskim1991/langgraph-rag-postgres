from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_postgres import PGVector
from langgraph.constants import START, END
from langgraph.graph import StateGraph
from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain_core.documents import Document
from langgraph.prebuilt import ToolNode, tools_condition

from src.react_agent.state import State

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vector_store = PGVector(
    embeddings=embeddings,
    collection_name="documents",
    connection="postgresql+psycopg://postgres:postgres@localhost:5433/test",
)

@tool
def search_documents(query: str) -> str:
    """Search for documents using semantic similarity."""
    results = vector_store.similarity_search(query, k=3)
    return "\n".join([doc.page_content for doc in results])

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
tools = [search_documents]
llm_with_tools = llm.bind_tools(tools)
# agent = create_agent(llm, tools)


docs = [
        Document(page_content="LangGraph is a framework for building stateful, multi-actor applications"),
        Document(page_content="PGVector is a PostgreSQL extension for vector similarity search"),
        Document(page_content="Agents can use tools to retrieve and process information"),
    ]
vector_store.add_documents(docs)

def agent_func(state: State):
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}


builder = StateGraph(State)
builder.add_node("agent", agent_func)
builder.add_node("tools", ToolNode(tools))

builder.add_edge("tools", "agent")
builder.add_conditional_edges("agent", tools_condition)
builder.add_edge(START, "agent")

graph = builder.compile()
