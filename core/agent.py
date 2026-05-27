import sqlite3
import base64
import os
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver

from core.state import AgentState, FactCheckResult
from core.chroma_db import ChromaManager
from config.settings import AVALAI_API_KEY, AVALAI_BASE_URL, AVALAI_MODEL
from utils.logger import logger

# Tool & LLM Initialization
# Initialize Tavily Search Tool for live web data (handles breaking news/current events)
web_search_tool = TavilySearchResults(
    max_results=3,
    search_depth="advanced",
    include_answer=True
)

# Core reasoning LLM
llm = ChatOpenAI(
    api_key=AVALAI_API_KEY, 
    base_url=AVALAI_BASE_URL, 
    model=AVALAI_MODEL, 
    temperature=0.1
)

# Vision-capable LLM for image analysis
vision_llm = ChatOpenAI(
    api_key=AVALAI_API_KEY, 
    base_url=AVALAI_BASE_URL, 
    model="gpt-4o", 
    temperature=0.1
)

# Initialize Vector Database Manager
chroma_db = ChromaManager()

# Graph Nodes
def analyze_image_node(state: AgentState):
    """
    Node 1: Analyzes the uploaded image to extract factual context.
    Triggered only when image_bytes is present in state.
    """
    logger.info("Executing [analyze_image_node]...")
    user_query = state["messages"][0].content
    base64_image = base64.b64encode(state["image_bytes"]).decode('utf-8')
    
    prompt = f"User Claim: {user_query}\nTask: Analyze this image objectively. Extract explicit facts, dates, text, or visual evidence relevant to verifying the user's claim. Do not hallucinate."
    
    message = HumanMessage(
        content=[
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
        ]
    )
    
    response = vision_llm.invoke([message])
    logger.debug("Image context extracted successfully.")
    return {"image_context": response.content}

def retrieve_docs_node(state: AgentState):
    """
    Node 2: Hybrid Retrieval.
    Queries both local ChromaDB and live internet via Tavily for up-to-date facts.
    """
    logger.info("Executing [retrieve_docs_node]...")
    user_query = state["messages"][0].content
    img_ctx = state.get("image_context", "")
    
    # 1. Search local vector database
    search_query = user_query
    if img_ctx:
        search_query += f" | Visual evidence: {img_ctx}"
    local_docs = chroma_db.search_evidence(search_query)
    
    # 2. Search live web for current events (e.g., conflicts, recent news)
    logger.info("Performing live web search...")
    try:
        web_results = web_search_tool.invoke({"query": user_query})
        live_news = [f"Web Evidence: {res['content']} (Source: {res['url']})" for res in web_results]
    except Exception as e:
        logger.error(f"Web search failed: {e}")
        live_news = []
    
    combined_docs = local_docs + live_news
    return {"retrieved_docs": combined_docs}

def synthesize_node(state: AgentState):
    """
    Node 3: Final synthesis and fact-checking verdict.
    Guarantees output language matches input language using Pydantic.
    """
    logger.info("Executing [synthesize_node]...")
    user_query = state["messages"][0].content
    img_ctx = state.get("image_context", "No image provided.")
    docs = "\n---\n".join(state.get("retrieved_docs", []))
    
    sys_prompt = """You are an elite Fact-Checking AI Agent.
Analyze the user's claim using the provided image context and retrieved evidence.
CRITICAL: You MUST write the 'explanation' in the EXACT same language as the user's Claim (e.g., Persian if input is Persian).
Provide a final verdict based solely on the evidence."""
    
    human_prompt = f"Claim: {user_query}\n\nVisual Context:\n{img_ctx}\n\nRetrieved Documents:\n{docs}"
    
    # Force structured output to guarantee JSON integrity
    structured_llm = llm.with_structured_output(FactCheckResult)
    
    try:
        response: FactCheckResult = structured_llm.invoke([
            SystemMessage(content=sys_prompt),
            HumanMessage(content=human_prompt)
        ])
        result_dict = response.model_dump()
    except Exception as e:
        logger.error(f"Structured Output Parsing Error: {e}")
        result_dict = {
            "status": "ERROR", 
            "confidence_score": 0, 
            "explanation": "Critical failure in generating structured output.", 
            "sources": []
        }
        
    return {"final_result": result_dict}

# Router & Graph Construction
def route_based_on_image(state: AgentState):
    """Routes execution based on whether an image was provided."""
    if state.get("image_bytes") is not None:
        return "analyze_image"
    return "retrieve_docs"

# Build the LangGraph workflow
workflow = StateGraph(AgentState)

workflow.add_node("analyze_image", analyze_image_node)
workflow.add_node("retrieve_docs", retrieve_docs_node)
workflow.add_node("synthesize", synthesize_node)

workflow.add_conditional_edges(START, route_based_on_image, {
    "analyze_image": "analyze_image",
    "retrieve_docs": "retrieve_docs"
})

workflow.add_edge("analyze_image", "retrieve_docs")
workflow.add_edge("retrieve_docs", "synthesize")
workflow.add_edge("synthesize", END)

# Compile graph with persistence
# SQLite connection setup for modern LangGraph compatibility
conn = sqlite3.connect("fact_checker_memory.db", check_same_thread=False)
memory = SqliteSaver(conn)

agent_pipeline = workflow.compile(checkpointer=memory)