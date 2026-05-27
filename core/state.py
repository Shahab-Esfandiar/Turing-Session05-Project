import operator
from typing import TypedDict, Annotated, Optional
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

# Pydantic Schema for Strict Output Enforcement
# This ensures the LLM always returns a valid JSON structure
class FactCheckResult(BaseModel):
    status: str = Field(description="Strictly one of: TRUE, FALSE, or MISLEADING")
    confidence_score: int = Field(description="Integer representing confidence percentage (0-100)")
    explanation: str = Field(description="Comprehensive explanation of the reasoning and facts")
    sources: list[str] = Field(description="List of URLs or document names used as evidence")

# Graph State Definition
# TypedDict acts as the shared memory across all graph nodes
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages] # Tracks conversation history
    image_bytes: Optional[bytes]                         # Raw image data (if provided)
    image_context: Optional[str]                         # Extracted text/understanding from the image
    retrieved_docs: Annotated[list[str], operator.add]   # Documents retrieved from Vector DB
    final_result: Optional[dict]                         # The parsed JSON output for the UI