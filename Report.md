# Project Report: Architectural Evolution to a Multi-Modal Agentic RAG

**Assignment:** Session 7 - Multi-Modal & Agentic AI Systems  
**Project Track:** Transitioning a baseline Text-RAG into a Multi-Modal Agentic RAG

---

## 1. Executive Summary
This report details the architectural transition of a standard Retrieval-Augmented Generation (RAG) pipeline into a stateful, Multi-Modal Agentic system. Moving beyond linear execution, the upgraded architecture utilizes a cyclic graph workflow to orchestrate reasoning, visual evidence extraction, and hybrid search. The objective was to build a highly reliable fact-checking agent capable of cross-referencing user claims against both uploaded image evidence and live internet data, presented through a professional, symmetrical, and deterministic user interface.

## 2. System Architecture & Agentic Workflow

To achieve a production-grade environment, the monolithic pipeline was decoupled into a highly observable state machine using **LangGraph**.

### 2.1. Stateful Orchestration (`TypedDict` & LangGraph)
Traditional linear RAG pipelines struggle with multi-step reasoning and state persistence. By implementing a `TypedDict` state graph, the system now maintains a persistent memory of the conversation history, uploaded image bytes, extracted visual context, and retrieved documents. This approach eliminates context loss between nodes and allows for granular time-travel debugging using an SQLite checkpointer.

### 2.2. Multi-Modal Processing & Conditional Routing
To handle visual data efficiently without unnecessary computational overhead, a conditional routing mechanism was implemented. 
* **Vision Node:** When an image is detected, the workflow routes the state to a vision-capable LLM (`gpt-4o`). This node acts as a specialized worker, extracting dates, textual context, and visual anomalies from the image to build a "Visual Context" string.
* **Bypass Logic:** If a user submits a text-only query, the router intelligently bypasses the vision node, significantly reducing latency and API token consumption.

### 2.3. Hybrid Retrieval Ecosystem
A common flaw in isolated RAG systems is the "knowledge cutoff" hallucination, especially regarding real-time geopolitical or financial news. To resolve this, a hybrid retrieval strategy was engineered:
1. **Local Semantic Search:** Queries are first augmented with the extracted visual context and run against the local `ChromaDB` vector store.
2. **Live Web Grounding:** The `TavilySearchResults` tool was integrated to fetch real-time data from the web. The agent synthesizes both local and live documents, effectively resolving contradictions caused by outdated training data.

## 3. Engineering Enhancements & UI/UX

### 3.1. Deterministic Output Enforcement (Pydantic)
Parsing raw JSON strings via Regex is notoriously brittle in LLM pipelines. The system was upgraded to utilize LangChain's `with_structured_output` paired with a strict `Pydantic BaseModel`. This guarantees that the final synthesis node consistently returns a valid JSON object containing the verdict, confidence score, explanation, and sources. Furthermore, a critical prompt directive was injected to ensure the reasoning language dynamically matches the user's input language.

### 3.2. Symmetrical & Responsive Interface
The Streamlit frontend underwent a complete UX overhaul. Shifting from a standard vertical stack, the UI was redesigned into a horizontal, side-by-side symmetrical layout to optimize screen real estate. A custom "Midnight Blue" CSS theme was injected, and native Streamlit UI glitches (such as the overlapping arrow SVG in expanders during RTL rendering) were resolved via CSS overrides, resulting in a clean, non-scrolling, dashboard-like experience.

## 4. Technical Challenges & Resolutions

1. **Thread Safety with SQLite Checkpointer:** * *Challenge:* Compiling the LangGraph workflow with `SqliteSaver` in Streamlit caused `Invalid checkpointer` and threading errors due to Streamlit's concurrent execution model.
   * *Resolution:* Bypassed the default connection string method by manually instantiating an `sqlite3.connect` object with `check_same_thread=False`, ensuring stable state persistence across user sessions.

2. **Visual Clutter in RTL Expanders:**
   * *Challenge:* In Persian/RTL modes, Streamlit's default expander arrow overlapped with the history text, degrading readability.
   * *Resolution:* Injected targeted CSS (`[data-testid="stExpander"] details summary svg { display: none !important; }`) to hide the default icon, enforcing a minimalist typography-first design.

3. **Missing Grounding Data (Hallucinations):**
   * *Challenge:* The agent provided false verdicts on recent events due to the lack of updated vectors in the local Chroma database.
   * *Resolution:* Successfully deployed the Tavily API within the retriever node, ensuring the synthesis node always has access to verified, up-to-the-minute web sources.

## 5. Future Scalability
While the current architecture is robust, future iterations can focus on optimizing the local vector storage. Implementing **Matryoshka Representation Learning (MRL)** for the text embeddings could allow the system to dynamically truncate embedding dimensions, saving significant storage and memory bandwidth without sacrificing retrieval accuracy.