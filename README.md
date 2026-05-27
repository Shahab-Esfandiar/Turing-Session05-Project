# 🪄 Advanced Multi-Modal Agentic Fact-Checker

A multilingual AI-powered fact-checking platform leveraging a **Multi-Modal Agentic RAG** architecture built atop **LangGraph**. The system autonomously analyzes uploaded visual evidence, performs hybrid retrieval (local semantic memory + live web grounding), executes multi-step ReAct reasoning loops, and guarantees deterministic structured outputs through strict schema enforcement.

All functionality is exposed through an elegant, symmetric, scroll-free dashboard engineered with a professional Midnight Blue design system.

<img width="1737" height="724" alt="image" src="https://github.com/user-attachments/assets/2f81f118-b2ab-47b1-9243-7e452533617d" />

---

## 🚀 Key Features

- **Stateful Agentic Workflow (LangGraph):**  
  Replaces traditional linear pipelines with a cyclic, graph-based execution architecture supporting conditional routing, iterative reasoning loops, persistent execution state, and modular node orchestration.

- **Multi-Modal Vision Reasoning:**  
  Utilizes vision-capable language models (`gpt-4o`) to extract contextual evidence directly from uploaded images. The workflow intelligently bypasses vision nodes when no visual evidence is provided, significantly optimizing token consumption and latency.

- **Hybrid Retrieval Ecosystem:**  
  Combines semantic document retrieval through local vector embeddings (`ChromaDB`) with real-time internet verification via the `Tavily Search API`, dramatically reducing hallucinations and knowledge-cutoff limitations for rapidly evolving news events.

- **Strict Structured Outputs (Pydantic V2):**  
  Employs deterministic schema validation using `with_structured_output`, ensuring all model responses strictly conform to predefined Python data contracts without relying on fragile regex parsing.

- **Persistent Graph Memory & Time-Travel Debugging:**  
  Integrates `SqliteSaver` checkpointing for isolated execution threads (`thread_id`), enabling robust session persistence, crash recovery, execution replay, and deep workflow auditing.

- **Symmetric Scroll-Free UX:**  
  Engineered using Streamlit with fully customized CSS constraints to provide a locked-viewport interface featuring a professional Deep Azure / Midnight Blue visual system and non-scrolling split-pane layout.

- **Dynamic Multilingual Fluidity:**  
  Supports seamless transitions between Persian (RTL alignment) and English (LTR alignment) while preserving contextual consistency throughout both the UI and the agent's reasoning pipeline.

---

## 📂 Project Architecture & Directory Layout

```text
magical_fact_checker/
├── .env                  # Confidential local API & tool configuration values
├── requirements.txt      # Pinned dependency manifests
├── main.py               # Central runtime bootstrap entrypoint
├── config/
│   └── settings.py       # Environment validation and configuration parser
├── core/
│   ├── __init__.py       # Package initialization index
│   ├── agent.py          # LangGraph orchestration graph, nodes, and routing logic
│   ├── chroma_db.py      # Local vector database retrieval layer
│   └── state.py          # Shared graph state schemas and typed contracts
├── utils/
│   └── logger.py         # Structured logging multiplexer configuration
└── ui/
    └── app.py            # Streamlit frontend rendering container
```

---

## 🛠️ Installation & Workspace Bootstrapping

Follow the steps below to configure and execute the platform locally.

### 1. Clone the Repository

```bash
git clone https://github.com/Shahab-Esfandiar/Turing-Session05-Project.git
cd Advanced-Agentic-FactChecker
```

### 2. Create and Activate the Python Virtual Environment

```bash
python -m venv venv
```

#### Windows
```bash
venv\Scripts\activate
```

#### Linux / macOS
```bash
source venv/bin/activate
```

### 3. Install Required Dependencies

```bash
pip install -r requirements.txt
```

Core dependencies include:

- `langgraph`
- `langchain`
- `langchain-openai`
- `chromadb`
- `pydantic`
- `streamlit`
- `tavily-python`

---

### 4. Configure Environment Variables

Create the local `.env` file from the example template:

```bash
cp .env.example .env
```

Populate the environment variables with your credentials:

```env
AVALAI_API_KEY=your_secured_avalai_api_key_here
AVALAI_BASE_URL=https://api.avalai.ir/v1
AVALAI_MODEL=gpt-4o
TAVILY_API_KEY=tvly-your_tavily_api_key_here
```

---

### 5. Launch the Application

Run the main bootstrap script:

```bash
python main.py
```

The Streamlit dashboard will initialize automatically.

---

## 🧩 Architectural Implementation Details

### Shared Graph State (`core/state.py`)

The application maintains a strongly typed shared memory structure across all graph nodes, enabling robust multi-modal state propagation throughout the execution lifecycle.

```python
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    image_bytes: Optional[bytes]
    image_context: Optional[str]
    retrieved_docs: Annotated[list[str], operator.add]
    final_result: Optional[dict]
```

#### State Responsibilities

| Attribute | Responsibility |
|---|---|
| `messages` | Maintains multi-turn reasoning history across nodes |
| `image_bytes` | Stores raw uploaded visual payloads |
| `image_context` | Preserves extracted semantic interpretation from images |
| `retrieved_docs` | Aggregates hybrid retrieval evidence sources |
| `final_result` | Stores the validated structured output payload |

---

### Deterministic Structured Output Schema

The final synthesis stage binds the language model to a strict `Pydantic` schema, eliminating brittle text parsing strategies and guaranteeing UI-safe outputs.

```python
class FactCheckResult(BaseModel):
    status: str = Field(
        description="Strictly one of: TRUE, FALSE, or MISLEADING"
    )

    confidence_score: int = Field(
        description="Confidence score ranging from 0 to 100"
    )

    explanation: str = Field(
        description="Detailed reasoning generated in the user's language"
    )

    sources: list[str] = Field(
        description="Verified evidence URLs retrieved from Tavily or ChromaDB"
    )
```

---

## 🔄 High-Level Agent Workflow

The application follows a modular multi-stage reasoning lifecycle:

```text
User Input
    ↓
Vision Analysis Node (Optional)
    ↓
Hybrid Retrieval Layer
    ↓
ReAct Reasoning Loop
    ↓
Evidence Aggregation
    ↓
Structured Output Validation
    ↓
UI Rendering
```

This architecture enables dynamic execution routing depending on the existence of visual evidence, retrieval confidence, and intermediate reasoning states.

---

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| UI Framework | Streamlit |
| Agent Orchestration | LangGraph & LangChain Core |
| AI Engine | OpenAI SDK via AvalAI Endpoints |
| Vision Processing | GPT-4o |
| Live Web Grounding | Tavily Search API |
| Vector Database | ChromaDB |
| Structured Validation | Pydantic V2 |
| State Persistence | SQLite3 Checkpointer |
| Logging | Python Logging Library |

---

## 🌍 Multilingual Support

The platform supports fully localized bilingual interactions:

- 🇮🇷 Persian (RTL Layout)
- 🇺🇸 English (LTR Layout)

Both the interface and the reasoning outputs dynamically adapt to the user's selected language context.

---

## 📄 License

This project is intended for educational, research, and portfolio demonstration purposes XD.
