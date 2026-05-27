import streamlit as st
import sys
import os
import uuid
from langchain_core.messages import HumanMessage

# Append the project root to sys.path to allow imports from the core module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.agent import agent_pipeline
from utils.logger import logger

# Session State Initialization
if "lang" not in st.session_state:
    st.session_state.lang = "fa"
if "history" not in st.session_state:
    st.session_state.history = []
if "current_result" not in st.session_state:
    st.session_state.current_result = None

# Helper Functions
def set_language(lang_code: str):
    """Updates the active language in the session state."""
    st.session_state.lang = lang_code

def clear_results():
    """Clears the current validation result to prep the UI for a new query."""
    st.session_state.current_result = None

def get_texts() -> dict:
    """Returns localized strings based on the selected language."""
    if st.session_state.lang == "fa":
        return {
            "title": "🪄 اعتبارسنجی جادویی چندوجهی",
            "tab_main": "✨ بررسی ادعا",
            "tab_history": "📜 تاریخچه",
            "input_label": "متن خبر یا ادعای خود را بنویسید...",
            "btn_label": "اجرای ایجنت 🚀",
            "loading": "در حال استدلال...",
            "status": "وضعیت:",
            "confidence": "درصد اطمینان:",
            "explanation": "استدلال عامل هوشمند:",
            "sources": "منابع:",
            "no_history": "هنوز عملیاتی انجام نشده است.",
            "placeholder_result": "آماده دریافت اطلاعات...",
            "upload_label": "آپلود تصویر (اختیاری)"
        }
    else:
        return {
            "title": "🪄 Multi-Modal Fact Checker",
            "tab_main": "✨ Validation",
            "tab_history": "📜 History",
            "input_label": "Type the claim here...",
            "btn_label": "Run Agent 🚀",
            "loading": "Reasoning...",
            "status": "Verdict:",
            "confidence": "Confidence:",
            "explanation": "Agent Reasoning:",
            "sources": "Sources:",
            "no_history": "No executions yet.",
            "placeholder_result": "Awaiting input...",
            "upload_label": "Upload Image (Optional)"
        }

def load_custom_ui_styles():
    """
    Injects custom CSS to apply a professional dark gray/slate theme, 
    symmetric layouts, locked viewport to prevent scrolling, and proper alignment.
    """
    css = """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Baloo+Bhaijaan+2:wght@400;600;800&family=Lalezar&family=Fredoka:wght@400;500;600&display=swap');

    /* Solid Dark Theme Palette (Professional Gray/Black) */
    :root {
        --bg-main: #121212;
        --bg-container: #1e1e24;
        --text-main: #e0e0e0;
        --text-dim: #9aa0a6;
        --border-color: #333333;
        --accent: #4a90e2;
    }

    /* Lock viewport and apply main background */
    html, body, .stApp { 
        background-color: var(--bg-main) !important;
        color: var(--text-main) !important;
        overflow: hidden !important; 
        height: 100vh !important; 
    }
    
    /* Fix clipping issue by adding proper top padding */
    .block-container { 
        padding-top: 3.5rem !important; 
        padding-bottom: 0rem !important; 
        max-width: 95% !important; 
    }
    
    /* Dark Theme for Text Areas */
    .stTextArea textarea { 
        background-color: var(--bg-container) !important;
        color: var(--text-main) !important;
        border-radius: 10px !important; 
        border: 1px solid var(--border-color) !important; 
    }
    
    /* Dark Theme for Containers and Expanders */
    [data-testid="stVerticalBlockBorderWrapper"], .stExpander {
        background-color: var(--bg-container) !important;
        border-color: var(--border-color) !important;
        border-radius: 10px !important;
    }
    
    /* Headers and Text coloring */
    h1, h2, h3, h4, p, span, div, label { color: var(--text-main) !important; }
    h1 { 
        margin-top: 0 !important; 
        padding-top: 0 !important; 
        line-height: 1.1 !important; 
        font-size: 2.8rem !important; 
        color: #ffffff !important; 
    }
    
    /* Tab Styling for Dark Theme */
    .stTabs [data-baseweb="tab-list"] { background-color: transparent !important; }
    .stTabs [data-baseweb="tab"] { color: var(--text-dim) !important; }
    .stTabs [aria-selected="true"] { color: #ffffff !important; border-bottom-color: var(--accent) !important; }
    
    /* Compact elements */
    [data-testid="stMetricValue"] { font-size: 1.5rem !important; color: #ffffff !important; }
    .stAlert { padding: 0.5rem !important; background-color: var(--bg-container) !important; border: 1px solid var(--border-color) !important; }
    
    [data-testid="stExpander"] details summary svg {
        display: none !important;
    }
    """

    # Apply directionality and fonts based on language
    if st.session_state.lang == "fa":
        css += """
        html, body, [class*="css"], p, div, span, label, button, .stTextArea textarea {
            font-family: 'Baloo Bhaijaan 2', sans-serif !important;
            direction: rtl !important; text-align: right !important; font-size: 1rem !important; 
        }
        h1, h2, h3, h4, .stTabs [data-baseweb="tab"] { font-family: 'Lalezar', cursive !important; }
        """
    else:
        css += """
        html, body, [class*="css"], p, div, span, label, button, .stTextArea textarea {
            font-family: 'Fredoka', sans-serif !important;
            direction: ltr !important; text-align: left !important; font-size: 0.95rem !important; 
        }
        h1, h2, h3, h4, .stTabs [data-baseweb="tab"] { font-weight: 600 !important; }
        """
        
    css += "</style>"
    st.markdown(css, unsafe_allow_html=True)

# Main Application Flow
def main():
    # Initialize the page with a collapsed sidebar to maximize main space
    st.set_page_config(page_title="Agentic Fact Checker", layout="wide", page_icon="🪄", initial_sidebar_state="collapsed")
    load_custom_ui_styles()
    texts = get_texts()

    # Application Header with vertical alignment
    header_col1, header_col2, header_col3 = st.columns([6, 1, 1], vertical_alignment="center")
    with header_col1:
        st.markdown(f"<h1 style='margin:0; padding:0;'>{texts['title']}</h1>", unsafe_allow_html=True)
    with header_col2:
        st.button("🇮🇷 فارـسی", type="primary" if st.session_state.lang == "fa" else "secondary", 
                  on_click=set_language, args=("fa",), use_container_width=True)
    with header_col3:
        st.button("🇬🇧 English", type="primary" if st.session_state.lang == "en" else "secondary", 
                  on_click=set_language, args=("en",), use_container_width=True)

    st.markdown("<hr style='margin-top: 5px; margin-bottom: 10px; border-color: #333;'>", unsafe_allow_html=True)

    tab_main, tab_hist = st.tabs([texts["tab_main"], texts["tab_history"]])

    with tab_main:
        col_input, col_result = st.columns([1, 1.2], gap="medium")

        # LEFT COLUMN: Inputs
        with col_input:
            user_claim = st.text_area(label="hidden", label_visibility="collapsed", 
                                      height=100, placeholder=texts["input_label"],
                                      on_change=clear_results)
            
            uploaded_image = st.file_uploader(texts["upload_label"], 
                                              type=["png", "jpg", "jpeg"],
                                              on_change=clear_results)
            
            # Show image thumbnail if uploaded
            if uploaded_image is not None:
                st.image(uploaded_image, width=100)
            
            submit_btn = st.button(texts["btn_label"], type="primary", use_container_width=True)

        # RIGHT COLUMN: Validation Results
        with col_result:
            # Main result container locked to a specific height
            with st.container(height=420, border=True):
                if submit_btn:
                    if not user_claim.strip():
                        st.warning("ابتدا متن را وارد کنید." if st.session_state.lang == "fa" else "Enter text first.")
                    else:
                        clear_results()
                        with st.spinner(texts["loading"]):
                            image_bytes = uploaded_image.getvalue() if uploaded_image else None
                            initial_state = {
                                "messages": [HumanMessage(content=user_claim)],
                                "image_bytes": image_bytes
                            }
                            
                            # Session tracking for Checkpointer
                            thread_config = {"configurable": {"thread_id": str(uuid.uuid4())}}
                            
                            try:
                                final_state = agent_pipeline.invoke(initial_state, config=thread_config)
                                st.session_state.current_result = final_state["final_result"]
                                st.session_state.history.insert(0, {"claim": user_claim, "result": st.session_state.current_result})
                            except Exception as e:
                                logger.error(f"Agent Execution Error: {e}")
                                st.error("A critical error occurred during agent execution. Please check logs.")

                # Render output dynamically
                if st.session_state.current_result:
                    res = st.session_state.current_result
                    status_val = res.get('status', 'ERROR')
                    
                    res_col1, res_col2 = st.columns(2)
                    with res_col1:
                        if status_val == "TRUE":
                            st.success(f"{texts['status']} {status_val} ✅")
                        elif status_val == "FALSE":
                            st.error(f"{texts['status']} {status_val} ❌")
                        else:
                            st.warning(f"{texts['status']} {status_val} ⚠️")
                    with res_col2:
                        st.metric(label=texts["confidence"], value=f"{res.get('confidence_score', 0)}%")
                    
                    st.markdown(f"**{texts['explanation']}**")
                    st.info(res.get('explanation', ''))
                    
                    st.markdown(f"**{texts['sources']}**")
                    sources = res.get('sources', [])
                    if sources:
                        for src in sources:
                            st.markdown(f"🔗 {src}")
                    else:
                        st.write("ندارد" if st.session_state.lang == "fa" else "None")
                        
                elif not submit_btn:
                    st.markdown(f"<div style='text-align: center; color: #555; margin-top: 100px;'>{texts['placeholder_result']}</div>", unsafe_allow_html=True)

    # HISTORY TAB
    with tab_hist:
        with st.container(height=420, border=True):
            if not st.session_state.history:
                st.info(texts["no_history"])
            else:
                for item in st.session_state.history:
                    with st.expander(f"{item['claim'][:60]}"):
                        res = item['result']
                        st.write(f"**{texts['status']}** {res.get('status')}")
                        st.write(f"**{texts['explanation']}** {res.get('explanation')}")

if __name__ == "__main__":
    main()