import os

if __name__ == "__main__":
    """
    Launches the professional fact checker cleanly from the root workspace directory.
    Execution: python main.py
    """
    print("Launching the Advanced Multi-Modal Fact-Checking Agent...")
    os.system("streamlit run ui/app.py")