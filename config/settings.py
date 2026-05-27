import os
from dotenv import load_dotenv

# Load environment variables from the .env file
load_dotenv()

# API Configuration
AVALAI_API_KEY = os.getenv("AVALAI_API_KEY")
AVALAI_BASE_URL = os.getenv("AVALAI_BASE_URL", "https://api.avalai.ir/v1")
AVALAI_MODEL = os.getenv("AVALAI_MODEL", "gpt-4o") # Using a model capable of complex reasoning

if not AVALAI_API_KEY:
    raise ValueError("CRITICAL: AVALAI_API_KEY is missing in the environment variables.")