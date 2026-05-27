import logging
import os

# Create logs directory if it doesn't exist to prevent FileNotFoundError
os.makedirs('logs', exist_ok=True)

# Configure the custom logger for the application
logger = logging.getLogger("MultiModalRAG")
logger.setLevel(logging.DEBUG)

# Format for the logs: Timestamp | Level | Message
formatter = logging.Formatter('%(asctime)s | %(levelname)s | %(message)s', datefmt='%Y-%m-%d %H:%M:%S')

# 1. Console Handler (Outputs to Terminal for active monitoring)
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(formatter)

# 2. File Handler (Saves to file for historical debugging and tracing)
file_handler = logging.FileHandler('logs/app.log', encoding='utf-8')
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(formatter)

# Prevent duplicate logs by checking existing handlers
if not logger.handlers:
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)