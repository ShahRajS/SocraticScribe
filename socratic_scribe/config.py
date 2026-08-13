import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class Settings:
    # Google Gemini API key
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")

    # MongoDB Atlas Connection
    MONGODB_URI: str = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
    DATABASE_NAME: str = os.getenv("DATABASE_NAME", "socratic_scribe")
    
    # Model selection (e.g. gemini-2.5-pro, or groq/llama3-70b-8192)
    MODEL_NAME: str = os.getenv("MODEL_NAME", "gemini-2.5-pro")

settings = Settings()
