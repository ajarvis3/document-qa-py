import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    SECRET_KEY = os.getenv('SECRET_KEY', 'change-me')
    DEBUG = os.getenv('FLASK_DEBUG', 'False').lower() in ('1', 'true', 'yes')
    # No DB for this scaffold; keep placeholder for future DATABASE_URL
    DATABASE_URL = os.getenv('DATABASE_URL', '')

