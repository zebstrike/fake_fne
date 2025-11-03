from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from dotenv import load_dotenv
import os

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")
if DATABASE_URL is None:
    raise ValueError("❌ DATABASE_URL not found. Check your .env file.")
engine = create_engine(DATABASE_URL)
sessionLocal = sessionmaker(bind = engine, autoflush=False, autocommit=False)
base = declarative_base()
