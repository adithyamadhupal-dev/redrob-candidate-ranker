"""Configuration for the Redrob hybrid ranking system."""

from __future__ import annotations

from datetime import date
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
MODEL_DIR = PROJECT_ROOT / "models" / "all-MiniLM-L6-v2"

REFERENCE_DATE = date(2026, 7, 1)

DEFAULT_TOP_K = 100
HASH_EMBEDDING_DIM = 384

WEIGHTS = {
    "semantic": 0.28,
    "career": 0.24,
    "skills": 0.18,
    "experience": 0.08,
    "product_company": 0.07,
    "location": 0.05,
    "behavior": 0.08,
    "tie_signal": 0.02,
}

CORE_AI_SKILLS = {
    "machine learning",
    "mlops",
    "nlp",
    "embeddings",
    "vector databases",
    "recommendation systems",
    "search ranking",
    "rag",
    "llms",
    "fine-tuning llms",
    "lora",
    "qlora",
    "faiss",
    "pinecone",
    "qdrant",
    "milvus",
    "elasticsearch",
    "opensearch",
}

SUPPORTING_SKILLS = {
    "python",
    "pytorch",
    "tensorflow",
    "scikit-learn",
    "spark",
    "kafka",
    "airflow",
    "docker",
    "kubernetes",
    "aws",
    "gcp",
    "azure",
    "mlflow",
    "bentoml",
    "databricks",
    "bigquery",
}

POSITIVE_CAREER_TERMS = {
    "embedding",
    "embeddings",
    "retrieval",
    "ranker",
    "ranking",
    "recommendation",
    "recommendations",
    "recommender",
    "search",
    "vector",
    "semantic",
    "nlp",
    "llm",
    "llms",
    "fine-tuning",
    "machine learning",
    "ml model",
    "ml models",
    "production ml",
    "evaluation framework",
    "evaluation frameworks",
    "ndcg",
    "mrr",
    "mean average precision",
    "ab test",
    "a/b",
    "offline benchmark",
    "offline benchmarks",
    "feature pipeline",
    "feature pipelines",
}

PRODUCTION_TERMS = {
    "deployed",
    "production",
    "real users",
    "scale",
    "latency",
    "monitoring",
    "a/b",
    "owned",
    "shipped",
    "built",
    "implemented",
    "maintained",
    "on-call",
}

STRONG_TITLES = {
    "senior ai engineer",
    "lead ai engineer",
    "staff machine learning engineer",
    "senior machine learning engineer",
    "senior nlp engineer",
    "senior software engineer (ml)",
    "applied ml engineer",
    "machine learning engineer",
    "recommendation systems engineer",
    "search engineer",
    "nlp engineer",
    "ai engineer",
    "ml engineer",
    "data scientist",
    "senior data scientist",
}

ADJACENT_TITLES = {
    "senior software engineer",
    "software engineer",
    "backend engineer",
    "data engineer",
    "senior data engineer",
    "analytics engineer",
    "cloud engineer",
    "devops engineer",
}

NEGATIVE_TITLES = {
    "marketing manager",
    "sales executive",
    "hr manager",
    "graphic designer",
    "accountant",
    "civil engineer",
    "mechanical engineer",
    "customer support",
    "content writer",
    "operations manager",
}

SERVICE_INDUSTRIES = {"it services", "consulting", "ai services"}
PRODUCT_INDUSTRIES = {
    "software",
    "saas",
    "fintech",
    "e-commerce",
    "edtech",
    "food delivery",
    "conversational ai",
    "healthtech ai",
    "healthtech",
    "gaming",
    "transportation",
    "ai/ml",
    "internet",
    "adtech",
    "media",
    "voice ai",
    "consumer electronics",
}

PREFERRED_LOCATION_TERMS = {
    "pune": 1.0,
    "noida": 1.0,
    "delhi": 0.9,
    "gurgaon": 0.9,
    "hyderabad": 0.85,
    "mumbai": 0.8,
    "bangalore": 0.72,
}

CV_SPEECH_ROBOTICS_TERMS = {
    "computer vision",
    "image classification",
    "object detection",
    "opencv",
    "yolo",
    "speech recognition",
    "tts",
    "robotics",
    "gan",
    "gans",
    "diffusion",
}
