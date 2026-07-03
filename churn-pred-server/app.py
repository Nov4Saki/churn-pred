from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import os
import sys
import uvicorn
from fastapi.middleware.cors import CORSMiddleware

# Add current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import config
from api.routes import router, load_training_status, prewarm_caches
from ml import train

app = FastAPI(
    title="ChurnGuard Prediction Server",
    description="REST API server and web interface for predicting customer churn and managing model retraining pipelines.",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS — allow React dev server to reach API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from fastapi.responses import JSONResponse
import time

# In-memory rate limiting cache
RATE_LIMIT_CACHE = {}
RATE_LIMIT_WINDOW = 60 # seconds
RATE_LIMIT_MAX_REQUESTS = 60 # per minute

@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    if request.url.path.startswith("/api/"):
        client_ip = request.client.host if request.client else "unknown"
        now = time.time()
        
        # Clean up old timestamps
        timestamps = RATE_LIMIT_CACHE.get(client_ip, [])
        timestamps = [t for t in timestamps if now - t < RATE_LIMIT_WINDOW]
        
        if len(timestamps) >= RATE_LIMIT_MAX_REQUESTS:
            return JSONResponse(
                status_code=429,
                content={"detail": "Too many requests. Rate limit exceeded."}
            )
            
        timestamps.append(now)
        RATE_LIMIT_CACHE[client_ip] = timestamps
        
    return await call_next(request)


# Mount Static Files
base_dir = os.path.dirname(os.path.abspath(__file__))
app.mount("/static", StaticFiles(directory=os.path.join(base_dir, "static")), name="static")

# Initialize Jinja2 Templates
templates = Jinja2Templates(directory=os.path.join(base_dir, "templates"))

# Include REST Router
app.include_router(router)

from ml import scheduler

@app.on_event("startup")
def startup_event():
    if not initialize_app():
        print("CRITICAL ERROR: Application initialization failed!")
    scheduler.start_scheduler()

@app.on_event("shutdown")
def shutdown_event():
    scheduler.stop_scheduler()


# Web UI Routes
@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    return templates.TemplateResponse("dashboard.html", {"request": request})

@app.get("/customers", response_class=HTMLResponse)
async def customers(request: Request):
    return templates.TemplateResponse("customers.html", {"request": request})

@app.get("/performance", response_class=HTMLResponse)
async def performance(request: Request):
    return templates.TemplateResponse("performance.html", {"request": request})

@app.get("/retraining", response_class=HTMLResponse)
async def retraining(request: Request):
    return templates.TemplateResponse("retraining.html", {"request": request})

@app.get("/eda", response_class=HTMLResponse)
async def eda(request: Request):
    return templates.TemplateResponse("eda.html", {"request": request})

def initialize_app():
    """
    Validates environment, initializes database, pre-populates prediction table if empty,
    and runs first-time model training if missing.
    """
    print("=== ChurnGuard FastAPI System Initializing ===")
    
    # Check if dataset exists
    if not os.path.exists(config.DATA_PATH):
        print(f"CRITICAL ERROR: Dataset not found at: {config.DATA_PATH}")
        print("Please place telecom_churn_data.csv in the data/ directory.")
        return False
        
    # Check if model exists, if not, train it
    if not os.path.exists(config.MODEL_PATH) or not os.path.exists(os.path.join(config.MODEL_DIR, 'training_info.json')):
        print("No pre-trained model found. Initiating first-time model training pipeline...")
        try:
            train.train_model()
            print("First-time training pipeline completed successfully!")
        except Exception as e:
            print(f"CRITICAL ERROR during training: {e}")
            return False
    else:
        print("Loaded existing pre-trained model and evaluation metrics.")
        
    # Initialize SQLite Database
    try:
        from ml import database
        import pandas as pd
        from ml import predict
        
        database.init_db()
        
        # Pre-populate DB if empty
        db_stats = database.get_prediction_stats()
        if db_stats['total'] == 0:
            print("Predictions database is empty. Pre-populating with baseline predictions...")
            df = pd.read_csv(config.DATA_PATH, nrows=150)
            predictions = predict.predict_batch(df)
            database.store_predictions(predictions, batch_id="baseline-init-batch")
            print(f"Successfully pre-populated predictions DB with {len(predictions)} records.")
    except Exception as e:
        print(f"ERROR initializing/populating database: {e}")
        return False
        
    load_training_status()
    
    # Pre-warm all caches so page loads are instant
    prewarm_caches()
    
    print("=== Initialization Completed successfully ===")
    return True

if __name__ == '__main__':
    # Start uvicorn server; initialization is handled by startup_event
    uvicorn.run("app:app", host=config.HOST, port=config.PORT, reload=config.DEBUG)
