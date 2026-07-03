import os
import pandas as pd
import config

# In-memory cache for the loaded DataFrame to avoid re-reading the 80MB CSV on every request
_CACHED_DF = None
_CACHED_SOURCE_TYPE = None

def invalidate_cache():
    """Clears the cached DataFrame so the next ingest_data() call re-reads from source."""
    global _CACHED_DF, _CACHED_SOURCE_TYPE
    _CACHED_DF = None
    _CACHED_SOURCE_TYPE = None
    print("[data_ingestion] DataFrame cache invalidated.")

def load_from_csv(path):
    """
    Loads data from a local CSV file.
    """
    print(f"Loading data from CSV: {path}")
    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV file not found at: {path}")
    return pd.read_csv(path)

def load_from_sql(connection_string, query):
    """
    Loads data from a SQL database using SQLAlchemy.
    """
    print(f"Loading data from SQL. Connection: {connection_string}")
    try:
        from sqlalchemy import create_engine
        engine = create_engine(connection_string)
        # Using connection block to ensure cleanup
        with engine.connect() as conn:
            df = pd.read_sql(query, conn)
        print(f"Successfully loaded {len(df)} rows from SQL.")
        return df
    except ImportError:
        print("Warning: sqlalchemy not installed. Falling back to sqlite3 for direct connection.")
        import sqlite3
        # Handle SQLite database path directly if it's an SQLite URI or file
        db_path = connection_string.replace("sqlite:///", "")
        conn = sqlite3.connect(db_path)
        try:
            df = pd.read_sql_query(query, conn)
            return df
        finally:
            conn.close()
    except Exception as e:
        raise RuntimeError(f"Failed to load data from SQL: {e}")

def load_from_azure_blob(container, blob_name):
    """
    Loads data from Azure Blob Storage.
    Note: Requires azure-storage-blob to be installed.
    """
    print(f"Attempting to load from Azure Blob Storage. Container: {container}, Blob: {blob_name}")
    try:
        from azure.storage.blob import BlobServiceClient
        # Retrieve connection string from env or config if present
        connect_str = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
        if not connect_str:
            raise ValueError("AZURE_STORAGE_CONNECTION_STRING environment variable not set.")
        
        blob_service_client = BlobServiceClient.from_connection_string(connect_str)
        blob_client = blob_service_client.get_blob_client(container=container, blob=blob_name)
        
        # Download blob content as bytes
        download_stream = blob_client.download_blob()
        data_bytes = download_stream.readall()
        
        import io
        return pd.read_csv(io.BytesIO(data_bytes))
    except ImportError:
        # Graceful fallback: describe how to use it, and simulate/stub behavior
        err_msg = (
            "Azure Blob storage client libraries (azure-storage-blob) are not installed. "
            "To use this feature, run: pip install azure-storage-blob"
        )
        print(f"Error: {err_msg}")
        raise ImportError(err_msg)
    except Exception as e:
        raise RuntimeError(f"Failed to download from Azure Blob: {e}")

def load_from_stream():
    """
    Simulates streaming behavior.
    Loads the historical CSV, checks if there is new data in the staging path,
    merges them, and returns the combined behavior data.
    """
    print("Simulating streaming data ingestion...")
    hist_df = load_from_csv(config.DATA_PATH)
    
    if os.path.exists(config.STREAMING_STAGING_PATH):
        print(f"Staging file found: {config.STREAMING_STAGING_PATH}. Ingesting streaming updates.")
        stream_df = pd.read_csv(config.STREAMING_STAGING_PATH)
        # Combine historical and streaming data, aligning by mobile_number if applicable
        # Or simply concatenating if they are new customer profiles/activities
        combined_df = pd.concat([hist_df, stream_df], ignore_index=True)
        # Drop duplicates based on mobile_number to keep latest status if there's overlap
        if 'mobile_number' in combined_df.columns:
            combined_df = combined_df.drop_duplicates(subset=['mobile_number'], keep='last')
        print(f"Combined data shape: {combined_df.shape} (added {len(combined_df) - len(hist_df)} streaming records)")
        return combined_df
    
    print("No streaming staging file found. Returning baseline historical data.")
    return hist_df

def ingest_data(source_type=None, force_reload=False):
    """
    Unified entry point for data ingestion based on config.
    Returns a cached DataFrame copy on subsequent calls to avoid repeated disk I/O.
    Pass force_reload=True to bypass the cache (e.g., after new data upload).
    """
    global _CACHED_DF, _CACHED_SOURCE_TYPE
    
    if source_type is None:
        source_type = getattr(config, 'DATA_SOURCE_TYPE', 'csv')
    source_type = source_type.lower()
    
    # Return cached copy if available and source type hasn't changed
    if not force_reload and _CACHED_DF is not None and _CACHED_SOURCE_TYPE == source_type:
        return _CACHED_DF.copy()
    
    print(f"[data_ingestion] Reading data from source (type={source_type})...")
    
    if source_type == 'csv':
        df = load_from_csv(config.DATA_PATH)
    elif source_type == 'sql':
        conn_str = getattr(config, 'SQL_CONNECTION_STRING', 'sqlite:///churnguard.db')
        query = getattr(config, 'SQL_QUERY', 'SELECT * FROM customers')
        df = load_from_sql(conn_str, query)
    elif source_type == 'blob':
        container = getattr(config, 'AZURE_CONTAINER', 'churn-data')
        blob_name = getattr(config, 'AZURE_BLOB_NAME', 'telecom_churn_data.csv')
        df = load_from_azure_blob(container, blob_name)
    elif source_type == 'stream':
        df = load_from_stream()
    else:
        raise ValueError(f"Unknown data source type configured: {source_type}")
    
    # Cache the result
    _CACHED_DF = df
    _CACHED_SOURCE_TYPE = source_type
    print(f"[data_ingestion] Cached {len(df)} rows in memory.")
    
    return df.copy()

