from fastapi import Security, HTTPException, status
from fastapi.security.api_key import APIKeyHeader
import config

API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)

def verify_api_key(api_key: str = Security(API_KEY_HEADER)):
    """
    FastAPI dependency to verify request API key headers.
    Bypasses validation if API_AUTH_ENABLED is False in config.
    """
    if not getattr(config, 'API_AUTH_ENABLED', False):
        return True
        
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="API Key missing in header (use X-API-Key header)"
        )
        
    valid_keys = getattr(config, 'API_KEYS', [])
    if api_key not in valid_keys:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid API Key"
        )
        
    return True
