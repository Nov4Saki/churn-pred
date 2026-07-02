import json
import os
import config

def load_registry(path=config.REGISTRY_PATH):
    """
    Loads model registry metadata.
    """
    if os.path.exists(path):
        try:
            with open(path, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading registry: {e}")
    return {"models": []}

def save_registry(registry, path=config.REGISTRY_PATH):
    """
    Saves model registry metadata.
    """
    dirname = os.path.dirname(path)
    if dirname:
        os.makedirs(dirname, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(registry, f, indent=2)

def register_model(model_info, path=config.REGISTRY_PATH):
    """
    Registers a new trained model.
    """
    registry = load_registry(path)
    # If the new model is promoted to 'deployed', we must mark all other deployed models as 'archived'
    if model_info.get("status") == "deployed":
        for m in registry["models"]:
            if m.get("status") == "deployed":
                m["status"] = "archived"
                
    registry["models"].insert(0, model_info)
    save_registry(registry, path)

def get_active_model(path=config.REGISTRY_PATH):
    """
    Returns the metadata of the currently deployed model.
    """
    registry = load_registry(path)
    for m in registry["models"]:
        if m.get("status") == "deployed":
            return m
    return None

def list_models(path=config.REGISTRY_PATH):
    """
    Returns all registered models.
    """
    return load_registry(path).get("models", [])
