import os
import yaml
from azure.ai.ml import MLClient
from azure.ai.ml.entities import Model
from azure.identity import DefaultAzureCredential

def main():
    print("Loading deploy configuration...")
    config_path = os.path.join(os.path.dirname(__file__), 'deploy_config.yml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    print("Authenticating with Azure...")
    ml_client = MLClient(
        credential=DefaultAzureCredential(),
        subscription_id=config['subscription_id'],
        resource_group_name=config['resource_group'],
        workspace_name=config['workspace_name']
    )

    model_path = os.path.join(os.path.dirname(__file__), config['model']['path'])
    
    print(f"Registering model from path: {model_path}...")
    model = Model(
        path=model_path,
        name=config['model']['name'],
        description=config['model']['description'],
        type="custom_model"
    )

    registered_model = ml_client.models.create_or_update(model)
    print(f"Successfully registered model! Version: {registered_model.version}")

if __name__ == "__main__":
    main()
