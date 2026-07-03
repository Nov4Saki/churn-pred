import os
import yaml
from azure.ai.ml import MLClient
from azure.ai.ml.entities import ManagedOnlineEndpoint, ManagedOnlineDeployment, CodeConfiguration, Environment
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

    endpoint_name = config['endpoint']['name']

    # 1. Create or Update Endpoint
    print(f"Creating/Updating managed online endpoint: {endpoint_name}...")
    endpoint = ManagedOnlineEndpoint(
        name=endpoint_name,
        description=config['endpoint']['description'],
        auth_mode=config['endpoint']['auth_mode']
    )
    
    ml_client.begin_create_or_update(endpoint).result()
    print(f"Endpoint {endpoint_name} created successfully.")

    # 2. Define Environment
    print("Creating/Updating environment...")
    env = Environment(
        name=config['model']['name'] + "-env",
        conda_file=os.path.join(os.path.dirname(__file__), "environment.yml"),
        image="mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu20.04"
    )

    # 3. Create or Update Deployment
    deployment_name = config['deployment']['name']
    print(f"Creating/Updating deployment: {deployment_name}...")
    
    model = ml_client.models.get(name=config['model']['name'], label="latest")
    
    deployment = ManagedOnlineDeployment(
        name=deployment_name,
        endpoint_name=endpoint_name,
        model=model,
        environment=env,
        code_configuration=CodeConfiguration(
            code=os.path.dirname(__file__),
            scoring_script="score.py"
        ),
        instance_type=config['deployment']['instance_type'],
        instance_count=config['deployment']['instance_count']
    )

    ml_client.begin_create_or_update(deployment).result()
    print(f"Deployment {deployment_name} completed.")

    # 4. Route traffic to the deployment
    print("Routing 100% traffic to the deployment...")
    endpoint.traffic = {deployment_name: 100}
    ml_client.begin_create_or_update(endpoint).result()
    print("Traffic routing completed successfully.")

if __name__ == "__main__":
    main()
