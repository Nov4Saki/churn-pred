# Azure ML Deployment Instructions

This directory contains scripts to deploy the champion ChurnGuard model to Azure Machine Learning as a Managed Online Endpoint.

## Prerequisites

1. Install the Azure CLI:
   ```bash
   curl -sL https://aka.ms/InstallAzureCLIDeb | sudo bash
   ```
2. Install the Azure ML extension:
   ```bash
   az extension add -n ml
   ```
3. Install the Azure ML python SDK:
   ```bash
   pip install azure-ai-ml azure-identity PyYAML
   ```
4. Authenticate to your Azure subscription:
   ```bash
   az login
   ```

## Deploying the Model

1. **Configure Settings**: Update your Azure Subscription ID, Resource Group, and Workspace Name in [deploy_config.yml](deploy_config.yml).
2. **Register the Model**: Run the model registration script to upload and track your model binary in your Azure ML Workspace:
   ```bash
   python register_model.py
   ```
3. **Deploy Endpoint**: Run the deployment script to create a managed endpoint and route 100% traffic to your model:
   ```bash
   python deploy_endpoint.py
   ```

## Testing the Endpoint

Once deployed, you can test the REST API endpoint using the Azure ML studio UI or curl.

Example test payload:
```json
{
  "data": [
    {
      "mobile_number": 9999990001,
      "arpu_8": 200.0,
      "arpu_7": 150.0,
      "arpu_6": 180.0,
      "total_og_mou_8": 30.0,
      "total_og_mou_7": 45.0,
      "total_og_mou_6": 40.0,
      "total_ic_mou_8": 15.0,
      "total_ic_mou_7": 20.0,
      "total_ic_mou_6": 25.0,
      "total_rech_amt_8": 220,
      "total_rech_amt_7": 180,
      "total_rech_amt_6": 200,
      "total_rech_num_8": 4,
      "total_rech_num_7": 3,
      "total_rech_num_6": 5,
      "aon": 500,
      "vol_2g_mb_8": 0.0,
      "vol_2g_mb_7": 0.0,
      "vol_2g_mb_6": 0.0,
      "vol_3g_mb_8": 0.0,
      "vol_3g_mb_7": 0.0,
      "vol_3g_mb_6": 0.0
    }
  ]
}
```
