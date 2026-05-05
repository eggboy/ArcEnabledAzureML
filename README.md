# ArcEnabledAzureML

Using Azure Arc Enabled Kubernetes to run Small Language Model (Phi-4) with Azure ML Workspace

## Workshop: Fine-tuning Phi-4 Model using Arc-Enabled Kubernetes with Azure ML

This workshop demonstrates how to fine-tune Microsoft's [Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct) model using **LoRA (Low-Rank Adaptation)** on **CPU**, running on any Kubernetes cluster connected to **Azure Arc** with **Azure Machine Learning** capabilities.

### Key Features

- 🔧 **Any Kubernetes** — Use any vanilla Kubernetes cluster (on-premises, edge, or multi-cloud)
- 🧠 **Phi-4 Fine-tuning** — Parameter-efficient fine-tuning using LoRA adapters
- 💻 **CPU-based Training** — No GPU required for demonstration and small-scale training
- ☁️ **Azure ML Integration** — Experiment tracking, model registry, and compute management
- 📊 **MLflow Logging** — Automatic metric tracking during training
- 🎯 **Kubernetes Instance Type** — Explicit CPU and memory requests for training and inference pods
- 🚀 **Arc-Hosted Inference** — Deploy and test the fine-tuned adapter as an Azure ML Kubernetes online endpoint

### Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Azure Cloud                              │
│  ┌──────────────────────┐  ┌─────────────────────────────┐  │
│  │  Azure ML Workspace   │  │  Azure Arc Resource Manager  │  │
│  │  - Experiments        │  │  - Connected Clusters        │  │
│  │  - Model Registry     │  │  - Extensions               │  │
│  │  - Compute Targets    │  │  - Configurations            │  │
│  └──────────┬───────────┘  └──────────────┬──────────────┘  │
└─────────────┼──────────────────────────────┼──────────────────┘
              │          Azure Arc Bridge     │
┌─────────────┼──────────────────────────────┼──────────────────┐
│  ┌──────────┴──────────────────────────────┴───────────────┐  │
│  │              Kubernetes Cluster (Any)                     │  │
│  │  - Arc Agent Pods                                        │  │
│  │  - Azure ML Extension Pods                               │  │
│  │  - Training Job Pod (Phi-4 LoRA Fine-tuning on CPU)      │  │
│  │  - Online Endpoint Pod (Phi-4 LoRA Inference on CPU)     │  │
│  └──────────────────────────────────────────────────────────┘  │
│                 On-premises / Edge / Any Cloud                  │
└────────────────────────────────────────────────────────────────┘
```

### Prerequisites

Before starting this workshop, ensure you have:

- A vanilla Kubernetes cluster up and running
- `kubectl` configured to access your cluster
- An Azure subscription with Owner or Contributor access
- Azure CLI installed (v2.51.0+ recommended for Arc extension workflows; Azure ML CLI v2 requires 2.38.0+)
- Azure CLI extensions: `connectedk8s`, `k8s-extension` 1.2.3+, and `ml`
- Python 3.11
- Jupyter Notebook or JupyterLab
- Cluster capacity for the Azure ML extension, demo training job, and online endpoint pod. Microsoft documents 4 vCPU and 14 GB memory as the minimum for production extension deployments; the notebook creates a `phi4-cpu` instance type with 4-8 vCPU and 24-32 GiB memory for the workload pods.
- Cluster networking that can expose the Azure ML inference router. The notebook defaults to `nodePort`; use `loadBalancer` if your cluster can provision external load balancers.

### Getting Started

1. Clone this repository:
   ```bash
   git clone https://github.com/eggboy/ArcEnabledAzureML.git
   cd ArcEnabledAzureML
   ```

2. Open the workshop notebook:
   ```bash
   cd workshop
   jupyter notebook phi4-finetuning-arc-k8s.ipynb
   ```

3. Follow the step-by-step instructions in the notebook.

### Workshop Structure

| Section | Description |
|---------|-------------|
| **1. Environment Setup** | Install Azure CLI extensions and Python dependencies |
| **2. Prerequisites Check** | Verify Kubernetes cluster and Azure connectivity |
| **3. Azure Arc Connection** | Connect vanilla Kubernetes to Azure Arc |
| **4. Azure ML Extension** | Install training and inference capabilities and create a CPU instance type on the Arc-enabled cluster |
| **5. Azure ML Workspace** | Set up workspace, create the workload namespace, and attach Kubernetes compute |
| **6. Training Data** | Prepare sample fine-tuning dataset |
| **7. Submit Training Job** | Run Phi-4 LoRA fine-tuning on Arc-enabled K8s |
| **8. Register Model** | Save fine-tuned adapter to Azure ML model registry |
| **9. Deploy and Test Model** | Deploy the registered LoRA adapter to an Azure ML Kubernetes online endpoint on Arc-enabled K8s and invoke it |
| **10. Cleanup** | Remove resources (optional) |

### Files

```
workshop/
├── phi4-finetuning-arc-k8s.ipynb   # Main workshop notebook
└── src/
    ├── train.py                     # Phi-4 LoRA fine-tuning training script with Phi3 qkv_proj/o_proj LoRA targets
    ├── score.py                     # Azure ML online endpoint scoring script for LoRA inference
    ├── requirements.txt             # Pinned Python dependencies (installed via uv)
    └── Dockerfile                   # Training environment using uv
```

### References

- [Azure Arc-enabled Kubernetes](https://learn.microsoft.com/en-us/azure/azure-arc/kubernetes/)
- [Azure ML on Arc-enabled Kubernetes](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-attach-kubernetes-anywhere)
- [Microsoft Phi-4 Model Family](https://huggingface.co/microsoft/Phi-4-mini-instruct)
- [Azure SLM Innovator Lab](https://github.com/Azure/slm-innovator-lab)
- [LoRA: Low-Rank Adaptation](https://arxiv.org/abs/2106.09685)
- [PEFT: Parameter-Efficient Fine-Tuning](https://github.com/huggingface/peft)
