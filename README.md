# Triton Inference Server — Quickstart Model Deployment

> Deploy a pre-trained model on NVIDIA Triton Inference Server and send inference requests in five steps.

## Overview

### What is this?

A step-by-step toolkit for deploying machine learning models on [NVIDIA Triton Inference Server](https://github.com/triton-inference-server/server). It automates the process of setting up a model repository, launching the server in a Docker container, verifying health, and sending inference requests — the essential workflow for getting any model served through Triton.

### Why use this?

Setting up Triton from scratch requires understanding directory layout conventions, `config.pbtxt` format, Docker flags, health APIs, and client libraries. This project wraps each step into a clear Python script so you can go from a trained model to a running inference endpoint without manually piecing together documentation.

### When to use this?

Use this workflow when you have a trained model in a supported format (ONNX, TensorRT, PyTorch TorchScript, OpenVINO, or Python backend) and want to serve it behind an HTTP/REST or gRPC endpoint.

**Example use cases:**

- Serve an ONNX image classification model (e.g., DenseNet) for real-time inference
- Stand up a local Triton instance for development and testing
- Automate model deployment in a CI/CD pipeline
- Learn the Triton deployment workflow hands-on

---

## Quick Start

### Prerequisites

- Python 3.10+
- Docker (with [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) for GPU)
- ~2 GB disk for the Triton container image and model files

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-triton-inference-server-server-quickstart-model-deployment.git
cd workflow-triton-inference-server-server-quickstart-model-deployment
pip install -r requirements.txt
```

### Basic Usage

Run the entire workflow end-to-end:

```bash
# Step 1-2: Download model and set up repository
python scripts/setup_repository.py

# Step 3: Launch Triton server (GPU)
python scripts/launch_server.py

# Step 4: Wait for server to be ready
python scripts/check_health.py --wait --model-name densenet_onnx

# Step 5: Send an inference request
python scripts/send_inference.py --random --model-name densenet_onnx
```

Or run everything at once:

```bash
python scripts/run_workflow.py
```

For CPU-only systems:

```bash
python scripts/launch_server.py --cpu-only
```

---

## Project Structure

```
workflow-triton-inference-server-server-quickstart-model-deployment/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── triton_config.yaml         # Deployment configuration
├── models/                        # Triton model repository
│   └── densenet_onnx/
│       ├── config.pbtxt           # Model configuration
│       ├── densenet_labels.txt    # Class labels
│       └── 1/                     # Version directory (model downloaded at runtime)
├── src/
│   ├── repository/
│   │   └── setup.py              # Model repo creation and population
│   ├── server/
│   │   └── launcher.py           # Docker-based server launch/stop
│   ├── health/
│   │   └── checker.py            # Health and readiness checks
│   └── client/
│       └── inference.py          # HTTP/gRPC inference + image preprocessing
├── scripts/
│   ├── setup_repository.py       # Step 1-2: Set up model repository
│   ├── launch_server.py          # Step 3: Launch Triton server
│   ├── check_health.py           # Step 4: Verify server health
│   ├── send_inference.py         # Step 5: Send inference requests
│   └── run_workflow.py           # Run all steps end-to-end
├── docker/
│   └── docker-compose.yaml       # Docker Compose for Triton
└── tests/
    ├── test_repository_setup.py
    ├── test_health_checker.py
    └── test_inference_client.py
```

**Why this structure?** The code is organized around the five workflow steps: repository setup, server management, health checking, and inference client. Each concern lives in its own module under `src/`, with corresponding entry-point scripts in `scripts/`. This mirrors how Triton deployments work in practice — separate stages that can be run independently or composed together.

---

## Configuration

All defaults can be overridden via command-line arguments. The `config/triton_config.yaml` file documents the available settings as a reference.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--repo-path` | Path to the model repository | `./models` |
| `--image-tag` | NGC Triton container tag | `24.12` |
| `--cpu-only` | Disable GPU passthrough | `false` |
| `--http-port` | HTTP endpoint port | `8000` |
| `--grpc-port` | gRPC endpoint port | `8001` |
| `--metrics-port` | Prometheus metrics port | `8002` |
| `--model-name` | Target model name | `densenet_onnx` |
| `--protocol` | Client protocol (`http` or `grpc`) | `http` |

---

## Detailed Usage

### Step-by-Step Guide

#### Step 1-2: Set Up Model Repository

Creates the required directory layout and downloads model files:

```bash
python scripts/setup_repository.py --repo-path ./models
```

The resulting structure:

```
models/
└── densenet_onnx/
    ├── config.pbtxt
    ├── densenet_labels.txt
    └── 1/
        └── model.onnx
```

To use your own model, place files following the same pattern: `models/<model-name>/<version>/<model-file>` with an appropriate `config.pbtxt`.

#### Step 3: Launch Triton Server

Start the server in a Docker container:

```bash
# GPU mode
python scripts/launch_server.py

# CPU-only mode
python scripts/launch_server.py --cpu-only

# Custom port
python scripts/launch_server.py --http-port 9000

# Preview command without running
python scripts/launch_server.py --dry-run

# Stop a running server
python scripts/launch_server.py --stop
```

Alternatively, use Docker Compose:

```bash
# GPU
docker compose -f docker/docker-compose.yaml up -d

# CPU-only
docker compose -f docker/docker-compose.yaml --profile cpu up -d
```

#### Step 4: Verify Server Health

Check that the server is ready and models are loaded:

```bash
# Quick check
python scripts/check_health.py

# Wait for readiness (useful after launch)
python scripts/check_health.py --wait

# Check a specific model
python scripts/check_health.py --model-name densenet_onnx --wait
```

You can also use `curl` directly:

```bash
# Server ready?
curl -v localhost:8000/v2/health/ready

# Model ready?
curl -v localhost:8000/v2/models/densenet_onnx/ready

# Server metadata
curl localhost:8000/v2
```

#### Step 5: Send Inference Requests

```bash
# With a real image
python scripts/send_inference.py --image path/to/photo.jpg

# With random data (for testing)
python scripts/send_inference.py --random

# Using gRPC instead of HTTP
python scripts/send_inference.py --random --protocol grpc

# Custom model
python scripts/send_inference.py --random --model-name my_model --input-name input0 --output-name output0
```

### Advanced Options

**Model Control Mode:** Load models selectively instead of all at once:

```bash
python scripts/launch_server.py --model-control-mode explicit
```

**Custom Triton Version:** Use a different NGC container release:

```bash
python scripts/launch_server.py --image-tag 24.08
```

**Environment Variables:**

| Variable | Description |
|----------|-------------|
| `TRITON_HTTP_URL` | Override default server URL |
| `CUDA_VISIBLE_DEVICES` | Control GPU visibility |

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Adding a New Model

1. Create `models/<model-name>/<version>/` and place your model file
2. Write a `config.pbtxt` in `models/<model-name>/` (or let Triton auto-generate for ONNX/TensorRT)
3. Test with `python scripts/check_health.py --model-name <model-name> --wait`

---

## References

- [Triton Inference Server](https://github.com/triton-inference-server/server) — source repository
- [Triton Quickstart Guide](https://triton-inference-server.github.io/server/getting_started/quickstart/) — official documentation
- [Triton Client Libraries](https://github.com/triton-inference-server/client) — Python/C++ client SDK
- [Model Repository Layout](https://triton-inference-server.github.io/server/user_guide/model_repository/) — directory structure reference
- [Model Configuration](https://triton-inference-server.github.io/server/user_guide/model_configuration/) — config.pbtxt reference

---

## License

This project is provided under the [MIT License](LICENSE).
