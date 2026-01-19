#!/bin/bash

# Script to run VLLM in Docker and then run evaluation
# Usage: ./scripts/run_eval.sh [config_path] [container_name] [port] [cuda_devices] [tensor_parallel_size]

set -e  # Exit on error

# Docker/VLLM Configuration
MODEL_NAME=starcoder2-3b
CONTAINER_NAME=vllm-$MODEL_NAME
VLLM_PORT=8321
CUDA_DEVICES=2,3
TENSOR_PARALLEL_SIZE=2
GPU_MEMORY_UTIL=0.9
MAX_MODEL_LEN=16384
DTYPE="bfloat16"

# Evaluation Configuration
BASE_URL="http://localhost:${VLLM_PORT}"
SERVED_MODEL_NAME="${MODEL_NAME}"
API_KEY="xxx"
TOKENIZER_PATH="/data/vinhnq7/model_hub/${MODEL_NAME}"  # Adjust if tokenizer path differs from model name
MODEL_TYPE="starcoder"      # Model type: "starcoder" or "qwencoder"
PROMPT_FORMAT="codegen"     # Prompt format: "codegen" or "fim"
LANGUAGE="python"  # python or java
DATASET_PATH="/data/vinhnq7/zai-code-autocomplete/resources/benchmarks/repobench_${LANGUAGE}_v1.1"
START_DATE="2023-12-01"
END_DATE="2023-12-31"
LEVELS=("2k" "4k" "8k" "12k" "16k")
TEMPERATURE=0.2
TOP_P=0.95
MAX_NEW_TOKENS=128
MAX_TOKEN_NUMS=15800
BATCH_SIZE=128
MAX_CONCURRENT_REQUESTS=10  # Limit concurrent API requests to avoid connection resets
MAX_RETRIES=3               # Retry failed requests
RETRY_DELAY=1.0             # Base delay between retries (exponential backoff)
RES_DIR="/data/vinhnq7/zai-code-autocomplete/results"
LOG_DIR="/data/vinhnq7/zai-code-autocomplete/logs/eval"

# Generate config file name with timestamp
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
CONFIG_DIR="/data/vinhnq7/zai-code-autocomplete/configs"
CONFIG_PATH="${CONFIG_DIR}/repobench_${MODEL_NAME}_${LANGUAGE}_${TIMESTAMP}.yaml"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}VLLM Evaluation Runner${NC}"
echo -e "${GREEN}========================================${NC}"
echo "Model: ${MODEL_NAME}"
echo "Container: ${CONTAINER_NAME}"
echo "Port: ${VLLM_PORT}"
echo "CUDA Devices: ${CUDA_DEVICES}"
echo "Tensor Parallel Size: ${TENSOR_PARALLEL_SIZE}"
echo "Language: ${LANGUAGE}"
echo "Model Type: ${MODEL_TYPE}"
echo "Prompt Format: ${PROMPT_FORMAT}"
echo ""

# Create configs directory if it doesn't exist
mkdir -p "${CONFIG_DIR}"

# Generate config file on the fly
echo -e "${YELLOW}Generating config file: ${CONFIG_PATH}${NC}"
cat > "${CONFIG_PATH}" << EOF
# RepoBench Evaluation Configuration
# Generated automatically by run_eval.sh on $(date)

# VLLM Server Configuration
base_url: "${BASE_URL}"
served_model_name: "${SERVED_MODEL_NAME}"
api_key: "${API_KEY}"

# Tokenizer Configuration
tokenizer_path: "${TOKENIZER_PATH}"

# Language
language: "${LANGUAGE}"

# Dataset Configuration
dataset_path: "${DATASET_PATH}"
start_date: "${START_DATE}"
end_date: "${END_DATE}"
levels:
EOF

# Add levels array
for level in "${LEVELS[@]}"; do
    echo "  - \"${level}\"" >> "${CONFIG_PATH}"
done

# Add remaining config
cat >> "${CONFIG_PATH}" << EOF

# Generation Parameters
temperature: ${TEMPERATURE}
top_p: ${TOP_P}
max_new_tokens: ${MAX_NEW_TOKENS}

# Prompt Configuration
max_token_nums: ${MAX_TOKEN_NUMS}

# Processing Configuration
batch_size: ${BATCH_SIZE}
max_concurrent_requests: ${MAX_CONCURRENT_REQUESTS}  # Limit concurrent API requests
max_retries: ${MAX_RETRIES}                          # Retry failed requests
retry_delay: ${RETRY_DELAY}                          # Base delay for exponential backoff

# Model Configuration
model_type: "${MODEL_TYPE}"      # Model type: "starcoder" or "qwencoder"
prompt_format: "${PROMPT_FORMAT}"  # Prompt format: "codegen" or "fim"

# Output Configuration
res_dir: "${RES_DIR}"
log_dir: "${LOG_DIR}"
EOF

echo -e "${GREEN}✓ Config file generated: ${CONFIG_PATH}${NC}"
echo ""

# Function to check if container is running
container_exists() {
    docker ps -a --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"
}

container_running() {
    docker ps --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"
}

# Function to wait for VLLM to be healthy
wait_for_vllm() {
    local max_attempts=60
    local attempt=0
    local base_url="http://localhost:${VLLM_PORT}"
    
    echo -e "${YELLOW}Waiting for VLLM to be ready...${NC}"
    
    while [ $attempt -lt $max_attempts ]; do
        # Try health endpoint
        if curl -s -f "${base_url}/health" > /dev/null 2>&1; then
            echo -e "${GREEN}✓ VLLM is healthy!${NC}"
            return 0
        fi
        
        # Try models endpoint as fallback
        if curl -s -f "${base_url}/v1/models" > /dev/null 2>&1; then
            echo -e "${GREEN}✓ VLLM is responding!${NC}"
            return 0
        fi
        
        attempt=$((attempt + 1))
        if [ $((attempt % 5)) -eq 0 ]; then
            echo -e "${YELLOW}  Still waiting... (attempt ${attempt}/${max_attempts})${NC}"
        fi
        sleep 2
    done
    
    echo -e "${RED}✗ VLLM failed to become healthy after ${max_attempts} attempts${NC}"
    return 1
}

# Stop and remove existing container if it exists
if container_exists; then
    echo -e "${YELLOW}Removing existing container: ${CONTAINER_NAME}${NC}"
    docker rm -f "${CONTAINER_NAME}" > /dev/null 2>&1 || true
fi

# Start VLLM container
echo -e "${GREEN}Starting VLLM container...${NC}"
docker run \
    --gpus all \
    -dit \
    --net=host \
    --rm \
    --shm-size=20G \
    --ulimit memlock=-1 \
    -e CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" \
    -e VLLM_LOGGING_LEVEL="DEBUG" \
    --name "${CONTAINER_NAME}" \
    -v "/data/vinhnq7/model_hub:/work" \
    -w /work \
    vllm/vllm-openai:v0.10.2 \
    --model "${MODEL_NAME}" \
    --served_model_name "${MODEL_NAME}" \
    --port "${VLLM_PORT}" \
    --gpu-memory-utilization "${GPU_MEMORY_UTIL}" \
    --dtype ${DTYPE} \
    --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
    --enable-log-requests \
    --max-model-len "${MAX_MODEL_LEN}"

# Wait for VLLM to be ready
if ! wait_for_vllm; then
    echo -e "${RED}Failed to start VLLM. Check container logs:${NC}"
    echo "  docker logs ${CONTAINER_NAME}"
    exit 1
fi

echo ""
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}Starting Evaluation${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""

# Run evaluation
source /data/miniconda/bin/activate
conda activate code-autocomplete
nohup python run_eval.py --benchmark repobench --config_path "${CONFIG_PATH}" > "${LOG_DIR}/eval.log" 2>&1 &

EVAL_EXIT_CODE=$?

echo ""
if [ $EVAL_EXIT_CODE -eq 0 ]; then
    echo -e "${GREEN}✓ Evaluation completed successfully!${NC}"
else
    echo -e "${RED}✗ Evaluation failed with exit code ${EVAL_EXIT_CODE}${NC}"
fi

# Ask if user wants to stop the container
# Note: Since we use --rm flag, stopping the container will automatically remove it
echo ""
read -p "Do you want to stop the VLLM container? (y/N): " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo -e "${YELLOW}Stopping VLLM container (will auto-remove due to --rm flag)...${NC}"
    docker stop "${CONTAINER_NAME}" > /dev/null 2>&1 || true
    echo -e "${GREEN}✓ Container stopped and removed${NC}"
else
    echo -e "${YELLOW}Container ${CONTAINER_NAME} is still running${NC}"
    echo "  To stop it later: docker stop ${CONTAINER_NAME}  (will auto-remove)"
    echo "  To view logs: docker logs -f ${CONTAINER_NAME}"
fi

exit $EVAL_EXIT_CODE