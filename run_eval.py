import sys
import json
import yaml
import fire
import aiohttp
import asyncio
from pathlib import Path
from typing import Dict


async def check_vllm_health(
    base_url: str, 
    api_key: str, 
    timeout: int = 5,
    max_retries: int = 3,
    retry_delay: int = 2
) -> bool:
    """
    Check if VLLM server is healthy and responding.
    
    Parameters:
    base_url: Base URL of the VLLM server
    api_key: API key for authentication
    timeout: Timeout for health check in seconds
    max_retries: Maximum number of retries
    retry_delay: Delay between retries in seconds
    
    Returns:
    bool: True if server is healthy, False otherwise
    """
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    health_url = f"{base_url}/health"
    models_url = f"{base_url}/v1/models"
    
    for attempt in range(max_retries):
        try:
            async with aiohttp.ClientSession() as session:
                # Try health endpoint
                try:
                    async with session.get(health_url, timeout=aiohttp.ClientTimeout(total=timeout)) as response:
                        if response.status == 200:
                            print("✓ VLLM server is healthy at {url}".format(url=base_url))
                            return True
                except Exception as e:
                    print("  Health endpoint check failed: {error}".format(error=e))
                
                # Try models endpoint as fallback
                try:
                    async with session.get(models_url, headers=headers, timeout=aiohttp.ClientTimeout(total=timeout)) as response:
                        if response.status == 200:
                            result = await response.json()
                            models = result.get("data", [])
                            print("✓ VLLM server is responding at {url}".format(url=base_url))
                            print("  Available models: {models}".format(models=[m.get('id', 'unknown') for m in models]))
                            return True
                        else:
                            print("  Models endpoint returned status {status}".format(status=response.status))
                except Exception as e:
                    print("  Models endpoint check failed: {error}".format(error=e))
        
        except Exception as e:
            print("✗ Health check failed (attempt {attempt}/{max_retries}): {error}".format(
                attempt=attempt + 1, max_retries=max_retries, error=e))
        
        if attempt < max_retries - 1:
            print("  Retrying in {delay} seconds...".format(delay=retry_delay))
            await asyncio.sleep(retry_delay)
    
    print("✗ VLLM server at {url} is not responding after {retries} attempts".format(
        url=base_url, retries=max_retries))
    return False


def load_config(config_path: str) -> Dict:
    """
    Load configuration from YAML or JSON file.
    
    Parameters:
    config_path: Path to the configuration file
    
    Returns:
    Dict: Configuration dictionary
    """
    path = Path(config_path)
    
    if not path.exists():
        raise FileNotFoundError("Config file not found: {path}".format(path=config_path))
    
    with open(path, 'r') as f:
        if path.suffix in ['.yaml', '.yml']:
            config = yaml.safe_load(f)
        elif path.suffix == '.json':
            config = json.load(f)
        else:
            raise ValueError("Unsupported config file format: {suffix}. Use .yaml, .yml, or .json".format(suffix=path.suffix))
    
    return config


async def run_benchmark_async(benchmark: str, config: Dict):
    """
    Run the specified benchmark with the given configuration.
    
    Parameters:
    benchmark: Name of the benchmark (e.g., 'repobench')
    config: Configuration dictionary
    """
    if benchmark.lower() == "repobench":
        from src.eval.repobench_run import main_async as repobench_main
        await repobench_main(config)
    else:
        raise ValueError("Unknown benchmark: {benchmark}. Supported benchmarks: repobench".format(benchmark=benchmark))


async def main_async(
    benchmark: str,
    config_path: str,
    skip_health_check: bool = False
):
    """
    Main async function to run evaluation.
    
    Parameters:
    benchmark: Name of the benchmark to run (e.g., 'repobench')
    config_path: Path to the configuration file
    skip_health_check: Skip VLLM health check (default: False)
    """
    print("="*80)
    print("Starting Evaluation Runner")
    print("="*80)
    print("Benchmark: {benchmark}".format(benchmark=benchmark))
    print("Config: {config_path}".format(config_path=config_path))
    print("="*80)
    
    # Load configuration
    print("\nLoading configuration...")
    try:
        config = load_config(config_path)
        print("✓ Configuration loaded successfully")
        print("  Model: {model}".format(model=config.get('served_model_name', 'N/A')))
        print("  Base URL: {url}".format(url=config.get('base_url', 'N/A')))
    except Exception as e:
        print("✗ Failed to load configuration: {error}".format(error=e))
        sys.exit(1)
    
    # Health check
    if not skip_health_check:
        print("\nChecking VLLM server health...")
        base_url = config.get("base_url")
        api_key = config.get("api_key", "")
        
        if not base_url:
            print("✗ base_url not found in config")
            sys.exit(1)
        
        is_healthy = await check_vllm_health(base_url, api_key)
        
        if not is_healthy:
            print("\n✗ VLLM server is not healthy. Aborting evaluation.")
            print("  Tip: Use --skip_health_check to bypass this check")
            sys.exit(1)
    else:
        print("\nSkipping health check (--skip_health_check is set)")
    
    # Run benchmark
    print("\nStarting {benchmark} evaluation...".format(benchmark=benchmark))
    print("="*80)
    
    try:
        await run_benchmark_async(benchmark, config)
        print("\n" + "="*80)
        print("Evaluation completed successfully!")
        print("="*80)
    except Exception as e:
        print("\n" + "="*80)
        print("Evaluation failed: {error}".format(error=e))
        print("="*80)
        import traceback
        traceback.print_exc()
        sys.exit(1)


def main(
    benchmark: str,
    config_path: str,
    skip_health_check: bool = False
):
    """
    Main function to run evaluation.
    
    Parameters:
    benchmark: Name of the benchmark to run (e.g., 'repobench')
    config_path: Path to the configuration file
    skip_health_check: Skip VLLM health check (default: False)
    
    Examples:
        python run_eval.py --benchmark repobench --config_path configs/repobench_example.yaml
        python run_eval.py --benchmark repobench --config_path configs/repobench_example.json --skip_health_check
    """
    asyncio.run(main_async(benchmark, config_path, skip_health_check))


if __name__ == "__main__":
    fire.Fire(main)