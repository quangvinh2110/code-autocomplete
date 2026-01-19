from typing import Dict, List, Literal
import re
import os
import fire
import json
import asyncio
import aiohttp
import logging
from datetime import datetime
from tqdm import tqdm
from datasets import load_from_disk
from transformers import PreTrainedTokenizer, AutoTokenizer
from datasets import DatasetDict, Dataset
import pandas as pd
import traceback


def construct_prompt(
    data: dict, 
    tokenizer: PreTrainedTokenizer,
    max_token_nums: int = 15800,
    model_type: Literal["starcoder", "qwencoder"] = "starcoder",
    prompt_format: Literal["codegen", "fim"] = "codegen"
) -> str:
    """
    Construct the prompt for next line prediction with merged file contexts.

    :param data: data point from the dataset
    :param tokenizer: the tokenizer of the evaluation model
    :param max_token_nums: the maximum number of tokens constraint for the prompt
    :param model_type: "starcoder" or "qwencoder"
    :param prompt_format: "codegen" or "fim"

    :return: the constructed prompt
    """
    
    # --- 0. Define Special Tokens based on Format ---
    if model_type == "starcoder":
        TOKEN_REPO = "<repo_name>"
        TOKEN_FILE = "<file_sep>"
        TOKEN_FIM_PRE = "<fim_prefix>"
        TOKEN_FIM_SUF = "<fim_suffix>"
        TOKEN_FIM_MID = "<fim_middle>"
    elif model_type == "qwencoder":
        TOKEN_REPO = "<|repo_name|>"
        TOKEN_FILE = "<|file_sep|>"
        TOKEN_FIM_PRE = "<|fim_prefix|>"
        TOKEN_FIM_SUF = "<|fim_suffix|>"
        TOKEN_FIM_MID = "<|fim_middle|>"
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    # --- 1. Group snippets by file path (Cross-file Context) ---
    file_groups: Dict[str, List[str]] = {}
    
    for snippet in data['context']:
        path = snippet['path']
        # Sanitize the snippet code (remove \r)
        code = snippet['snippet'].replace('\r', '')
        
        if path not in file_groups:
            file_groups[path] = []
        file_groups[path].append(code)

    # --- 2. Construct cross-file string ---
    # Example: <repo_name>{repo_name}\n
    cross_file_prompt = f"{TOKEN_REPO}{data['repo_name']}\n"

    for path, snippets in file_groups.items():
        # Example: <file_sep>{path}\n
        cross_file_prompt += f"{TOKEN_FILE}{path.strip()}\n"
        # Join snippets from the same file with double newlines
        cross_file_prompt += "\n\n".join(snippets).strip()
        cross_file_prompt += "\n"
    
    # --- 3. Construct in-file prompt (Target) ---
    import_stmt = data['import_statement'].replace('\r', '').strip()
    cropped_code = data['cropped_code'].replace('\r', '').rstrip()
    
    # Combine imports and code
    target_content = f"{import_stmt}\n{cropped_code}"
    target_path = data['file_path'].strip()

    if prompt_format == "fim":
        # FIM format (StarCoder or QwenCoder)
        # Structure: <file_sep>path \n <fim_prefix> content <fim_suffix> <fim_middle>
        in_file_prompt = (
            f"{TOKEN_FILE}{target_path}\n"
            f"{TOKEN_FIM_PRE}{target_content}{TOKEN_FIM_SUF}{TOKEN_FIM_MID}"
        )
    elif prompt_format == "codegen":
        # Standard causal format (Codegen)
        in_file_prompt = f"{TOKEN_FILE}{target_path}\n{target_content}"
    else:
        raise ValueError(f"Unknown prompt_format: {prompt_format}")

    # --- 4. Truncation Logic ---
    if tokenizer is not None and max_token_nums is not None:
        
        cross_file_prompt_token_nums = len(tokenizer.encode(cross_file_prompt))
        in_file_prompt_token_nums = len(tokenizer.encode(in_file_prompt))

        exceed_token_nums = cross_file_prompt_token_nums + in_file_prompt_token_nums - max_token_nums

        if exceed_token_nums > 0:
            cross_file_prompt_lines = cross_file_prompt.split("\n")
            
            # Use a cut index to slice the list efficiently
            cut_idx = len(cross_file_prompt_lines)
            
            # Drop lines from the end of the cross-file context
            for i in range(len(cross_file_prompt_lines)-1, -1, -1):
                exceed_token_nums -= len(tokenizer.encode(cross_file_prompt_lines[i]))
                if exceed_token_nums < 0:
                    cut_idx = i
                    break
            
            cross_file_prompt = "\n".join(cross_file_prompt_lines[:cut_idx])
    
    # --- 5. Combine and Normalize ---
    prompt = cross_file_prompt + in_file_prompt

    # Normalize excessive newlines (keep max 2)
    prompt = re.sub(r'\n{4,}', '\n\n', prompt)

    return prompt


# get first line that is not a comment
def get_first_line_not_comment(code:str, language:str="python"):
    """
    This function gets the first line of code that is not a comment.

    Args:
    code: Str, the code

    Returns:
    Str, the first line of code that is not a comment or the first line of code if there is no line that is not a comment
    """
    # check if the language is valid
    assert language in ["python", "java"], "language must be one of [python, java]"

    # first remove the \n at the beginning of the code
    code = code.lstrip('\n')
    lines = code.split('\n')
    in_multiline_comment = False

    if language == "python":
        for line in lines:
            # if the line is empty, then skip
            if not line.strip():
                continue
            # if the line is a start of a multiline comment, then set the in_multiline_comment to True and skip
            if not in_multiline_comment and (line.strip().startswith('"""') or line.strip().startswith("'''")):
                in_multiline_comment = True
                continue
            # if the line is the end of a multiline comment, then set the in_multiline_comment to False and skip
            if in_multiline_comment and (line.strip().endswith('"""') or line.strip().endswith("'''")):
                in_multiline_comment = False
                continue
            # if the line is in a multiline comment, then skip
            if in_multiline_comment:
                continue
            # if the line is a single line comment, then skip
            if line.strip().startswith('#'):
                continue
            # if the line is not a comment, then return the line
            return line
        
    elif language == "java":
        for line in lines:
            # if the line is empty, then skip
            if not line.strip():
                continue
            # if the line is a start of a multiline comment, then set the in_multiline_comment to True and skip
            if not in_multiline_comment and line.strip().startswith('/*'):
                in_multiline_comment = True
                continue
            # if the line is the end of a multiline comment, then set the in_multiline_comment to False and skip
            if in_multiline_comment and line.strip().endswith('*/'):
                in_multiline_comment = False
                continue
            # if the line is in a multiline comment, then skip
            if in_multiline_comment:
                continue
            # if the line is a single line comment, then skip
            if line.strip().startswith('//'):
                continue
            # if the line is not a comment, then return the line
            return line

    # if we cannot find a line that is not a comment, then return the first line
    return lines[0]


def filter_dataset_by_date_range(
    dataset: DatasetDict, 
    start_date: str, 
    end_date: str
) -> DatasetDict:
    """
    Filters a Huggingface dataset by a specific date range.
    
    Parameters:
    dataset (DatasetDict): The input dataset with subsets containing a 'created_at' column.
    start_date (str): The start date in the format 'YYYY-MM-DD'.
    end_date (str): The end date in the format 'YYYY-MM-DD'.
    
    Returns:
    DatasetDict: The filtered dataset.
    """
    start_date = pd.to_datetime(start_date).tz_localize('UTC')
    end_date = pd.to_datetime(end_date).tz_localize('UTC')
    
    filtered_dataset_dict = {}
    for subset_name in dataset.keys():
        df = pd.DataFrame(dataset[subset_name])
        df['created_at'] = pd.to_datetime(df['created_at'])
        
        # Filter the DataFrame
        mask = (df['created_at'] >= start_date) & (df['created_at'] <= end_date)
        filtered_df = df[mask]
        
        # Convert back to Huggingface Dataset
        filtered_dataset_dict[subset_name] = Dataset.from_pandas(filtered_df)
    
    return DatasetDict(filtered_dataset_dict)


def filter_dataset_by_levels(dataset: DatasetDict, levels: list) -> DatasetDict:
    """
    Filters a Huggingface dataset by specific levels.
    
    Parameters:
    dataset (DatasetDict): The input dataset with subsets containing a 'level' column.
    levels (list): The list of levels to filter by.
    
    Returns:
    DatasetDict: The filtered dataset.
    """
    filtered_dataset_dict = {}

    for subset_name in dataset.keys():
        # Filter the subset directly using the 'filter' method
        filtered_subset = dataset[subset_name].filter(lambda example: example['level'] in levels)
        filtered_dataset_dict[subset_name] = filtered_subset
    
    return DatasetDict(filtered_dataset_dict)


async def generate_completions_async(
    session: aiohttp.ClientSession,
    prompts: list,
    base_url: str,
    served_model_name: str,
    api_key: str,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    logger: logging.Logger,
    batch_indices: list,
    semaphore: asyncio.Semaphore,
    max_retries: int = 3,
    retry_delay: float = 1.0
) -> list:
    """
    Generate completions from VLLM API asynchronously with rate limiting and retries.
    
    Parameters:
    session: aiohttp ClientSession for making requests
    prompts: List of prompt strings
    base_url: Base URL of the VLLM server
    served_model_name: Name of the served model
    api_key: API key for authentication
    temperature: Sampling temperature
    top_p: Nucleus sampling parameter
    max_new_tokens: Maximum tokens to generate
    logger: Logger for error logging
    batch_indices: List of sample indices for error tracking
    semaphore: Semaphore to limit concurrent requests
    max_retries: Maximum number of retries on failure
    retry_delay: Base delay between retries (exponential backoff)
    
    Returns:
    List of tuples (success: bool, result: str or None)
    """
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    async def generate_single(prompt, idx):
        async with semaphore:  # Limit concurrent requests
            for attempt in range(max_retries):
                try:
                    payload = {
                        "model": served_model_name,
                        "prompt": prompt,
                        "max_tokens": max_new_tokens,
                        "temperature": temperature,
                        "top_p": top_p,
                    }
                    
                    async with session.post(
                        f"{base_url}/v1/completions", 
                        headers=headers, 
                        json=payload,
                        timeout=aiohttp.ClientTimeout(total=3000)  # 50 min timeout
                    ) as response:
                        if response.status != 200:
                            error_text = await response.text()
                            logger.error(f"API error for sample index {idx}: Status {response.status}, Response: {error_text}")
                            if attempt < max_retries - 1:
                                delay = retry_delay * (2 ** attempt)  # Exponential backoff
                                logger.info(f"Retrying sample {idx} in {delay}s (attempt {attempt + 1}/{max_retries})")
                                await asyncio.sleep(delay)
                                continue
                            return (False, None)
                        
                        result = await response.json()
                        return (True, result["choices"][0]["text"])
                        
                except (aiohttp.ClientConnectionError, aiohttp.ClientOSError, asyncio.TimeoutError) as e:
                    # Connection errors - retry with backoff
                    if attempt < max_retries - 1:
                        delay = retry_delay * (2 ** attempt)  # Exponential backoff
                        logger.warning(f"Connection error for sample {idx}: {str(e)}. Retrying in {delay}s (attempt {attempt + 1}/{max_retries})")
                        await asyncio.sleep(delay)
                        continue
                    else:
                        logger.error(f"Error generating completion for sample index {idx} after {max_retries} attempts: {str(e)}")
                        return (False, None)
                        
                except Exception as e:
                    logger.error(f"Error generating completion for sample index {idx}: {str(e)}")
                    logger.error(f"Traceback: {traceback.format_exc()}")
                    return (False, None)
            
            return (False, None)
    
    # Generate all completions concurrently (but limited by semaphore)
    tasks = [generate_single(prompt, idx) for prompt, idx in zip(prompts, batch_indices)]
    results = await asyncio.gather(*tasks)
    return results


async def main_async(config: dict):
    """
    Run RepoBench evaluation with the given configuration.
    
    Parameters:
    config (dict): Configuration dictionary with the following keys:
        - base_url (str): Base URL of the VLLM server
        - served_model_name (str): Name of the served model
        - api_key (str): API key for authentication
        - tokenizer_path (str): Path to tokenizer
        - dataset_path (str): Path to dataset (default: "tianyang/repobench_python_v1.1")
        - start_date (str): Start date in YYYY-MM-DD format (default: "2023-12-01")
        - end_date (str): End date in YYYY-MM-DD format (default: "2023-12-31")
        - max_token_nums (int): Max token number for prompt (default: 15800)
        - levels (list): List of levels to evaluate (default: ["2k", "4k", "8k", "12k", "16k"])
        - language (str): Programming language (default: "python")
        - temperature (float): Sampling temperature (default: 0.2)
        - top_p (float): Nucleus sampling parameter (default: 0.95)
        - max_new_tokens (int): Max tokens to generate (default: 128)
        - batch_size (int): Batch size for generation (default: 128)
        - max_concurrent_requests (int): Max concurrent API requests (default: 10)
        - max_retries (int): Max retries on failure (default: 3)
        - retry_delay (float): Base delay between retries in seconds (default: 1.0)
        - res_dir (str): Results directory (default: "./results")
        - log_dir (str): Log directory (default: "./logs/eval")
        - model_type (str): Model type - "starcoder" or "qwencoder" (default: "starcoder")
        - prompt_format (str): Prompt format - "codegen" or "fim" (default: "codegen")
    """
    # Extract config with defaults
    base_url = config["base_url"]
    served_model_name = config["served_model_name"]
    api_key = config["api_key"]
    tokenizer_path = config["tokenizer_path"]
    dataset_path = config.get("dataset_path", "tianyang/repobench_python_v1.1")
    start_date = config.get("start_date", "2023-12-01")
    end_date = config.get("end_date", "2023-12-31")
    max_token_nums = config.get("max_token_nums", 15800)
    levels = config.get("levels", ["2k", "4k", "8k", "12k", "16k"])
    language = config.get("language", "python")
    temperature = config.get("temperature", 0.2)
    top_p = config.get("top_p", 0.95)
    max_new_tokens = config.get("max_new_tokens", 128)
    batch_size = config.get("batch_size", 128)
    max_concurrent_requests = config.get("max_concurrent_requests", 10)  # Limit concurrent requests
    max_retries = config.get("max_retries", 3)
    retry_delay = config.get("retry_delay", 1.0)
    res_dir = config.get("res_dir", "./results")
    log_dir = config.get("log_dir", "./logs/eval")
    model_type = config.get("model_type", "starcoder")
    prompt_format = config.get("prompt_format", "codegen")
    
    # Set up logging
    os.makedirs(log_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = f"{log_dir}/repobench_eval_{timestamp}.log"
    
    # Configure logger
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    
    # File handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.WARNING)
    
    # Formatter
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    # Log all arguments
    logger.info("="*80)
    logger.info("Starting RepoBench Evaluation")
    logger.info("="*80)
    logger.info("Arguments:")
    logger.info(f"  base_url: {base_url}")
    logger.info(f"  served_model_name: {served_model_name}")
    logger.info(f"  api_key: {'*' * len(api_key) if api_key else 'None'}")  # Mask API key
    logger.info(f"  tokenizer_path: {tokenizer_path}")
    logger.info(f"  dataset_path: {dataset_path}")
    logger.info(f"  start_date: {start_date}")
    logger.info(f"  end_date: {end_date}")
    logger.info(f"  max_token_nums: {max_token_nums}")
    logger.info(f"  levels: {levels}")
    logger.info(f"  language: {language}")
    logger.info(f"  temperature: {temperature}")
    logger.info(f"  top_p: {top_p}")
    logger.info(f"  max_new_tokens: {max_new_tokens}")
    logger.info(f"  batch_size: {batch_size}")
    logger.info(f"  max_concurrent_requests: {max_concurrent_requests}")
    logger.info(f"  max_retries: {max_retries}")
    logger.info(f"  retry_delay: {retry_delay}")
    logger.info(f"  res_dir: {res_dir}")
    logger.info(f"  model_type: {model_type}")
    logger.info(f"  prompt_format: {prompt_format}")
    logger.info(f"  log_file: {log_file}")
    logger.info("="*80)
    
    try:
        # Load the dataset
        logger.info("Loading dataset...")
        dataset = load_from_disk(dataset_path)
        logger.info(f"Dataset loaded successfully. Subsets: {list(dataset.keys())}")
        
        # Filter the dataset by date range
        logger.info(f"Filtering dataset by date range: {start_date} to {end_date}")
        dataset = filter_dataset_by_date_range(dataset, start_date, end_date)
        
        # Filter the dataset by levels
        logger.info(f"Filtering dataset by levels: {levels}")
        dataset = filter_dataset_by_levels(dataset, levels)
        logger.info(f"Dataset filtered. Total samples per subset: {[(k, len(v)) for k, v in dataset.items()]}")

        # Load the tokenizer
        logger.info(f"Loading tokenizer from {tokenizer_path}")
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
        logger.info("Tokenizer loaded successfully")
        
        # Create the save directory
        save_dir = f"{res_dir}/{served_model_name}-{language}"
        os.makedirs(save_dir, exist_ok=True)
        logger.info(f"Results will be saved to: {save_dir}")

        # Create semaphore to limit concurrent requests
        semaphore = asyncio.Semaphore(max_concurrent_requests)
        logger.info(f"Rate limiting: max {max_concurrent_requests} concurrent requests")

        # Create aiohttp session with connection limits
        connector = aiohttp.TCPConnector(
            limit=max_concurrent_requests * 2,  # Connection pool size
            limit_per_host=max_concurrent_requests * 2,
            force_close=False,
            enable_cleanup_closed=True
        )
        timeout = aiohttp.ClientTimeout(total=6000, connect=30)  # 100 min total, 30s connect
        
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
            for subset, data in dataset.items():
                logger.info(f"Processing subset: {subset} ({len(data)} samples)")
                successful_count = 0
                failed_count = 0
                
                for i in tqdm(range(0, len(data), batch_size), desc=f"Generating {subset}"):
                    try:
                        batch_data = [data[j] for j in range(i, min(i + batch_size, len(data)))]
                        batch_indices = [i + j for j in range(len(batch_data))]
                        
                        # Construct prompts and track valid ones
                        valid_prompts = []
                        valid_indices = []
                        valid_data_indices = []
                        
                        for j, (idx, d) in enumerate(zip(batch_indices, batch_data)):
                            try:
                                prompt = construct_prompt(
                                    d, 
                                    tokenizer=tokenizer, 
                                    max_token_nums=max_token_nums,
                                    model_type=model_type,
                                    prompt_format=prompt_format
                                )
                                valid_prompts.append(prompt)
                                valid_indices.append(idx)
                                valid_data_indices.append(j)
                            except Exception as e:
                                logger.error(f"Error constructing prompt for sample index {idx}: {str(e)}")
                                logger.error(f"Traceback: {traceback.format_exc()}")
                                failed_count += 1
                        
                        # Skip if no valid prompts
                        if not valid_prompts:
                            continue
                        
                        # Generate completions via VLLM API
                        batch_results = await generate_completions_async(
                            session=session,
                            prompts=valid_prompts,
                            base_url=base_url,
                            served_model_name=served_model_name,
                            api_key=api_key,
                            temperature=temperature,
                            top_p=top_p,
                            max_new_tokens=max_new_tokens,
                            logger=logger,
                            batch_indices=valid_indices,
                            semaphore=semaphore,
                            max_retries=max_retries,
                            retry_delay=retry_delay
                        )
                        
                        # Process results
                        for j, (idx, data_idx, (success, result)) in enumerate(zip(valid_indices, valid_data_indices, batch_results)):
                            try:
                                if not success or result is None:
                                    logger.warning(f"Failed to generate completion for sample index {idx}")
                                    failed_count += 1
                                    continue
                                
                                # Save raw prediction before parsing
                                pred_raw = result
                                
                                # Extract first non-comment line
                                result = get_first_line_not_comment(result, language=language)
                                
                                # Save result
                                with open(f"{save_dir}/{subset}.jsonl", "a") as f_out:
                                    f_out.write(json.dumps({
                                        "idx": idx, 
                                        "level": batch_data[data_idx]["level"], 
                                        "pred_raw": pred_raw,
                                        "pred": result, 
                                        "gt": batch_data[data_idx]["next_line"]
                                    }) + "\n")
                                
                                successful_count += 1
                                
                            except Exception as e:
                                logger.error(f"Error processing result for sample index {idx}: {str(e)}")
                                logger.error(f"Traceback: {traceback.format_exc()}")
                                failed_count += 1
                    
                    except Exception as e:
                        logger.error(f"Error processing batch starting at index {i}: {str(e)}")
                        logger.error(f"Traceback: {traceback.format_exc()}")
                        failed_count += len(batch_data)
                
                logger.info(f"Subset {subset} completed: {successful_count} successful, {failed_count} failed")
        
        logger.info("="*80)
        logger.info("Evaluation completed successfully!")
        logger.info("="*80)
        
    except Exception as e:
        logger.error("="*80)
        logger.error("CRITICAL ERROR: Evaluation failed")
        logger.error("="*80)
        logger.error(f"Error: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        raise


def main(**kwargs):
    """
    Wrapper function to run the async main function.
    Can be called with individual parameters or a config dict.
    """
    # If 'config' is provided, use it directly
    if 'config' in kwargs and isinstance(kwargs['config'], dict):
        config = kwargs['config']
    else:
        # Otherwise, treat all kwargs as config
        config = kwargs
    
    asyncio.run(main_async(config))

if __name__ == "__main__":
    fire.Fire(main)