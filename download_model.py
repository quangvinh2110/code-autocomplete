import argparse
import os
from transformers import AutoTokenizer, AutoModelForCausalLM
import logging
from typing import Optional

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def download_model(model_name: str, output_dir: str, token: Optional[str] = None):
    """
    Download a model and tokenizer from Hugging Face and save to local directory.
    
    Args:
        model_name: Name of the model on Hugging Face (e.g., "bigcode/starcoder2-3b")
        output_dir: Directory to save the downloaded model
        token: Optional Hugging Face access token for private models
    """
    try:
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Output directory: {output_dir}")
        
        # Download tokenizer
        logger.info(f"Downloading tokenizer for model: {model_name}")
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            token=token,
            trust_remote_code=True
        )
        logger.info("Tokenizer downloaded successfully")
        
        # Download model
        logger.info(f"Downloading model: {model_name}")
        logger.info("This may take a while depending on the model size...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            token=token,
            trust_remote_code=True,
            dtype="auto",  # Automatically select appropriate dtype
            device_map="cpu"     # Automatically handle device placement
        )
        logger.info("Model downloaded successfully")
        
        # Save both model and tokenizer to the same directory
        logger.info(f"Saving model and tokenizer to: {output_dir}")
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        logger.info("Model and tokenizer saved successfully")
        
        logger.info("="*80)
        logger.info("Download completed successfully!")
        logger.info(f"Model saved to: {output_dir}")
        logger.info("="*80)
        
    except Exception as e:
        logger.error(f"Error downloading model: {str(e)}")
        raise


def main():
    parser = argparse.ArgumentParser(
        description="Download LLM models from Hugging Face",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument(
        "--model_name",
        type=str,
        required=True,
        help="Name of the model on Hugging Face (e.g., 'bigcode/starcoder2-3b')"
    )
    
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save the downloaded model"
    )
    
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Optional Hugging Face access token (for private models or to avoid rate limits)"
    )
    
    args = parser.parse_args()
    
    download_model(
        model_name=args.model_name,
        output_dir=args.output_dir,
        token=args.token
    )


if __name__ == "__main__":
    main()

