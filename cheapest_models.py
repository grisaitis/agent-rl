"""Print cheapest LLMs by input+output cost per million tokens for select providers."""
import logging
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from dotenv import load_dotenv

import litellm

load_dotenv(dotenv_path=Path(__file__).parent / ".env")

logging.basicConfig(level=logging.DEBUG, format="%(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

PROVIDER_PATTERNS = [
    (re.compile(r"^fireworks_ai"), "fireworks"),
    (re.compile(r"^together_ai"), "together"),
    (re.compile(r"^(mistral|codestral|text-completion-codestral)"), "mistral"),
    (re.compile(r"^moonshot"), "kimi"),
    (re.compile(r"^dashscope"), "qwen"),
    (re.compile(r"^gemini"), "gemini (ai studio)"),
    (re.compile(r"^vertex_ai"), "vertex ai"),
]

GENERATION_MODES = {"chat", "completion", "reasoning"}


def provider_label(provider: str) -> str | None:
    for pattern, label in PROVIDER_PATTERNS:
        if pattern.match(provider):
            return label
    return None


def fetch_together_models() -> list[dict[str, Any]]:
    """Fetch all Together AI models from their API with pricing and context info."""
    api_key = os.environ.get("TOGETHER_API_KEY")
    if not api_key:
        logger.warning("TOGETHER_API_KEY not set, skipping Together AI fetch")
        return []

    try:
        resp = requests.get(
            "https://api.together.xyz/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as e:
        logger.warning("Failed to fetch Together AI models: %s", e)
        return []


def get_max_tokens(info: dict[str, Any]) -> tuple[int | None, int | None]:
    """Get (max_input, max_output) tokens from litellm info dict."""
    max_input = info.get("max_input_tokens")
    max_output = info.get("max_output_tokens") or info.get("max_tokens")
    return max_input, max_output


def should_include_model(info: dict[str, Any]) -> bool:
    """Check if model should be included based on mode and cost availability."""
    if info.get("mode") not in GENERATION_MODES:
        return False
    if info.get("input_cost_per_token") is None or info.get("output_cost_per_token") is None:
        return False
    return True


def build_litellm_rows(model_cost: dict[str, Any]) -> list[dict[str, Any]]:
    """Build data rows from litellm model_cost."""
    rows = []
    for model_name, info in model_cost.items():
        if not isinstance(info, dict) or not should_include_model(info):
            continue

        provider = info.get("litellm_provider", "")
        label = provider_label(provider)
        if label is None:
            continue

        max_input, max_output = get_max_tokens(info)

        rows.append({
            "model": model_name,
            "provider": label,
            "input_$_per_1M": round(info["input_cost_per_token"] * 1_000_000, 4),
            "output_$_per_1M": round(info["output_cost_per_token"] * 1_000_000, 4),
            "max_input_tokens": max_input,
            "max_output_tokens": max_output,
            "rpm": info.get("rpm"),
            "mode": info["mode"],
        })
    return rows


def build_together_rows(together_models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build data rows from Together API models not already in litellm."""
    # Get set of model IDs already covered by litellm
    litellm_together_ids = {
        name.replace("together_ai/", "") 
        for name in litellm.model_cost.keys() 
        if name.startswith("together_ai/")
    }
    
    rows = []
    for model in together_models:
        model_id = model.get("id", "")
        model_type = model.get("type", "")
        
        # Skip non-chat models and models already in litellm
        if model_type not in GENERATION_MODES or model_id in litellm_together_ids:
            continue
        
        # Together pricing is in dollars per million tokens in their API
        # pricing.input = $ per 1M tokens
        pricing = model.get("pricing", {})
        input_cost = pricing.get("input", 0)
        output_cost = pricing.get("output", 0)
        
        # Skip models with no pricing data
        if input_cost is None or output_cost is None:
            continue
        
        context_length = model.get("context_length")
        
        rows.append({
            "model": f"together_ai/{model_id}",
            "provider": "together",
            "input_$_per_1M": float(input_cost),
            "output_$_per_1M": float(output_cost),
            "max_input_tokens": context_length,
            "max_output_tokens": None,  # Together API doesn't have separate output limit
            "rpm": None,
            "mode": model_type,
        })
        
        logger.debug("Added Together model from API: %s", model_id)
    
    return rows


def main() -> None:
    # Log available fields for debugging
    for info in litellm.model_cost.values():
        if isinstance(info, dict):
            logger.debug("Available fields: %s", sorted(info.keys()))
            break

    # Build rows from both sources
    rows = build_litellm_rows(litellm.model_cost)
    
    together_models = fetch_together_models()
    if together_models:
        together_rows = build_together_rows(together_models)
        rows.extend(together_rows)
        logger.debug("Added %d models from Together API not in litellm", len(together_rows))

    df = (
        pd.DataFrame(rows)
        .drop_duplicates(subset=["model"])
        .sort_values(["input_$_per_1M", "output_$_per_1M"])
        .reset_index(drop=True)
    )

    pd.set_option("display.max_rows", 200)
    pd.set_option("display.max_colwidth", 60)
    pd.set_option("display.width", 140)
    pd.set_option("display.float_format", "{:.4f}".format)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
