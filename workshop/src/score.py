"""Azure ML online endpoint scoring script for Phi-4 LoRA adapters."""

import json
import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


BASE_MODEL_NAME = os.getenv("BASE_MODEL_NAME", "microsoft/Phi-4-mini-instruct")
MODEL_REVISION = os.getenv("MODEL_REVISION") or None
DEFAULT_MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "200"))

tokenizer = None
model = None


def find_adapter_path(model_root):
    for root, _, files in os.walk(model_root):
        if "adapter_config.json" in files:
            return root
    raise FileNotFoundError(f"Could not find adapter_config.json under {model_root}")


def init():
    global tokenizer, model

    model_root = os.getenv("AZUREML_MODEL_DIR")
    if not model_root:
        raise EnvironmentError("AZUREML_MODEL_DIR is not set by the Azure ML inference runtime.")

    adapter_path = find_adapter_path(model_root)
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_NAME,
        revision=MODEL_REVISION,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_NAME,
        torch_dtype=torch.float32,
        device_map="cpu",
        revision=MODEL_REVISION,
        attn_implementation="eager",
    )
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()


def normalize_payload(raw_data):
    if isinstance(raw_data, bytes):
        raw_data = raw_data.decode("utf-8")
    if isinstance(raw_data, str):
        payload = json.loads(raw_data)
    else:
        payload = raw_data

    if isinstance(payload, list):
        return payload, DEFAULT_MAX_NEW_TOKENS, 0.7, 0.9

    if "input_data" in payload:
        payload = payload["input_data"]
    if isinstance(payload, list):
        return payload, DEFAULT_MAX_NEW_TOKENS, 0.7, 0.9

    prompts = payload.get("prompts")
    if prompts is None:
        prompt = payload.get("prompt")
        prompts = [prompt] if prompt else None
    if prompts is None:
        data = payload.get("data")
        prompts = data if isinstance(data, list) else None
    if not prompts:
        raise ValueError("Request payload must include 'prompt', 'prompts', or 'input_data'.")

    max_new_tokens = int(payload.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS))
    temperature = float(payload.get("temperature", 0.7))
    top_p = float(payload.get("top_p", 0.9))
    return prompts, max_new_tokens, temperature, top_p


def generate_response(prompt, max_new_tokens, temperature, top_p):
    messages = [{"role": "user", "content": prompt}]
    formatted = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(formatted, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    )
    return response.strip()


def run(raw_data):
    prompts, max_new_tokens, temperature, top_p = normalize_payload(raw_data)
    responses = [
        generate_response(prompt, max_new_tokens, temperature, top_p)
        for prompt in prompts
    ]
    return {"responses": responses}
