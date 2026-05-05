"""
Phi-4-mini-instruct Fine-tuning Script with LoRA (CPU)

This script fine-tunes the microsoft/Phi-4-mini-instruct model using LoRA
(Low-Rank Adaptation) on CPU. It is designed to run as an Azure ML job
on Arc-enabled Kubernetes compute.

Reference: https://github.com/Azure/slm-innovator-lab
"""

import argparse
import json
import os

import mlflow
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    default_data_collator,
)


DEFAULT_LORA_TARGET_MODULES = ("qkv_proj", "o_proj")


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune Phi-4-mini-instruct with LoRA on CPU")
    parser.add_argument("--model-name", type=str, default="microsoft/Phi-4-mini-instruct",
                        help="Base model name or path")
    parser.add_argument("--revision", type=str, default=None,
                        help="Specific model revision (commit hash) to pin for reproducibility")
    parser.add_argument("--train-data", type=str, default=None,
                        help="Path to training data (JSONL file)")
    parser.add_argument("--output-dir", type=str, default="./outputs",
                        help="Output directory for the fine-tuned model")
    parser.add_argument("--num-train-epochs", type=int, default=1,
                        help="Number of training epochs")
    parser.add_argument("--per-device-train-batch-size", type=int, default=1,
                        help="Training batch size per device")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4,
                        help="Gradient accumulation steps")
    parser.add_argument("--learning-rate", type=float, default=2e-4,
                        help="Learning rate")
    parser.add_argument("--max-seq-length", type=int, default=256,
                        help="Maximum sequence length for tokenization")
    parser.add_argument("--lora-r", type=int, default=8,
                        help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=16,
                        help="LoRA alpha")
    parser.add_argument("--lora-dropout", type=float, default=0.05,
                        help="LoRA dropout")
    parser.add_argument("--lora-target-modules", nargs="+", default=list(DEFAULT_LORA_TARGET_MODULES),
                        help="LoRA target module names. Phi-4-mini/Phi3 uses qkv_proj and o_proj.")
    parser.add_argument("--logging-steps", type=int, default=5,
                        help="Logging steps interval")
    parser.add_argument("--save-steps", type=int, default=50,
                        help="Save checkpoint every N steps")
    return parser.parse_args()


def create_sample_dataset():
    """Create a small sample dataset for demonstration purposes."""
    samples = [
        {
            "messages": [
                {"role": "user", "content": "What is Azure Arc?"},
                {"role": "assistant", "content": "Azure Arc is a bridge that extends the Azure platform to help you build applications and services with the flexibility to run across datacenters, at the edge, and in multicloud environments. It allows you to manage your entire environment together by projecting your existing non-Azure and/or on-premises resources into Azure Resource Manager."}
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "How does Azure Arc-enabled Kubernetes work?"},
                {"role": "assistant", "content": "Azure Arc-enabled Kubernetes allows you to attach and configure Kubernetes clusters running anywhere. You can connect your clusters running on other public cloud providers or clusters running on your on-premises data center to Azure Arc. When a Kubernetes cluster is attached to Azure Arc, it will appear in the Azure portal with an Azure Resource Manager ID and a managed identity."}
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "What is Azure Machine Learning?"},
                {"role": "assistant", "content": "Azure Machine Learning is a cloud service for accelerating and managing the machine learning project lifecycle. Machine learning professionals, data scientists, and engineers can use it in their day-to-day workflows to train and deploy models, and manage MLOps. You can create a model in Azure Machine Learning or use a model built from an open-source platform such as PyTorch or TensorFlow."}
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "Explain the benefits of fine-tuning small language models."},
                {"role": "assistant", "content": "Fine-tuning small language models (SLMs) offers several benefits: 1) Cost efficiency - SLMs require significantly less computational resources than large language models, 2) Faster inference - smaller models provide quicker response times ideal for real-time applications, 3) Domain specialization - fine-tuning adapts the model to specific use cases improving accuracy, 4) Edge deployment - SLMs can be deployed on edge devices with limited resources, 5) Data privacy - running smaller models on-premises keeps sensitive data within your infrastructure."}
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "What is LoRA in the context of model fine-tuning?"},
                {"role": "assistant", "content": "LoRA (Low-Rank Adaptation) is a parameter-efficient fine-tuning technique that freezes the pre-trained model weights and injects trainable rank decomposition matrices into each layer of the Transformer architecture. This greatly reduces the number of trainable parameters for downstream tasks. Instead of fine-tuning all model parameters, LoRA only trains a small number of additional parameters, making it much more memory-efficient and faster to train while achieving comparable performance to full fine-tuning."}
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "How can I deploy a model to Arc-enabled Kubernetes?"},
                {"role": "assistant", "content": "To deploy a model to Arc-enabled Kubernetes: 1) First, connect your Kubernetes cluster to Azure Arc using az connectedk8s connect, 2) Install the Azure ML extension on the Arc-enabled cluster with inference enabled, 3) Attach the cluster as a compute target in your Azure ML workspace, 4) Register your trained model in the Azure ML model registry, 5) Create an inference configuration with your scoring script and environment, 6) Deploy the model to the Kubernetes compute target as an Azure ML Kubernetes online endpoint."}
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "What are the prerequisites for Azure Arc-enabled Kubernetes?"},
                {"role": "assistant", "content": "The prerequisites for Azure Arc-enabled Kubernetes include: 1) A working Kubernetes cluster (version 1.20 or higher), 2) kubectl installed and configured, 3) Azure CLI with the connectedk8s extension, 4) An Azure subscription with appropriate permissions, 5) Outbound connectivity from the cluster to Azure endpoints, 6) Resource providers Microsoft.Kubernetes and Microsoft.KubernetesConfiguration registered in your subscription. The cluster can be running on any infrastructure - on-premises, other clouds, or edge locations."}
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "What is the Phi-4 model family?"},
                {"role": "assistant", "content": "The Phi-4 model family is a series of small language models (SLMs) developed by Microsoft Research. These models are designed to be compact yet powerful, offering strong performance across various natural language processing tasks. The Phi-4-mini-instruct variant is optimized for instruction following and can handle tasks like question answering, summarization, and code generation. Despite being smaller than large language models, Phi-4 models demonstrate impressive capabilities due to their training methodology that emphasizes data quality over quantity."}
            ]
        },
    ]
    return samples


def format_messages_to_text(messages, tokenizer, add_generation_prompt=False):
    """Format chat messages into text using the tokenizer chat template when available."""
    if tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )

    formatted_text = ""
    for msg in messages:
        if msg["role"] == "user":
            formatted_text += f"<|user|>\n{msg['content']}<|end|>\n"
        elif msg["role"] == "assistant":
            formatted_text += f"<|assistant|>\n{msg['content']}<|end|>\n"
    if add_generation_prompt:
        formatted_text += "<|assistant|>\n"
    return formatted_text


def prepare_dataset(samples, tokenizer, max_seq_length):
    """Prepare and tokenize the dataset."""
    records = []
    for sample in samples:
        messages = sample["messages"]
        assistant_indexes = [i for i, msg in enumerate(messages) if msg.get("role") == "assistant"]
        if not assistant_indexes:
            raise ValueError(f"Training sample is missing an assistant message: {sample}")

        assistant_index = assistant_indexes[-1]
        prompt_messages = messages[:assistant_index]
        text = format_messages_to_text(messages, tokenizer)
        prompt_text = format_messages_to_text(prompt_messages, tokenizer, add_generation_prompt=True)

        tokenized = tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=max_seq_length,
        )
        prompt_token_count = len(
            tokenizer(
                prompt_text,
                truncation=True,
                max_length=max_seq_length,
                add_special_tokens=False,
            )["input_ids"]
        )

        labels = tokenized["input_ids"].copy()
        for index in range(min(prompt_token_count, len(labels))):
            labels[index] = -100

        pad_token_id = tokenizer.pad_token_id
        if pad_token_id is not None:
            labels = [
                -100 if token_id == pad_token_id else label
                for token_id, label in zip(tokenized["input_ids"], labels)
            ]

        tokenized["labels"] = labels
        records.append(tokenized)

    return Dataset.from_list(records)


def validate_lora_target_modules(model, target_modules):
    """Fail fast when the configured LoRA target modules do not exist in the model."""
    module_names = [name for name, _ in model.named_modules()]
    missing_modules = [
        target for target in target_modules
        if not any(name.endswith(target) for name in module_names)
    ]
    if missing_modules:
        projection_modules = sorted(
            {name.rsplit(".", 1)[-1] for name in module_names if name.endswith("_proj")}
        )
        raise ValueError(
            f"LoRA target module(s) not found: {missing_modules}. "
            f"Available projection module suffixes include: {projection_modules}"
        )


def main():
    args = parse_args()

    print("=" * 60)
    print("Phi-4-mini-instruct Fine-tuning with LoRA (CPU)")
    print("=" * 60)
    print(f"Model: {args.model_name}")
    print(f"Device: CPU")
    print(f"Epochs: {args.num_train_epochs}")
    print(f"Batch size: {args.per_device_train_batch_size}")
    print(f"LoRA rank: {args.lora_r}")
    print(f"LoRA targets: {', '.join(args.lora_target_modules)}")
    print(f"Max sequence length: {args.max_seq_length}")
    print("=" * 60)

    mlflow.autolog()

    # Load tokenizer
    print("\n[1/6] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        revision=args.revision,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model on CPU with float32
    print("[2/6] Loading model (this may take a few minutes on CPU)...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.float32,
        device_map="cpu",
        revision=args.revision,
        attn_implementation="eager",
    )
    model.config.use_cache = False

    # Apply LoRA configuration
    print("[3/6] Applying LoRA configuration...")
    validate_lora_target_modules(model, args.lora_target_modules)
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=args.lora_target_modules,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Prepare dataset
    print("[4/6] Preparing dataset...")
    if args.train_data:
        if not os.path.exists(args.train_data):
            raise FileNotFoundError(
                f"Training data file not found: {args.train_data}. "
                "Omit --train-data to use the built-in sample dataset."
            )
        with open(args.train_data) as f:
            samples = [json.loads(line) for line in f]
        print(f"  Loaded {len(samples)} samples from {args.train_data}")
    else:
        samples = create_sample_dataset()
        print(f"  Using built-in sample dataset ({len(samples)} samples)")

    tokenized_dataset = prepare_dataset(samples, tokenizer, args.max_seq_length)
    print(f"  Tokenized dataset size: {len(tokenized_dataset)}")

    # Set up training arguments
    print("[5/6] Starting training...")
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        fp16=False,
        bf16=False,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        report_to="mlflow",
        use_cpu=True,
        dataloader_pin_memory=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=default_data_collator,
    )

    train_result = trainer.train()

    # Save the fine-tuned model
    print("[6/6] Saving fine-tuned model...")
    os.makedirs(args.output_dir, exist_ok=True)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    # Log metrics
    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)

    print("\n" + "=" * 60)
    print("Fine-tuning completed successfully!")
    print(f"Model saved to: {args.output_dir}")
    print(f"Training loss: {metrics.get('train_loss', 'N/A')}")
    print("=" * 60)


if __name__ == "__main__":
    main()
