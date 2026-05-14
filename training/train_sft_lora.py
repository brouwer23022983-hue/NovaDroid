from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> int:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    parser = argparse.ArgumentParser(description="Train Nova SFT LoRA adapter locally.")
    parser.add_argument("--model", default="BramVanroy/GEITje-7B-ultra-sft")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--load-in-4bit", action="store_true", help="Use QLoRA 4-bit loading when CUDA is available.")
    parser.add_argument("--optim", default="adamw_torch")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--max-grad-norm", type=float, default=0.3)
    parser.add_argument("--max-gpu-memory-gb", type=float, default=0.0)
    parser.add_argument("--max-cpu-memory-gb", type=float, default=24.0)
    parser.add_argument("--save-steps", type=int, default=250)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--pause-file", default="")
    parser.add_argument("--resume-from-checkpoint", default="")
    args = parser.parse_args()

    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        raise SystemExit(
            "Training packages ontbreken. Run: pip install -r requirements-training.txt"
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    rows = [
        json.loads(line)
        for line in Path(args.data).read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    texts = [render_messages(row["messages"], tokenizer) for row in rows]
    dataset = Dataset.from_dict({"text": texts})

    model_kwargs: dict[str, object] = {
        "torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
        "device_map": "auto" if torch.cuda.is_available() else None,
        "low_cpu_mem_usage": True,
    }
    if torch.cuda.is_available() and args.max_gpu_memory_gb > 0:
        model_kwargs["max_memory"] = {
            0: f"{args.max_gpu_memory_gb:.1f}GiB",
            "cpu": f"{args.max_cpu_memory_gb:.1f}GiB",
        }
    if args.load_in_4bit and torch.cuda.is_available():
        try:
            from transformers import BitsAndBytesConfig
        except ImportError as exc:
            raise SystemExit("BitsAndBytesConfig ontbreekt. Installeer bitsandbytes.") from exc
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    if args.load_in_4bit and torch.cuda.is_available():
        model = prepare_model_for_kbit_training(model)
    if hasattr(model, "config"):
        model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )

    training_args = SFTConfig(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        logging_steps=10,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        fp16=False,
        bf16=False,
        report_to="none",
        dataset_text_field="text",
        max_length=args.max_seq_length,
        gradient_checkpointing=True,
        optim=args.optim,
        max_grad_norm=args.max_grad_norm,
    )
    class PauseFileCallback(TrainerCallback):
        def __init__(self, pause_file: Path) -> None:
            self.pause_file = pause_file

        def on_step_end(self, args: object, state: object, control: object, **_: object) -> object:
            if self.pause_file.exists():
                step = getattr(state, "global_step", "onbekend")
                print(
                    f"Nova pause-file gezien na step {step}. Checkpoint wordt opgeslagen en training stopt.",
                    flush=True,
                )
                control.should_save = True
                control.should_training_stop = True
            return control

    callbacks = []
    pause_file = Path(args.pause_file) if args.pause_file else None
    if pause_file is not None:
        callbacks.append(PauseFileCallback(pause_file))

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        callbacks=callbacks,
    )
    resume_from_checkpoint = args.resume_from_checkpoint.strip() or None
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)
    return 0


def render_messages(messages: list[dict[str, str]], tokenizer: object) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(messages, tokenize=False)

    chunks = []
    for message in messages:
        role = message["role"]
        chunks.append(f"<|{role}|>\n{message['content']}</s>")
    return "\n".join(chunks)


if __name__ == "__main__":
    raise SystemExit(main())
