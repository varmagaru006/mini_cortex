import os
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer
from datasets import load_dataset

from transformer_blocks import Block, RMSNorm, build_rope_cache

print("=" * 80)
print("TINYLLM TRAINING (chat + QA + synthetic arithmetic mixture)")
print("=" * 80)

# =====================================================
# CONFIG
# =====================================================
embedding_dim = 256
n_heads = 8
n_layers = 8
block_size = 512

micro_batch_size = 32
grad_accum_steps = 4
max_steps = 20_000
warmup_steps = 500
lr_max, lr_min = 3e-4, 3e-5
weight_decay = 0.1
grad_clip = 1.0

eval_interval = 100
ckpt_every = 500
ckpt_path = "checkpoint.pt"
cache_dir = "token_cache"

CHAT_WEIGHT, QA_WEIGHT, MATH_WEIGHT = 0.5, 0.3, 0.2
VAL_HOLD_OUT_EVERY = 50  # 1 in N examples reserved for validation, per source

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = torch.cuda.is_available()
amp_device = "cuda" if use_amp else "cpu"
amp_dtype = torch.float16
print(f"Device: {device} | mixed precision: {use_amp}")

os.makedirs(cache_dir, exist_ok=True)

# =====================================================
# TOKENIZER
# =====================================================
print("\nLoading GPT-2 tokenizer...")

tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

SPECIAL_TOKENS = ["<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]
tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
vocab_size = len(tokenizer)
END_ID = tokenizer.convert_tokens_to_ids("<|end|>")

print(f"Vocabulary size (with special tokens): {vocab_size:,}")


def batched_encode(texts, batch_size=1000, desc="tokenizing"):
    """Tokenize a list of strings via the fast tokenizer's native batching.

    Orders of magnitude faster than calling tokenizer.encode() once per string in a
    Python loop, and prints progress so a large corpus doesn't look hung.
    """
    ids = []
    total = len(texts)
    for start in range(0, total, batch_size):
        chunk = texts[start:start + batch_size]
        for row in tokenizer(chunk, add_special_tokens=False)["input_ids"]:
            ids.extend(row)
        done = min(start + batch_size, total)
        if done % (batch_size * 5) == 0 or done == total:
            print(f"    {desc}: {done:,}/{total:,}")
    return ids


def cap_dataset(ds, max_examples, seed=0):
    """Randomly subsample a HF dataset so prep time doesn't scale with huge configs."""
    if len(ds) <= max_examples:
        return ds
    return ds.shuffle(seed=seed).select(range(max_examples))


# =====================================================
# DATASET MIXTURE (chat / QA / synthetic arithmetic)
# =====================================================
MAX_EXAMPLES_PER_CHAT_CONFIG = 40_000
MAX_QA_EXAMPLES = 40_000

def build_or_load(name, builder_fn):
    train_path = os.path.join(cache_dir, f"{name}_train.pt")
    val_path = os.path.join(cache_dir, f"{name}_val.pt")

    if os.path.exists(train_path) and os.path.exists(val_path):
        print(f"Loading cached tokens for '{name}'...")
        return torch.load(train_path), torch.load(val_path)

    print(f"Building tokens for '{name}'...")
    train_tokens, val_tokens = builder_fn()
    train_tensor = torch.tensor(train_tokens, dtype=torch.long)
    val_tensor = torch.tensor(val_tokens, dtype=torch.long)
    torch.save(train_tensor, train_path)
    torch.save(val_tensor, val_path)
    return train_tensor, val_tensor


ROLE_TAGS = {"system": "<|system|>", "user": "<|user|>", "assistant": "<|assistant|>"}


def build_chat_corpus():
    """General chat/instruction data from HuggingFaceTB/smoltalk."""
    configs = ["systemchats-30k", "smol-magpie-ultra", "everyday-conversations"]
    train_texts, val_texts = [], []
    example_idx = 0

    for config in configs:
        print(f"  loading smoltalk/{config}...")
        try:
            ds = load_dataset("HuggingFaceTB/smoltalk", config, split="train")
        except Exception as e:
            print(f"  skipping {config}: {e}")
            continue

        ds = cap_dataset(ds, MAX_EXAMPLES_PER_CHAT_CONFIG)
        print(f"  using {len(ds):,} examples from {config}")

        for example in ds:
            conversation = ""
            for msg in example["messages"]:
                tag = ROLE_TAGS.get(msg["role"], "<|user|>")
                conversation += f"{tag}{msg['content']}"
            conversation += "<|end|>"

            bucket = val_texts if example_idx % VAL_HOLD_OUT_EVERY == 0 else train_texts
            bucket.append(conversation)
            example_idx += 1

    train_tokens = batched_encode(train_texts, desc="chat train tokenize")
    val_tokens = batched_encode(val_texts, desc="chat val tokenize")
    return train_tokens, val_tokens


def build_qa_corpus():
    """Short factual question-answering data from SQuAD."""
    print("  loading squad...")
    ds = load_dataset("squad", split="train")
    ds = cap_dataset(ds, MAX_QA_EXAMPLES)
    print(f"  using {len(ds):,} examples from squad")

    train_texts, val_texts = [], []

    for i, example in enumerate(ds):
        question = example["question"].strip()
        answers = example["answers"]["text"]
        if not answers:
            continue
        answer = answers[0].strip()
        if not answer:
            continue

        text = f"<|user|>{question}<|assistant|>{answer}<|end|>"
        bucket = val_texts if i % VAL_HOLD_OUT_EVERY == 0 else train_texts
        bucket.append(text)

    train_tokens = batched_encode(train_texts, desc="qa train tokenize")
    val_tokens = batched_encode(val_texts, desc="qa val tokenize")
    return train_tokens, val_tokens


def build_math_corpus(n_examples=40_000, seed=0):
    """Synthetic templated arithmetic with an explicit step-by-step answer."""
    rng = random.Random(seed)
    train_texts, val_texts = [], []

    for i in range(n_examples):
        a, b = rng.randint(0, 99), rng.randint(0, 99)
        op = rng.choice(["+", "-"])

        if op == "-":
            a, b = max(a, b), min(a, b)  # keep results non-negative

        result = a + b if op == "+" else a - b
        question = f"What is {a} {op} {b}?"
        answer = f"{a} {op} {b} = {result}. Answer: {result}"
        text = f"<|user|>{question}<|assistant|>{answer}<|end|>"

        bucket = val_texts if i % VAL_HOLD_OUT_EVERY == 0 else train_texts
        bucket.append(text)

    train_tokens = batched_encode(train_texts, desc="math train tokenize")
    val_tokens = batched_encode(val_texts, desc="math val tokenize")
    return train_tokens, val_tokens


print("\nPreparing dataset mixture...")
chat_train, chat_val = build_or_load("chat", build_chat_corpus)
qa_train, qa_val = build_or_load("qa", build_qa_corpus)
math_train, math_val = build_or_load("math", build_math_corpus)

print(f"Chat tokens: train {len(chat_train):,} | val {len(chat_val):,}")
print(f"QA tokens:   train {len(qa_train):,} | val {len(qa_val):,}")
print(f"Math tokens: train {len(math_train):,} | val {len(math_val):,}")

train_sources = [chat_train, qa_train, math_train]
val_sources = [chat_val, qa_val, math_val]
source_weights = [CHAT_WEIGHT, QA_WEIGHT, MATH_WEIGHT]

for name, src in zip(["chat_train", "qa_train", "math_train"], train_sources):
    if len(src) <= block_size + 1:
        raise ValueError(f"{name} has only {len(src)} tokens, need > block_size+1 ({block_size + 1})")

# =====================================================
# BATCHING (weighted sampling across sources)
# =====================================================
def get_batch(sources, weights, batch_size, block_size):
    chosen = random.choices(range(len(sources)), weights=weights, k=batch_size)
    xs, ys = [], []

    for src_idx in chosen:
        src = sources[src_idx]
        i = torch.randint(0, len(src) - block_size - 1, (1,)).item()
        xs.append(src[i:i + block_size])
        ys.append(src[i + 1:i + block_size + 1])

    return torch.stack(xs), torch.stack(ys)


# =====================================================
# MODEL
# =====================================================
class TinyLLM(nn.Module):

    def __init__(self):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.dropout = nn.Dropout(0.1)

        self.blocks = nn.ModuleList([
            Block(embedding_dim, n_heads)
            for _ in range(n_layers)
        ])

        self.norm = RMSNorm(embedding_dim)
        self.head = nn.Linear(embedding_dim, vocab_size, bias=False)
        self.head.weight = self.embedding.weight  # weight tying

        head_dim = embedding_dim // n_heads
        cos, sin = build_rope_cache(head_dim, block_size)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        self._scale_residual_projections()

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, 0.0, 0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, 0.0, 0.02)

    def _scale_residual_projections(self):
        # GPT-2-style: scale down residual-branch output projections so
        # residual-stream variance doesn't grow with depth.
        scale = 0.02 / math.sqrt(2 * n_layers)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("down.weight"):
                nn.init.normal_(p, 0.0, scale)

    def forward(self, idx, targets=None):
        x = self.dropout(self.embedding(idx))

        for block in self.blocks:
            x = block(x, self.rope_cos, self.rope_sin)

        x = self.norm(x)
        logits = self.head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_tokens=40, temperature=0.8, top_k=40, end_token_id=None):
        was_training = self.training
        self.eval()

        for _ in range(max_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature

            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
                logits[logits < v[:, [-1]]] = -float("inf")

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, 1)
            idx = torch.cat([idx, next_token], dim=1)

            if end_token_id is not None and idx.shape[0] == 1 and next_token.item() == end_token_id:
                break

        if was_training:
            self.train()

        return idx


model = TinyLLM().to(device)

params = sum(p.numel() for p in model.parameters())
trunk_params = sum(p.numel() for n, p in model.named_parameters() if "embedding" not in n and "head" not in n)

print(f"\nModel parameters: {params:,} (trunk: {trunk_params:,}, tied embedding/head: {params - trunk_params:,})")

# =====================================================
# OPTIMIZER (no weight decay on 1D params: norms/biases)
# =====================================================
decay_params, no_decay_params = [], []
for name, p in model.named_parameters():
    (no_decay_params if p.dim() < 2 else decay_params).append(p)

optimizer = torch.optim.AdamW(
    [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ],
    lr=lr_max,
    betas=(0.9, 0.95),
)


def get_lr(step):
    if step < warmup_steps:
        return lr_max * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    progress = min(progress, 1.0)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * progress))


scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

# =====================================================
# CHECKPOINT (resume-safe: model + optimizer + scaler + step)
# =====================================================
start_step = 0

if os.path.exists(ckpt_path):
    print(f"\nResuming from {ckpt_path}...")
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scaler.load_state_dict(ckpt["scaler"])
    start_step = ckpt["step"]
    print(f"Resumed at step {start_step}")
else:
    print("\nNo checkpoint found, starting fresh training run.")


def save_checkpoint(step):
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "step": step,
        },
        ckpt_path,
    )


# =====================================================
# TRAINING
# =====================================================
print(f"\nTraining from step {start_step} to {max_steps}...\n")

model.train()
best_val_loss = float("inf")

for step in range(start_step, max_steps):
    current_lr = get_lr(step)
    for g in optimizer.param_groups:
        g["lr"] = current_lr

    optimizer.zero_grad(set_to_none=True)
    accumulated_loss = 0.0

    for _ in range(grad_accum_steps):
        x, y = get_batch(train_sources, source_weights, micro_batch_size, block_size)
        x, y = x.to(device), y.to(device)

        with torch.autocast(device_type=amp_device, dtype=amp_dtype, enabled=use_amp):
            _, loss = model(x, y)
            loss = loss / grad_accum_steps

        scaler.scale(loss).backward()
        accumulated_loss += loss.item()

    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    scaler.step(optimizer)
    scaler.update()

    if step % eval_interval == 0:
        model.eval()
        with torch.no_grad(), torch.autocast(device_type=amp_device, dtype=amp_dtype, enabled=use_amp):
            vx, vy = get_batch(val_sources, source_weights, micro_batch_size, block_size)
            vx, vy = vx.to(device), vy.to(device)
            _, vloss = model(vx, vy)
        model.train()

        best_val_loss = min(best_val_loss, vloss.item())
        print(
            f"step {step:6d} | lr {current_lr:.2e} | "
            f"train {accumulated_loss:.4f} | val {vloss.item():.4f}"
        )

    if step > start_step and step % ckpt_every == 0:
        save_checkpoint(step)

save_checkpoint(max_steps)

print("\nTraining complete")
print(f"Best validation loss: {best_val_loss:.4f}")
print(f"Model saved: {ckpt_path}")

# =====================================================
# QUICK SANITY GENERATIONS
# =====================================================
def generate_answer(prompt):
    text = f"<|user|>{prompt}<|assistant|>"
    tokens = tokenizer.encode(text, return_tensors="pt").to(device)

    output = model.generate(
        tokens,
        max_tokens=40,
        temperature=0.8,
        top_k=50,
        end_token_id=END_ID,
    )

    return tokenizer.decode(output[0], skip_special_tokens=True)


print(generate_answer("How are you?"))
print()
print(generate_answer("What is 12 + 8?"))
print()
print(generate_answer("What is the capital of France?"))
