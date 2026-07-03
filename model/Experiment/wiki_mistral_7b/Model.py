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
print("TINYLLM TRAINING — STAGE 1: Wikipedia pretrain, STAGE 2: chat fine-tune")
print("=" * 80)

# =====================================================
# CONFIG
# =====================================================
embedding_dim = 512
n_heads = 8
n_layers = 8
block_size = 360

micro_batch_size = 32
grad_accum_steps = 4
warmup_steps = 100
weight_decay = 0.1
grad_clip = 1.0

eval_interval = 100
ckpt_every = 500
cache_dir = "token_cache"

# --- Stage 1: Wikipedia pretraining (knowledge) ---
PRETRAIN_STEPS = 3000
PRETRAIN_LR_MAX, PRETRAIN_LR_MIN = 3e-4, 3e-5
WIKI_TOKEN_BUDGET = 20_000_000     # total raw wikipedia tokens to pull (adjust to taste)
WIKI_DATASET = "wikimedia/wikipedia"
WIKI_CONFIG = "20231101.en"
PRETRAIN_CKPT = "pretrain_checkpoint.pt"
PRETRAIN_FINAL = "pretrain_final.pt"

# --- Stage 2: Chat fine-tuning (conversation behavior) ---
FINETUNE_STEPS = 1500
FINETUNE_LR_MAX, FINETUNE_LR_MIN = 5e-5, 5e-6   # lower LR than pretraining
MAX_EXAMPLES_PER_CHAT_CONFIG = 40_000
FINETUNE_CKPT = "finetune_checkpoint.pt"
FINETUNE_FINAL = "finetune_final.pt"

VAL_HOLD_OUT_EVERY = 50  # 1 in N examples/articles reserved for validation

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

tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-v0.3",token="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")
tokenizer.pad_token = tokenizer.eos_token

# Special tokens are added now (even though stage 1 text won't use them) so the
# vocab size — and therefore the embedding/head shapes — stay identical across
# both stages. That's what lets stage 2 load stage 1's weights directly.
SPECIAL_TOKENS = ["<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]
tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
vocab_size = len(tokenizer)
END_ID = tokenizer.convert_tokens_to_ids("<|end|>")

print(f"Vocabulary size (with special tokens): {vocab_size:,}")


def batched_encode(texts, batch_size=1000, desc="tokenizing"):
    """Tokenize a list of strings via the fast tokenizer's native batching."""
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


# =====================================================
# STAGE 1 CORPUS: raw Wikipedia text (no chat tags)
# =====================================================
def build_wikipedia_corpus():
    """Stream Wikipedia articles and tokenize until we hit the token budget.

    Streaming avoids downloading the full multi-GB dump. Articles are split
    between train/val by index so held-out text never trains the model.
    """
    print(f"  streaming {WIKI_DATASET}/{WIKI_CONFIG}...")
    ds = load_dataset(WIKI_DATASET, WIKI_CONFIG, split="train", streaming=True)

    train_tokens, val_tokens = [], []
    article_idx = 0
    total_tokens = 0
    text_batch, is_val_batch = [], []

    def flush(texts, is_val_flags):
        nonlocal total_tokens
        ids_list = tokenizer(texts, add_special_tokens=False)["input_ids"]
        for ids, is_val in zip(ids_list, is_val_flags):
            ids.append(tokenizer.eos_token_id)  # article boundary
            if is_val:
                val_tokens.extend(ids)
            else:
                train_tokens.extend(ids)
            total_tokens += len(ids)

    for example in ds:
        text = example.get("text", "").strip()
        if not text:
            continue

        is_val = (article_idx % VAL_HOLD_OUT_EVERY == 0)
        text_batch.append(text)
        is_val_batch.append(is_val)
        article_idx += 1

        if len(text_batch) >= 500:
            flush(text_batch, is_val_batch)
            text_batch, is_val_batch = [], []
            print(f"    wikipedia tokenize: {total_tokens:,}/{WIKI_TOKEN_BUDGET:,} tokens "
                  f"({article_idx:,} articles)")

        if total_tokens >= WIKI_TOKEN_BUDGET:
            break

    if text_batch:
        flush(text_batch, is_val_batch)

    print(f"  wikipedia corpus done: {len(train_tokens):,} train tokens, "
          f"{len(val_tokens):,} val tokens, {article_idx:,} articles")
    return train_tokens, val_tokens


# =====================================================
# STAGE 2 CORPUS: chat conversations (with role tags)
# =====================================================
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


# =====================================================
# BATCHING (single-source; each stage trains on one corpus)
# =====================================================
def get_batch(source, batch_size, block_size):
    xs, ys = [], []
    for _ in range(batch_size):
        i = torch.randint(0, len(source) - block_size - 1, (1,)).item()
        xs.append(source[i:i + block_size])
        ys.append(source[i + 1:i + block_size + 1])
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


def build_optimizer(model, lr_max):
    decay_params, no_decay_params = [], []
    for name, p in model.named_parameters():
        (no_decay_params if p.dim() < 2 else decay_params).append(p)

    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr_max,
        betas=(0.9, 0.95),
    )


def make_lr_schedule(lr_max, lr_min, warmup, total_steps):
    def get_lr(step):
        if step < warmup:
            return lr_max * (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        progress = min(progress, 1.0)
        return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * progress))
    return get_lr


# =====================================================
# GENERIC TRAINING LOOP (reused for both stages)
# =====================================================
def train_stage(stage_name, model, optimizer, scaler, train_data, val_data,
                 total_steps, lr_max, lr_min, ckpt_path, final_path):

    train_data = train_data.to(device) if device.type == "cpu" else train_data
    val_data = val_data.to(device) if device.type == "cpu" else val_data

    get_lr = make_lr_schedule(lr_max, lr_min, warmup_steps, total_steps)

    start_step = 0
    if os.path.exists(ckpt_path):
        print(f"\n[{stage_name}] Resuming from {ckpt_path}...")
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        start_step = ckpt["step"]
        print(f"[{stage_name}] Resumed at step {start_step}")
    else:
        print(f"\n[{stage_name}] No checkpoint found, starting fresh.")

    def save_checkpoint(step, path):
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "step": step,
            },
            path,
        )

    print(f"[{stage_name}] Training from step {start_step} to {total_steps}...\n")

    model.train()
    best_val_loss = float("inf")

    for step in range(start_step, total_steps):
        current_lr = get_lr(step)
        for g in optimizer.param_groups:
            g["lr"] = current_lr

        optimizer.zero_grad(set_to_none=True)
        accumulated_loss = 0.0

        for _ in range(grad_accum_steps):
            x, y = get_batch(train_data, micro_batch_size, block_size)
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
                vx, vy = get_batch(val_data, micro_batch_size, block_size)
                vx, vy = vx.to(device), vy.to(device)
                _, vloss = model(vx, vy)
            model.train()

            best_val_loss = min(best_val_loss, vloss.item())
            print(
                f"[{stage_name}] step {step:6d} | lr {current_lr:.2e} | "
                f"train {accumulated_loss:.4f} | val {vloss.item():.4f}"
            )

        if step > start_step and step % ckpt_every == 0:
            save_checkpoint(step, ckpt_path)

    save_checkpoint(total_steps, final_path)
    print(f"\n[{stage_name}] complete. Best val loss: {best_val_loss:.4f}. Saved: {final_path}")
    return best_val_loss


# =====================================================
# STAGE 1: PRETRAIN ON WIKIPEDIA (knowledge)
# =====================================================
print("\n" + "=" * 80)
print("STAGE 1: Wikipedia pretraining")
print("=" * 80)

wiki_train, wiki_val = build_or_load("wikipedia", build_wikipedia_corpus)
print(f"Wikipedia tokens: train {len(wiki_train):,} | val {len(wiki_val):,}")

if len(wiki_train) <= block_size + 1:
    raise ValueError(f"wikipedia_train has only {len(wiki_train)} tokens, "
                      f"need > block_size+1 ({block_size + 1}). Raise WIKI_TOKEN_BUDGET.")

model = TinyLLM().to(device)
params = sum(p.numel() for p in model.parameters())
print(f"Model parameters: {params:,}")

optimizer = build_optimizer(model, PRETRAIN_LR_MAX)
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

if os.path.exists(PRETRAIN_FINAL):
    print(f"Stage 1 already completed ({PRETRAIN_FINAL} found), loading it and skipping training.")
    ckpt = torch.load(PRETRAIN_FINAL, map_location=device)
    model.load_state_dict(ckpt["model"])
else:
    train_stage(
        "pretrain", model, optimizer, scaler, wiki_train, wiki_val,
        PRETRAIN_STEPS, PRETRAIN_LR_MAX, PRETRAIN_LR_MIN,
        PRETRAIN_CKPT, PRETRAIN_FINAL,
    )

# =====================================================
# STAGE 2: FINE-TUNE ON CHAT (conversational behavior)
# =====================================================
print("\n" + "=" * 80)
print("STAGE 2: Chat fine-tuning")
print("=" * 80)

chat_train, chat_val = build_or_load("chat", build_chat_corpus)
print(f"Chat tokens: train {len(chat_train):,} | val {len(chat_val):,}")

if len(chat_train) <= block_size + 1:
    raise ValueError(f"chat_train has only {len(chat_train)} tokens, "
                      f"need > block_size+1 ({block_size + 1})")

# Fresh optimizer + scaler for fine-tuning; only the model weights carry over
# from stage 1 unless a stage-2 checkpoint already exists (resume case).
finetune_optimizer = build_optimizer(model, FINETUNE_LR_MAX)
finetune_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

train_stage(
    "finetune", model, finetune_optimizer, finetune_scaler, chat_train, chat_val,
    FINETUNE_STEPS, FINETUNE_LR_MAX, FINETUNE_LR_MIN,
    FINETUNE_CKPT, FINETUNE_FINAL,
)

# =====================================================
# QUICK SANITY GENERATIONS (using the fine-tuned chat model)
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


print("\n" + "=" * 80)
print("SANITY GENERATIONS")
print("=" * 80)
print(generate_answer("How are you?"))
print()
print(generate_answer("What is the capital of France?"))
print()
print(generate_answer("Tell me something interesting about the Roman Empire."))
