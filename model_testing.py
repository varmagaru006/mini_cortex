import torch
from transformers import AutoTokenizer

from transformer_blocks import Block, RMSNorm, build_rope_cache

# =====================================================
# CONFIG (must match the config used to train the checkpoint)
# =====================================================
embedding_dim = 256
n_heads = 8
n_layers = 8
block_size = 512

CHECKPOINT_PATH = r"C:\Users\srinike\Downloads\checkpoint.pt"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# =====================================================
# TOKENIZER
# =====================================================
tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

SPECIAL_TOKENS = ["<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]
tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
vocab_size = len(tokenizer)
END_ID = tokenizer.convert_tokens_to_ids("<|end|>")


# =====================================================
# MODEL
# =====================================================
class TinyLLM(torch.nn.Module):
    def __init__(self):
        super().__init__()

        self.embedding = torch.nn.Embedding(vocab_size, embedding_dim)
        self.dropout = torch.nn.Dropout(0.1)

        self.blocks = torch.nn.ModuleList([
            Block(embedding_dim, n_heads)
            for _ in range(n_layers)
        ])

        self.norm = RMSNorm(embedding_dim)
        self.head = torch.nn.Linear(embedding_dim, vocab_size, bias=False)
        self.head.weight = self.embedding.weight

        head_dim = embedding_dim // n_heads
        cos, sin = build_rope_cache(head_dim, block_size)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, idx):
        x = self.dropout(self.embedding(idx))

        for block in self.blocks:
            x = block(x, self.rope_cos, self.rope_sin)

        x = self.norm(x)
        return self.head(x)

    @torch.no_grad()
    def generate(self, idx, max_tokens=40, temperature=0.8, top_k=40, end_token_id=None):
        self.eval()

        for _ in range(max_tokens):
            idx_cond = idx[:, -block_size:]
            logits = self(idx_cond)
            logits = logits[:, -1, :] / temperature

            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
                logits[logits < v[:, [-1]]] = -float("inf")

            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, 1)
            idx = torch.cat([idx, next_token], dim=1)

            if end_token_id is not None and idx.shape[0] == 1 and next_token.item() == end_token_id:
                break

        return idx


# =====================================================
# LOAD MODEL
# =====================================================
model = TinyLLM().to(device)

checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
state_dict = checkpoint["model"] if "model" in checkpoint else checkpoint
model.load_state_dict(state_dict)
model.eval()

print("Model loaded successfully!")

# =====================================================
# TESTING
# =====================================================
def generate_text(prompt):
    text = f"<|user|>{prompt}<|assistant|>"
    tokens = tokenizer.encode(text, return_tensors="pt").to(device)

    output = model.generate(
        tokens,
        max_tokens=60,
        temperature=0.8,
        top_k=50,
        end_token_id=END_ID,
    )

    return tokenizer.decode(output[0], skip_special_tokens=True)


print(generate_text("How are you"))
print(generate_text("Why"))
print(generate_text("How"))

while True:
    text = input("User: ")

    if text.lower() in ["exit", "quit"]:
        break

    print("Assistant:", generate_text(text))
