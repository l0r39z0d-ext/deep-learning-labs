"""Работа 2 заочного отделения. Задание: part-time/assignments/02/README.md.

Запуск: python pt02/run.py, для CI python pt02/run.py --fast.
Слияния BPE берутся из pt01/artifacts/bpe.json.
"""

import argparse
import csv
import json
import math
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from http.client import HTTPResponse
from itertools import pairwise
from pathlib import Path
from typing import Final, TypedDict, cast
from urllib.request import urlopen

import torch
import torch.nn.functional as F
from torch import nn
from typing_extensions import override

HERE: Final = Path(__file__).resolve().parent
ARTIFACTS: Final = HERE / "artifacts"
CORPUS: Final = HERE / "corpus.txt"
BPE_PATH: Final = HERE.parent / "pt01" / "artifacts" / "bpe.json"
CORPUS_URL: Final = (
    "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/"
    "master/books_before/WarAndPeace.txt"
)
WORD_RE: Final = re.compile(r"[а-я]+(?:-[а-я]+)*")
END_OF_WORD: Final = "</w>"
UNKNOWN: Final = "<unk>"

D_MODEL: Final = 128
N_LAYERS: Final = 4
N_HEADS: Final = 4
D_FF: Final = 512
CONTEXT: Final = 128
LEARNING_RATE: Final = 1e-3
FULL_STEPS: Final = 2000
FAST_STEPS: Final = 200
FULL_BATCH: Final = 32
FAST_BATCH: Final = 16
FULL_LOG_INTERVAL: Final = 100
FAST_LOG_INTERVAL: Final = 25
VAL_WINDOWS: Final = 20
TRAIN_FRACTION: Final = 0.9
SEED: Final = 0
PROMPT: Final = "князь андрей"
SAMPLE_TEMPERATURE: Final = 0.8
SAMPLE_NEW_TOKENS: Final = 60
FULL_GENERATION_TOKENS: Final = 80
FAST_GENERATION_TOKENS: Final = 40
FULL_EVAL_WORDS: Final = 2000
FAST_EVAL_WORDS: Final = 300
BIGRAM_ALPHA: Final = 0.01
LOOP_NGRAM: Final = 4


class TinyConfig(TypedDict):
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    d_ff: int
    context: int
    n_params: int
    steps: int
    batch: int
    lr: float
    seed: int
    train_tokens: int
    val_tokens: int
    bpe_merges: int
    train_minutes: float
    device: str


class Sample(TypedDict):
    step: int
    text: str


class SamplesArtifact(TypedDict):
    prompt: str
    temperature: float
    samples: list[Sample]


class GenerationRun(TypedDict, total=False):
    name: str
    temperature: float
    top_p: float | None
    text: str
    ids: list[int]
    n_tokens: int
    loop_start: int | None


class GenerationArtifact(TypedDict):
    model: str
    prompt: str
    max_new_tokens: int
    runs: list[GenerationRun]


class EvalMetrics(TypedDict):
    tokens: int
    nats_total: float
    nats_per_word: float
    ppl_per_word: float


class BigramEvalMetrics(EvalMetrics):
    alpha: float


class EvalArtifact(TypedDict):
    words: int
    bigram: BigramEvalMetrics
    tiny: EvalMetrics


class BpeData(TypedDict):
    merges: list[list[str]]


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model должно делиться на n_heads")
        self.n_heads: int = n_heads
        self.head_dim: int = d_model // n_heads
        self.q_proj: nn.Linear = nn.Linear(d_model, d_model)
        self.k_proj: nn.Linear = nn.Linear(d_model, d_model)
        self.v_proj: nn.Linear = nn.Linear(d_model, d_model)
        self.out_proj: nn.Linear = nn.Linear(d_model, d_model)

    def _split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch, length, _ = tensor.shape
        return tensor.view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)

    @override
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch, length, d_model = inputs.shape
        queries = self._split_heads(cast(torch.Tensor, self.q_proj(inputs)))
        keys = self._split_heads(cast(torch.Tensor, self.k_proj(inputs)))
        values = self._split_heads(cast(torch.Tensor, self.v_proj(inputs)))
        scores = queries @ keys.transpose(-2, -1) / math.sqrt(self.head_dim)
        # Верхний треугольник запрещен: токен не должен видеть будущее.
        causal_mask = torch.tril(
            torch.ones(length, length, dtype=torch.bool, device=inputs.device)
        )
        scores = scores.masked_fill(~causal_mask, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        attended = weights @ values
        attended = attended.transpose(1, 2).contiguous().view(batch, length, d_model)
        return cast(torch.Tensor, self.out_proj(attended))


class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.norm_attention: nn.LayerNorm = nn.LayerNorm(d_model)
        self.attention: CausalSelfAttention = CausalSelfAttention(d_model, n_heads)
        self.norm_mlp: nn.LayerNorm = nn.LayerNorm(d_model)
        self.mlp: nn.Sequential = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    @override
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        attention = cast(torch.Tensor, self.attention(self.norm_attention(inputs)))
        inputs = inputs + attention
        mlp = cast(torch.Tensor, self.mlp(self.norm_mlp(inputs)))
        return inputs + mlp


class TinyDecoder(nn.Module):
    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.context: int = CONTEXT
        self.token_embeddings: nn.Embedding = nn.Embedding(vocab_size, D_MODEL)
        self.position_embeddings: nn.Embedding = nn.Embedding(CONTEXT, D_MODEL)
        self.blocks: nn.ModuleList = nn.ModuleList(
            [DecoderBlock(D_MODEL, N_HEADS, D_FF) for _ in range(N_LAYERS)]
        )
        self.final_norm: nn.LayerNorm = nn.LayerNorm(D_MODEL)
        self.lm_head: nn.Linear = nn.Linear(D_MODEL, vocab_size)

    @override
    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        _, length = token_ids.shape
        if length > self.context:
            raise ValueError("Длина входа превышает контекст модели")
        positions = torch.arange(length, device=token_ids.device)
        token_vectors = cast(torch.Tensor, self.token_embeddings(token_ids))
        position_vectors = cast(torch.Tensor, self.position_embeddings(positions))
        hidden = token_vectors + position_vectors
        for block in self.blocks:
            hidden = cast(torch.Tensor, block(hidden))
        normalized = cast(torch.Tensor, self.final_norm(hidden))
        return cast(torch.Tensor, self.lm_head(normalized))


class BigramLanguageModel:
    def __init__(self, words: Sequence[str], alpha: float = BIGRAM_ALPHA) -> None:
        self.alpha: float = alpha
        self.unigram_counts: Counter[str] = Counter(words)
        self.context_counts: Counter[str] = Counter(words[:-1])
        self.bigram_counts: Counter[tuple[str, str]] = Counter(pairwise(words))
        self.vocab: set[str] = set(self.unigram_counts) | {UNKNOWN}
        self.vocab_size: int = len(self.vocab)

    def prob(self, left: str, right: str) -> float:
        left = left if left in self.vocab else UNKNOWN
        right = right if right in self.vocab else UNKNOWN
        numerator = self.bigram_counts.get((left, right), 0) + self.alpha
        denominator = self.context_counts.get(left, 0) + self.alpha * self.vocab_size
        return numerator / denominator if denominator else 0.0

    def nats(self, words: Sequence[str]) -> tuple[int, float]:
        total = 0.0
        count = 0
        for left, right in pairwise(words):
            total -= math.log(self.prob(left, right))
            count += 1
        return count, total


def normalize_text(text: str) -> str:
    return text.lower().replace("\u0451", "е")


def tokenize_words(text: str) -> list[str]:
    return WORD_RE.findall(normalize_text(text))


def load_words() -> list[str]:
    if not CORPUS.exists():
        with cast(HTTPResponse, urlopen(CORPUS_URL)) as response:
            _ = CORPUS.write_bytes(response.read())
    return tokenize_words(CORPUS.read_text(encoding="utf-8"))


def apply_merges(word: str, ranks: Mapping[tuple[str, str], int]) -> list[str]:
    symbols: list[str] = [*word, END_OF_WORD]
    while len(symbols) > 1:
        ranked_pairs: list[tuple[int, int]] = [
            (ranks[pair], index)
            for index, pair in enumerate(pairwise(symbols))
            if pair in ranks
        ]
        if not ranked_pairs:
            break
        _, merge_index = min(ranked_pairs)
        symbols = (
            symbols[:merge_index]
            + [symbols[merge_index] + symbols[merge_index + 1]]
            + symbols[merge_index + 2 :]
        )
    return symbols


def load_bpe(path: Path) -> tuple[dict[tuple[str, str], int], int]:
    data = cast(BpeData, json.loads(path.read_text(encoding="utf-8")))
    merges = [(left, right) for left, right in data["merges"]]
    return {pair: rank for rank, pair in enumerate(merges)}, len(merges)


def build_vocabulary(
    words: Iterable[str], ranks: Mapping[tuple[str, str], int]
) -> tuple[dict[str, int], list[str], dict[str, list[str]]]:
    tokenized_words = {word: apply_merges(word, ranks) for word in set(words)}
    tokens = sorted({token for parts in tokenized_words.values() for token in parts})
    return {token: index for index, token in enumerate(tokens)}, tokens, tokenized_words


def encode_words(
    words: Iterable[str],
    tokenized_words: Mapping[str, list[str]],
    token_to_id: Mapping[str, int],
) -> list[int]:
    return [token_to_id[token] for word in words for token in tokenized_words[word]]


def decode_tokens(ids: Iterable[int], vocabulary: Sequence[str]) -> str:
    pieces: list[str] = []
    for index in ids:
        token = vocabulary[index]
        if token.endswith(END_OF_WORD):
            pieces.append(token[: -len(END_OF_WORD)] + " ")
        else:
            pieces.append(token)
    return "".join(pieces).strip()


def encode_prompt(
    prompt: str,
    ranks: Mapping[tuple[str, str], int],
    token_to_id: Mapping[str, int],
) -> list[int]:
    return [
        token_to_id[token]
        for word in tokenize_words(prompt)
        for token in apply_merges(word, ranks)
    ]


@torch.no_grad()
def generate(
    model: TinyDecoder,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    temperature: float = 1.0,
    top_p: float | None = None,
    seed: int = SEED,
) -> list[int]:
    if temperature < 0:
        raise ValueError("temperature должна быть неотрицательной")
    if top_p is not None and not 0.0 < top_p <= 1.0:
        raise ValueError("top_p должен быть в интервале (0, 1]")
    was_training = model.training
    _ = model.eval()
    ids = list(prompt_ids)
    generated: list[int] = []
    sampling_generator = torch.Generator().manual_seed(seed)
    for _ in range(max_new_tokens):
        context_ids = ids[-model.context :]
        inputs = torch.tensor([context_ids], dtype=torch.long, device=DEVICE)
        logits = cast(torch.Tensor, model(inputs))[0, -1]
        if temperature == 0:
            next_id = int(torch.argmax(logits).item())
        else:
            logits = logits / temperature
            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                cumulative = torch.cumsum(sorted_probs, dim=-1)
                remove = cumulative > top_p
                # Сдвиг сохраняет первый токен и минимальный набор с суммой >= p.
                remove[1:] = remove[:-1].clone()
                remove[0] = False
                sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                probabilities = F.softmax(sorted_logits, dim=-1)
                sampled = torch.multinomial(
                    probabilities.cpu(), 1, generator=sampling_generator
                ).to(inputs.device)
                next_id = int(sorted_indices[sampled].item())
            else:
                probabilities = F.softmax(logits, dim=-1)
                next_id = int(
                    torch.multinomial(
                        probabilities.cpu(), 1, generator=sampling_generator
                    ).item()
                )
        ids.append(next_id)
        generated.append(next_id)
    if was_training:
        _ = model.train()
    return generated


def make_batch(
    stream: torch.Tensor,
    batch_size: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    starts = torch.randint(
        0,
        len(stream) - CONTEXT - 1,
        (batch_size,),
        generator=generator,
    )
    inputs = torch.stack([stream[start : start + CONTEXT] for start in starts])
    targets = torch.stack([stream[start + 1 : start + CONTEXT + 1] for start in starts])
    return inputs.to(DEVICE), targets.to(DEVICE)


@torch.no_grad()
def evaluate_loss(
    model: TinyDecoder, inputs: torch.Tensor, targets: torch.Tensor
) -> float:
    was_training = model.training
    _ = model.eval()
    logits = cast(torch.Tensor, model(inputs))
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
    if was_training:
        _ = model.train()
    return float(loss.item())


def fixed_windows(stream: torch.Tensor, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return make_batch(stream, VAL_WINDOWS, generator)


def first_repeat(ids: Sequence[int], n: int = LOOP_NGRAM) -> int | None:
    seen: set[tuple[int, ...]] = set()
    for index in range(n, len(ids) + 1):
        group = tuple(ids[index - n : index])
        if group in seen:
            return index - n
        seen.add(group)
    return None


@torch.no_grad()
def tiny_nats(model: TinyDecoder, ids: Sequence[int]) -> tuple[int, float]:
    was_training = model.training
    _ = model.eval()
    total = 0.0
    count = 0
    for start in range(0, len(ids) - 1, CONTEXT):
        target_end = min(start + CONTEXT, len(ids) - 1)
        input_start = max(0, target_end - CONTEXT)
        inputs_list = ids[input_start:target_end]
        targets_list = ids[start + 1 : target_end + 1]
        inputs = torch.tensor([inputs_list], dtype=torch.long, device=DEVICE)
        targets = torch.tensor(targets_list, dtype=torch.long, device=DEVICE)
        logits = cast(torch.Tensor, model(inputs))[0, -len(targets_list) :]
        total += float(F.cross_entropy(logits, targets, reduction="sum").item())
        count += len(targets_list)
    if was_training:
        _ = model.train()
    return count, total


def metrics(count: int, total: float, words: int) -> EvalMetrics:
    per_word = total / words
    return {
        "tokens": count,
        "nats_total": total,
        "nats_per_word": per_word,
        "ppl_per_word": math.exp(per_word),
    }


def write_json(path: Path, payload: object) -> None:
    _ = path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def select_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE: Final = select_device()


def main() -> None:
    parser = argparse.ArgumentParser()
    _ = parser.add_argument("--fast", action="store_true", help="быстрый режим для CI")
    _ = parser.add_argument(
        "--bpe", type=Path, default=BPE_PATH, help="путь к bpe.json"
    )
    args = parser.parse_args()
    use_fast: bool = cast(bool, args.fast)
    bpe_path: Path = cast(Path, args.bpe)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    steps = FAST_STEPS if use_fast else FULL_STEPS
    batch_size = FAST_BATCH if use_fast else FULL_BATCH
    log_interval = FAST_LOG_INTERVAL if use_fast else FULL_LOG_INTERVAL
    generation_tokens = FAST_GENERATION_TOKENS if use_fast else FULL_GENERATION_TOKENS
    eval_word_count = FAST_EVAL_WORDS if use_fast else FULL_EVAL_WORDS
    sample_steps = {0, 50, 100, steps} if use_fast else {0, 100, 500, steps}

    manual_seed = cast(Callable[[int], torch.Generator], torch.manual_seed)
    _ = manual_seed(SEED)
    words = load_words()
    train_end = int(len(words) * TRAIN_FRACTION)
    train_words = words[:train_end]
    val_words = words[train_end:]
    ranks, bpe_merges = load_bpe(bpe_path)
    token_to_id, vocabulary, tokenized_words = build_vocabulary(words, ranks)
    train_ids = encode_words(train_words, tokenized_words, token_to_id)
    val_ids = encode_words(val_words, tokenized_words, token_to_id)
    train_stream = torch.tensor(train_ids, dtype=torch.long)
    val_stream = torch.tensor(val_ids, dtype=torch.long)

    model = TinyDecoder(len(vocabulary)).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    batch_generator = torch.Generator().manual_seed(SEED)
    train_val_inputs, train_val_targets = fixed_windows(train_stream, SEED + 1)
    val_inputs, val_targets = fixed_windows(val_stream, SEED + 2)
    prompt_ids = encode_prompt(PROMPT, ranks, token_to_id)

    samples: list[Sample] = []
    curve: list[dict[str, float | int]] = []
    initial_train_loss = evaluate_loss(model, train_val_inputs, train_val_targets)
    initial_val_loss = evaluate_loss(model, val_inputs, val_targets)
    curve.append(
        {"step": 0, "train_loss": initial_train_loss, "val_loss": initial_val_loss}
    )
    initial_sample = generate(
        model,
        prompt_ids,
        SAMPLE_NEW_TOKENS,
        temperature=SAMPLE_TEMPERATURE,
        seed=SEED,
    )
    samples.append(
        {
            "step": 0,
            "text": decode_tokens([*prompt_ids, *initial_sample], vocabulary),
        }
    )

    print(
        f"device={DEVICE}, vocab={len(vocabulary)}, params="
        + f"{sum(parameter.numel() for parameter in model.parameters()):,}, "
        + f"train_tokens={len(train_ids):,}"
    )
    print(f"step=0 train_loss={initial_train_loss:.4f} val_loss={initial_val_loss:.4f}")
    training_started = time.perf_counter()
    interval_losses: list[float] = []
    for step in range(1, steps + 1):
        _ = model.train()
        inputs, targets = make_batch(train_stream, batch_size, batch_generator)
        logits = cast(torch.Tensor, model(inputs))
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        backward = cast(Callable[[], None], loss.backward)
        backward()
        optimizer_step = cast(Callable[[], None], optimizer.step)
        optimizer_step()
        interval_losses.append(float(loss.item()))

        if step % log_interval == 0 or step == steps:
            train_loss = sum(interval_losses) / len(interval_losses)
            val_loss = evaluate_loss(model, val_inputs, val_targets)
            curve.append({"step": step, "train_loss": train_loss, "val_loss": val_loss})
            interval_losses = []
            print(f"step={step} train_loss={train_loss:.4f} val_loss={val_loss:.4f}")
        if step in sample_steps:
            generated = generate(
                model,
                prompt_ids,
                SAMPLE_NEW_TOKENS,
                temperature=SAMPLE_TEMPERATURE,
                seed=SEED + step,
            )
            samples.append(
                {
                    "step": step,
                    "text": decode_tokens([*prompt_ids, *generated], vocabulary),
                }
            )
    train_minutes = (time.perf_counter() - training_started) / 60

    config: TinyConfig = {
        "vocab_size": len(vocabulary),
        "d_model": D_MODEL,
        "n_layers": N_LAYERS,
        "n_heads": N_HEADS,
        "d_ff": D_FF,
        "context": CONTEXT,
        "n_params": sum(parameter.numel() for parameter in model.parameters()),
        "steps": steps,
        "batch": batch_size,
        "lr": LEARNING_RATE,
        "seed": SEED,
        "train_tokens": len(train_ids),
        "val_tokens": len(val_ids),
        "bpe_merges": bpe_merges,
        "train_minutes": train_minutes,
        "device": DEVICE,
    }
    write_json(ARTIFACTS / "tiny_config.json", config)
    with (ARTIFACTS / "train_curve.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["step", "train_loss", "val_loss"])
        for row in curve:
            writer.writerow(
                [
                    row["step"],
                    f"{row['train_loss']:.4f}",
                    f"{row['val_loss']:.4f}",
                ]
            )
    samples_artifact: SamplesArtifact = {
        "prompt": PROMPT,
        "temperature": SAMPLE_TEMPERATURE,
        "samples": samples,
    }
    write_json(ARTIFACTS / "samples.json", samples_artifact)

    runs: list[GenerationRun] = []
    modes = [
        ("greedy", 0.0, None),
        ("t0.7", 0.7, None),
        ("t1.5", 1.5, None),
        ("top_p0.9", 1.0, 0.9),
    ]
    for index, (name, temperature, top_p) in enumerate(modes):
        generated = generate(
            model,
            prompt_ids,
            generation_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=SEED + index,
        )
        run: GenerationRun = {
            "name": name,
            "temperature": temperature,
            "top_p": top_p,
            "text": decode_tokens(generated, vocabulary),
            "ids": generated,
            "n_tokens": len(generated),
        }
        if name == "greedy":
            run["loop_start"] = first_repeat(generated)
        runs.append(run)
    generation_artifact: GenerationArtifact = {
        "model": "tiny",
        "prompt": PROMPT,
        "max_new_tokens": generation_tokens,
        "runs": runs,
    }
    write_json(ARTIFACTS / "generation.json", generation_artifact)

    eval_words = val_words[:eval_word_count]
    bigram = BigramLanguageModel(train_words)
    bigram_count, bigram_total = bigram.nats(eval_words)
    eval_ids = encode_words(eval_words, tokenized_words, token_to_id)
    tiny_count, tiny_total = tiny_nats(model, eval_ids)
    bigram_metrics: BigramEvalMetrics = {
        **metrics(bigram_count, bigram_total, len(eval_words)),
        "alpha": BIGRAM_ALPHA,
    }
    evaluation: EvalArtifact = {
        "words": len(eval_words),
        "bigram": bigram_metrics,
        "tiny": metrics(tiny_count, tiny_total, len(eval_words)),
    }
    write_json(ARTIFACTS / "eval.json", evaluation)
    print(f"train_minutes={train_minutes:.2f}")
    print(f"bigram_nats={evaluation['bigram']['nats_per_word']:.4f}")
    print(f"tiny_nats={evaluation['tiny']['nats_per_word']:.4f}")


if __name__ == "__main__":
    main()
