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
    _ = parser.add_argument("--bpe", type=Path, default=BPE_PATH, help="путь к bpe.json")
    args = parser.parse_args()
    bpe_path: Path = cast(Path, args.bpe)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    manual_seed = cast(Callable[[int], torch.Generator], torch.manual_seed)
    _ = manual_seed(SEED)
    words = load_words()
    train_end = int(len(words) * TRAIN_FRACTION)
    train_words = words[:train_end]
    ranks, _ = load_bpe(bpe_path)
    token_to_id, vocabulary, tokenized_words = build_vocabulary(words, ranks)
    train_ids = encode_words(train_words, tokenized_words, token_to_id)
    model = TinyDecoder(len(vocabulary)).to(DEVICE)
    n_params = sum(parameter.numel() for parameter in model.parameters())
    print(f"device={DEVICE}, vocab={len(vocabulary)}, params={n_params:,}")
    print(f"train_tokens={len(train_ids):,}")


if __name__ == "__main__":
    main()
