"""Работа 1 заочного отделения. Задание: part-time/assignments/01/README.md.

Запуск: python pt01/run.py, для CI python pt01/run.py --fast.
Артефакты bigram.json и bpe.json пишутся в pt01/artifacts/.
"""

import argparse
import json
import math
import re
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from http.client import HTTPResponse
from itertools import pairwise, product
from pathlib import Path
from typing import Final, Self, TypedDict, cast
from urllib.request import urlopen

import numpy as np
from numpy.typing import NDArray

HERE: Final = Path(__file__).resolve().parent
ARTIFACTS: Final = HERE / "artifacts"
CORPUS: Final = HERE / "corpus.txt"
CORPUS_URL: Final = (
    "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/"
    "master/books_before/WarAndPeace.txt"
)
WORD_RE: Final = re.compile(r"[а-я]+(?:-[а-я]+)*")
UNKNOWN: Final = "<unk>"
END_OF_WORD: Final = "</w>"

TRAIN_FRACTION: Final = 0.9
TOP_WORDS_COUNT: Final = 20
LIKELIHOOD_WORD_COUNT: Final = 12
LIKELIHOOD_ALPHA: Final = 0.01
SMOOTHING_ALPHAS: Final = (1.0, 0.1, 0.01)
DEFAULT_ALPHA: Final = 1.0
GENERATION_LENGTH: Final = 30
GENERATION_START_WORDS: Final = ("князь", "она")
TEMPERATURES: Final = (0.5, 1.0, 2.0)
DEFAULT_TEMPERATURE: Final = 1.0
RANDOM_SEED: Final = 42
BIGRAM_SIZE: Final = 2

FULL_BPE_MERGES: Final = 1500
FAST_BPE_MERGES: Final = 200
BPE_MIN_WORD_FREQUENCY: Final = 5
BPE_EXAMPLE_WORDS: Final = ("наполеон", "сказала", "неудовольствие")


class LikelihoodResult(TypedDict):
    sentence: str
    shuffled: str
    alpha: float
    logprob_sentence: float
    logprob_shuffled: float
    unseen_pairs_in_sentence: int


class GenerationResult(TypedDict):
    temperature: float
    start: str
    text: str


class BigramArtifact(TypedDict):
    corpus: str
    words: int
    train_words: int
    val_words: int
    vocab_size: int
    top20: list[tuple[str, int]]
    perplexity: dict[str, float]
    likelihood: LikelihoodResult
    generation: list[GenerationResult]


class BpeStats(TypedDict):
    chars: int
    words: int
    tokens_bpe: int
    tokens_per_word: float
    compression_vs_chars: float


class BpeArtifact(TypedDict):
    num_merges: int
    vocab_size: int
    merges: list[tuple[str, str]]
    stats: BpeStats
    examples: dict[str, list[str]]


def normalize_text(text: str) -> str:
    return text.lower().replace("\u0451", "е")


def tokenize(text: str) -> list[str]:
    return WORD_RE.findall(normalize_text(text))


def load_corpus() -> list[str]:
    if not CORPUS.exists():
        with cast(HTTPResponse, urlopen(CORPUS_URL)) as response:
            _ = CORPUS.write_bytes(response.read())
    return tokenize(CORPUS.read_text(encoding="utf-8"))


class BigramLanguageModel:
    def __init__(self, alpha: float = DEFAULT_ALPHA) -> None:
        if alpha < 0:
            raise ValueError("alpha должна быть неотрицательной")
        self.alpha: float = float(alpha)
        self.unigram_counts: Counter[str] = Counter()
        self.context_counts: Counter[str] = Counter()
        self.bigram_counts: Counter[tuple[str, str]] = Counter()
        self.vocab: set[str] = {UNKNOWN}
        self.vocab_size: int = len(self.vocab)
        self.successors: dict[str, dict[str, int]] = {}

    def fit(self, words: Sequence[str]) -> Self:
        self.unigram_counts = Counter(words)
        # Последнее слово не является контекстом для следующего слова.
        self.context_counts = Counter(words[:-1])
        self.bigram_counts = Counter(pairwise(words))
        self.vocab = set(self.unigram_counts) | {UNKNOWN}
        self.vocab_size = len(self.vocab)
        self.successors = {}
        for (left, right), count in self.bigram_counts.items():
            self.successors.setdefault(left, {})[right] = count
        return self

    def _known(self, word: str) -> str:
        return word if word in self.vocab else UNKNOWN

    def prob(self, left: str, right: str) -> float:
        left = self._known(left)
        right = self._known(right)
        numerator: float = self.bigram_counts.get((left, right), 0) + self.alpha
        denominator: float = (
            self.context_counts.get(left, 0) + self.alpha * self.vocab_size
        )
        return numerator / denominator if denominator else 0.0

    def _generation_distribution(
        self, current: str, temperature: float
    ) -> tuple[list[str], NDArray[np.float64]]:
        # У последнего слова корпуса нет исходящей пары, нужен запасной вариант.
        following: Mapping[str, int] = (
            self.successors.get(current) or self.unigram_counts
        )
        candidates: list[str] = list(following)
        counts: NDArray[np.float64] = np.asarray(
            [following[word] for word in candidates], dtype=np.float64
        )
        probabilities: NDArray[np.float64] = cast(
            NDArray[np.float64], counts / counts.sum()
        )
        probabilities = cast(
            NDArray[np.float64], np.power(probabilities, 1.0 / temperature)
        )
        probabilities = cast(NDArray[np.float64], probabilities / probabilities.sum())
        return candidates, probabilities

    def generate(
        self,
        start: str,
        length: int = GENERATION_LENGTH,
        temperature: float = DEFAULT_TEMPERATURE,
        seed: int | None = None,
    ) -> str:
        if length < 1:
            raise ValueError("length должна быть положительной")
        if temperature <= 0:
            raise ValueError("temperature должна быть положительной")
        start = self._known(start)
        if start not in self.successors:
            raise ValueError(f"Для стартового слова нет контекста: {start}")
        rng: np.random.Generator = np.random.default_rng(seed)
        result: list[str] = [start]
        current: str = start
        for _ in range(length - 1):
            candidates, probabilities = self._generation_distribution(
                current, temperature
            )
            current = cast(str, rng.choice(candidates, p=probabilities))
            result.append(current)
        return " ".join(result)

    def logprob(self, words: Iterable[str]) -> float:
        tokens: list[str] = list(words)
        if len(tokens) < BIGRAM_SIZE:
            raise ValueError("Для logprob нужны хотя бы два слова")
        result: float = 0.0
        for left, right in pairwise(tokens):
            probability: float = self.prob(left, right)
            if probability == 0.0:
                return float("-inf")
            result += math.log(probability)
        return result


def perplexity(model: BigramLanguageModel, words: Sequence[str]) -> float:
    predictions: int = len(words) - 1
    value: float = model.logprob(words)
    if math.isinf(value):
        return float("inf")
    return math.exp(-value / predictions)


def build_bigram_artifact(words: Sequence[str]) -> BigramArtifact:
    train_end: int = int(len(words) * TRAIN_FRACTION)
    word_counts: Counter[str] = Counter(words)
    train_words: list[str] = list(words[:train_end])
    val_words: list[str] = list(words[train_end:])
    models: dict[float, BigramLanguageModel] = {
        alpha: BigramLanguageModel(alpha).fit(train_words) for alpha in SMOOTHING_ALPHAS
    }
    perplexities: dict[str, float] = {
        format(alpha, "g"): perplexity(models[alpha], val_words)
        for alpha in SMOOTHING_ALPHAS
    }

    likelihood_model: BigramLanguageModel = models[LIKELIHOOD_ALPHA]
    sentence_words: list[str] = val_words[:LIKELIHOOD_WORD_COUNT]
    shuffled_words: list[str] = sentence_words.copy()
    np.random.default_rng(RANDOM_SEED).shuffle(shuffled_words)
    logprob_sentence: float = likelihood_model.logprob(sentence_words)
    logprob_shuffled: float = likelihood_model.logprob(shuffled_words)
    if logprob_sentence <= logprob_shuffled:
        raise RuntimeError(
            "Связное предложение должно быть правдоподобнее перемешанного"
        )

    generation_model: BigramLanguageModel = models[DEFAULT_ALPHA]
    generation: list[GenerationResult] = []
    for index, (temperature, start) in enumerate(
        product(TEMPERATURES, GENERATION_START_WORDS)
    ):
        generation.append(
            {
                "temperature": temperature,
                "start": start,
                "text": generation_model.generate(
                    start,
                    temperature=temperature,
                    seed=RANDOM_SEED + index,
                ),
            }
        )

    likelihood: LikelihoodResult = {
        "sentence": " ".join(sentence_words),
        "shuffled": " ".join(shuffled_words),
        "alpha": LIKELIHOOD_ALPHA,
        "logprob_sentence": logprob_sentence,
        "logprob_shuffled": logprob_shuffled,
        "unseen_pairs_in_sentence": sum(
            pair not in likelihood_model.bigram_counts
            for pair in pairwise(sentence_words)
        ),
    }
    return {
        "corpus": CORPUS_URL,
        "words": len(words),
        "train_words": len(train_words),
        "val_words": len(val_words),
        "vocab_size": len(generation_model.unigram_counts),
        "top20": word_counts.most_common(TOP_WORDS_COUNT),
        "perplexity": perplexities,
        "likelihood": likelihood,
        "generation": generation,
    }


def merge_symbols(symbols: tuple[str, ...], pair: tuple[str, str]) -> tuple[str, ...]:
    merged: list[str] = []
    index: int = 0
    while index < len(symbols):
        if index + 1 < len(symbols) and (symbols[index], symbols[index + 1]) == pair:
            merged.append(symbols[index] + symbols[index + 1])
            index += 2
        else:
            merged.append(symbols[index])
            index += 1
    return tuple(merged)


def train_bpe(word_counts: Counter[str], num_merges: int) -> list[tuple[str, str]]:
    word_symbols: dict[tuple[str, ...], int] = {
        (*word, END_OF_WORD): count
        for word, count in word_counts.items()
        if count >= BPE_MIN_WORD_FREQUENCY
    }
    merges: list[tuple[str, str]] = []
    for _ in range(num_merges):
        pair_counts: Counter[tuple[str, str]] = Counter()
        for symbols, frequency in word_symbols.items():
            for pair in pairwise(symbols):
                pair_counts[pair] += frequency
        if not pair_counts:
            raise RuntimeError("Новые пары закончились до завершения BPE")
        best_pair: tuple[str, str] = max(
            pair_counts, key=lambda pair: pair_counts[pair]
        )
        merges.append(best_pair)
        word_symbols = {
            merge_symbols(symbols, best_pair): frequency
            for symbols, frequency in word_symbols.items()
        }
    return merges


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
        # Ранг задает порядок обучения, поэтому сначала применяется меньший ранг.
        _, merge_index = min(ranked_pairs)
        symbols = (
            symbols[:merge_index]
            + [symbols[merge_index] + symbols[merge_index + 1]]
            + symbols[merge_index + 2 :]
        )
    return symbols


def build_bpe_artifact(words: Sequence[str], num_merges: int) -> BpeArtifact:
    word_counts: Counter[str] = Counter(words)
    merges: list[tuple[str, str]] = train_bpe(word_counts, num_merges)
    ranks: dict[tuple[str, str], int] = {pair: rank for rank, pair in enumerate(merges)}
    tokenized_words: dict[str, list[str]] = {
        word: apply_merges(word, ranks) for word in word_counts
    }
    chars: int = sum(len(word) * count for word, count in word_counts.items())
    tokens_bpe: int = sum(
        len(tokenized_words[word]) * count for word, count in word_counts.items()
    )
    initial_symbols: set[str] = {END_OF_WORD}
    for word in word_counts:
        initial_symbols.update(word)

    stats: BpeStats = {
        "chars": chars,
        "words": len(words),
        "tokens_bpe": tokens_bpe,
        "tokens_per_word": tokens_bpe / len(words),
        "compression_vs_chars": chars / tokens_bpe,
    }
    examples: dict[str, list[str]] = {
        word: tokenized_words[word] for word in BPE_EXAMPLE_WORDS
    }
    return {
        "num_merges": len(merges),
        "vocab_size": len(initial_symbols) + len(merges),
        "merges": merges,
        "stats": stats,
        "examples": examples,
    }


def write_json(path: Path, payload: object) -> None:
    _ = path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    _ = parser.add_argument("--fast", action="store_true", help="быстрый режим для CI")
    args = parser.parse_args()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    started: float = time.perf_counter()
    words: list[str] = load_corpus()
    bigram: BigramArtifact = build_bigram_artifact(words)
    write_json(ARTIFACTS / "bigram.json", bigram)

    use_fast: bool = cast(bool, args.fast)
    num_merges: int = FAST_BPE_MERGES if use_fast else FULL_BPE_MERGES
    bpe: BpeArtifact = build_bpe_artifact(words, num_merges)
    write_json(ARTIFACTS / "bpe.json", bpe)

    elapsed: float = time.perf_counter() - started
    print(f"Слов в корпусе: {len(words):,}")
    print(f"Слияний BPE: {bpe['num_merges']}")
    print(f"Токенов BPE на слово: {bpe['stats']['tokens_per_word']:.3f}")
    print(f"Время выполнения: {elapsed:.2f} с")


if __name__ == "__main__":
    main()
