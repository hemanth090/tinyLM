"""From-scratch byte-level BPE tokenizer.

- Base vocabulary: the 256 raw byte values (so any UTF-8 text is encodable).
- Training: repeatedly merge the most frequent adjacent pair of tokens, using a
  word-frequency table + max-heap so 8,192 merges on a ~900k-char book finish
  in seconds instead of hours.
- Encoding: GPT-2-style pretokenization, then apply learned merges by rank.
"""

from __future__ import annotations

import heapq
import re
from collections import Counter
from dataclasses import dataclass, field

# GPT-2-style splitter: words, numbers, punctuation, whitespace runs.
# Every character of the input belongs to exactly one fragment, so
# decode(encode(text)) == text holds for all valid UTF-8.
PRETOKENIZER_PATTERN = (
    r"""'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d+| ?_+| ?[^\s\w]+|\s+(?!\S)|\s+"""
)


@dataclass
class ByteLevelBPE:
    vocab_size: int = 8192
    merges: list[tuple[int, int]] = field(default_factory=list)
    pretokenizer: str = "gpt2"

    _pattern: re.Pattern = field(init=False, repr=False, compare=False)
    _ranks: dict[tuple[int, int], int] = field(init=False, repr=False, compare=False)
    _id_to_bytes: list[bytes] = field(init=False, repr=False, compare=False)
    _encode_cache: dict[str, tuple[int, ...]] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._pattern = re.compile(PRETOKENIZER_PATTERN)
        self._ranks = {pair: i for i, pair in enumerate(self.merges)}
        self._encode_cache = {}
        self._rebuild_id_table()

    def _rebuild_id_table(self) -> None:
        table: list[bytes] = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            table.append(table[a] + table[b])
        self._id_to_bytes = table

    @property
    def num_merges(self) -> int:
        return self.vocab_size - 256

    # ------------------------------------------------------------------ train
    @classmethod
    def train(
        cls,
        text: str,
        vocab_size: int = 8192,
        pretokenizer: str = "gpt2",
        verbose: bool = True,
    ) -> "ByteLevelBPE":
        if vocab_size < 256:
            raise ValueError("vocab_size must be >= 256")
        target_merges = vocab_size - 256
        pattern = re.compile(PRETOKENIZER_PATTERN)

        # Word-frequency table: every unique pretoken fragment -> how often it occurs.
        freq: Counter[str] = Counter(pattern.findall(text))
        words: list[tuple[int, ...]] = []
        weights: list[int] = []
        for piece, count in freq.items():
            words.append(tuple(piece.encode("utf-8")))
            weights.append(count)

        pair_counts: dict[tuple[int, int], int] = {}
        pair_words: dict[tuple[int, int], set[int]] = {}
        for idx, w in enumerate(words):
            wt = weights[idx]
            for pair, n in Counter(zip(w, w[1:])).items():
                pair_counts[pair] = pair_counts.get(pair, 0) + n * wt
                pair_words.setdefault(pair, set()).add(idx)

        heap: list[tuple[int, int, int]] = [(-c, a, b) for (a, b), c in pair_counts.items()]
        heapq.heapify(heap)

        merges: list[tuple[int, int]] = []
        while len(merges) < target_merges:
            # Pop the best pair that is still current (lazy deletion).
            best = None
            while heap:
                neg_c, a, b = heapq.heappop(heap)
                if pair_counts.get((a, b), 0) == -neg_c and -neg_c > 0:
                    best = (a, b, -neg_c)
                    break
            if best is None:
                break
            a, b, count = best
            new_id = 256 + len(merges)
            merges.append((a, b))

            affected = list(pair_words.get((a, b), ()))
            for idx in affected:
                w = words[idx]
                wt = weights[idx]
                old_pairs = Counter(zip(w, w[1:]))
                # replace non-overlapping (a, b) with new_id
                new_w: list[int] = []
                i = 0
                n = len(w)
                while i < n:
                    if i + 1 < n and w[i] == a and w[i + 1] == b:
                        new_w.append(new_id)
                        i += 2
                    else:
                        new_w.append(w[i])
                        i += 1
                new_tuple = tuple(new_w)
                words[idx] = new_tuple
                new_pairs = Counter(zip(new_tuple, new_tuple[1:]))

                for pair in set(old_pairs) | set(new_pairs):
                    before = pair_counts.get(pair, 0)
                    after = before
                    if pair in old_pairs:
                        after -= old_pairs[pair] * wt
                        s = pair_words.get(pair)
                        if s is not None:
                            s.discard(idx)
                    if pair in new_pairs:
                        after += new_pairs[pair] * wt
                        pair_words.setdefault(pair, set()).add(idx)
                    if after > 0:
                        pair_counts[pair] = after
                        heapq.heappush(heap, (-after, pair[0], pair[1]))
                    else:
                        pair_counts.pop(pair, None)
                        pair_words.pop(pair, None)

            if verbose and (len(merges) % 1000 == 0 or len(merges) == target_merges):
                print(
                    f"  bpe: {len(merges)}/{target_merges} merges "
                    f"(last pair count={count})"
                )

        actual_vocab = 256 + len(merges)
        tok = cls(vocab_size=actual_vocab, merges=merges, pretokenizer=pretokenizer)
        if verbose:
            print(f"  bpe: trained vocab={actual_vocab} ({len(merges)} merges)")
        return tok

    # ----------------------------------------------------------------- decode
    def decode(self, ids: list[int] | tuple[int, ...]) -> str:
        data = b"".join(self._id_to_bytes[i] for i in ids)
        return data.decode("utf-8", errors="replace")

    def token_bytes(self, ids: list[int]) -> bytes:
        return b"".join(self._id_to_bytes[i] for i in ids)

    # ----------------------------------------------------------------- encode
    def _encode_piece(self, piece: str) -> list[int]:
        ids = list(piece.encode("utf-8"))
        if len(ids) < 2:
            return ids
        ranks = self._ranks
        while len(ids) >= 2:
            best_rank = None
            best_pos = -1
            for i in range(len(ids) - 1):
                r = ranks.get((ids[i], ids[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pos = i
            if best_pos < 0:
                break
            a, b = ids[best_pos], ids[best_pos + 1]
            new_id = 256 + best_rank
            ids[best_pos : best_pos + 2] = [new_id]
        return ids

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        cache = self._encode_cache
        for piece in self._pattern.findall(text):
            ids = cache.get(piece)
            if ids is None:
                ids = tuple(self._encode_piece(piece))
                cache[piece] = ids
            out.extend(ids)
        return out

    def encode_iter(self, text: str):
        """Yield token ids one at a time (low memory for big files)."""
        cache = self._encode_cache
        for piece in self._pattern.findall(text):
            ids = cache.get(piece)
            if ids is None:
                ids = tuple(self._encode_piece(piece))
                cache[piece] = ids
            yield from ids
