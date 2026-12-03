"""Byte-level BPE tokenizer trained from scratch for RAPPORT v2.

No pretrained vocabulary is ever loaded. The tokenizer is trained on the
corpus text with ``tokenizers`` (a tokenizer library, not a model), saved as
``tokenizer.json``, and shipped next to the checkpoint. The model config's
``vocab_size`` is read back from this artifact.

Special tokens (atomic, added before BPE merges):

``[PAD] [UNK] [CLS] [SEP] [GOAL] [STATE] [OPT] [DEC]`` plus one
``<task:{family}>`` token per family. ``[DEC]`` is the decision slot placed
after each candidate option; ``[CLS]`` carries the global (confidence) state.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable

from .config import FAMILIES

PAD_TOKEN = "[PAD]"
UNK_TOKEN = "[UNK]"
CLS_TOKEN = "[CLS]"
SEP_TOKEN = "[SEP]"
MASK_TOKEN = "[MASK]"
GOAL_TOKEN = "[GOAL]"
STATE_TOKEN = "[STATE]"
OPT_TOKEN = "[OPT]"
DEC_TOKEN = "[DEC]"

BASE_SPECIALS: tuple[str, ...] = (
    PAD_TOKEN,
    UNK_TOKEN,
    CLS_TOKEN,
    SEP_TOKEN,
    MASK_TOKEN,
    GOAL_TOKEN,
    STATE_TOKEN,
    OPT_TOKEN,
    DEC_TOKEN,
)
TASK_TOKENS: tuple[str, ...] = tuple(f"<task:{family}>" for family in FAMILIES)
SPECIAL_TOKENS: tuple[str, ...] = (*BASE_SPECIALS, *TASK_TOKENS)

DEFAULT_VOCAB_SIZE = 16_384


class V2Tokenizer:
    """Thin, validated wrapper around a trained ``tokenizers.Tokenizer``."""

    def __init__(self, tokenizer) -> None:  # noqa: ANN001 - external type
        self._tok = tokenizer
        # Content-only encoding: same BPE model/decoder, but without the added
        # special tokens. Text containing "[DEC]" or "[OPT]" is then encoded as
        # ordinary characters and can never forge the structure.
        from tokenizers import Tokenizer

        self._plain = Tokenizer(tokenizer.model)
        self._plain.pre_tokenizer = tokenizer.pre_tokenizer
        self._plain.decoder = tokenizer.decoder
        self._special_ids = {name: tokenizer.token_to_id(name) for name in SPECIAL_TOKENS}
        missing = [name for name, value in self._special_ids.items() if value is None]
        if missing:
            raise ValueError(f"tokenizer is missing special tokens: {missing}")
        if tokenizer.token_to_id(PAD_TOKEN) != 0:
            raise ValueError("tokenizer must assign [PAD] id 0")
        # ``pretrain_mlm`` masks content with ``ids >= len(SPECIAL_TOKENS)`` and
        # relies on padding being 0. If a tokenizer ever put specials after the
        # byte alphabet, [SEP]/[DEC] would silently become maskable targets.
        special_ids = sorted(int(value) for value in self._special_ids.values())
        if special_ids != list(range(len(SPECIAL_TOKENS))):
            raise ValueError(
                "special tokens must occupy contiguous ids 0..N-1; got "
                f"{special_ids[:5]}...{special_ids[-3:]}"
            )

    # -- ids -----------------------------------------------------------------

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    def id_of(self, token: str) -> int:
        value = self._special_ids.get(token)
        if value is None:
            value = self._tok.token_to_id(token)
        if value is None:
            raise KeyError(f"unknown token {token!r}")
        return int(value)

    @property
    def pad_id(self) -> int:
        return self.id_of(PAD_TOKEN)

    @property
    def cls_id(self) -> int:
        return self.id_of(CLS_TOKEN)

    @property
    def sep_id(self) -> int:
        return self.id_of(SEP_TOKEN)

    @property
    def goal_id(self) -> int:
        return self.id_of(GOAL_TOKEN)

    @property
    def state_id(self) -> int:
        return self.id_of(STATE_TOKEN)

    @property
    def opt_id(self) -> int:
        return self.id_of(OPT_TOKEN)

    @property
    def dec_id(self) -> int:
        return self.id_of(DEC_TOKEN)

    def task_id(self, family: str) -> int:
        if family not in FAMILIES:
            raise KeyError(f"unknown family {family!r}")
        return self.id_of(f"<task:{family}>")

    # -- text ----------------------------------------------------------------

    def encode(self, text: str) -> list[int]:
        """Raw encode: special tokens in ``text`` are matched atomically.

        Use this only for trusted structural strings (tests, marker assembly).
        User-provided content must go through :meth:`encode_text`.
        """
        if not isinstance(text, str):
            raise TypeError(f"text must be a str, got {type(text).__name__}")
        return list(self._tok.encode(text, add_special_tokens=False).ids)

    def encode_text(self, text: str) -> list[int]:
        """Encode untrusted content without special-token matching.

        This is the only method the data/inference paths use for goal, state and
        option text. A literal ``[DEC]`` in user input becomes ordinary tokens,
        so it cannot forge an option boundary or a decision slot.
        """
        if not isinstance(text, str):
            raise TypeError(f"text must be a str, got {type(text).__name__}")
        return list(self._plain.encode(text, add_special_tokens=False).ids)

    def decode(self, ids: Iterable[int]) -> str:
        return self._tok.decode([int(i) for i in ids], skip_special_tokens=False)

    # -- persistence ---------------------------------------------------------

    def save(self, directory: str | os.PathLike[str]) -> Path:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        out = path / "tokenizer.json"
        self._tok.save(str(out))
        meta = {
            "vocab_size": self.vocab_size,
            "specials": list(SPECIAL_TOKENS),
            "families": list(FAMILIES),
        }
        (path / "tokenizer_meta.json").write_text(json.dumps(meta, indent=2))
        return out

    @classmethod
    def load(cls, directory: str | os.PathLike[str]) -> "V2Tokenizer":
        from tokenizers import Tokenizer

        path = Path(directory) / "tokenizer.json"
        if not path.is_file():
            raise FileNotFoundError(f"no tokenizer.json in {directory}")
        return cls(Tokenizer.from_file(str(path)))


def train_tokenizer(
    texts: Iterable[str],
    out_dir: str | os.PathLike[str],
    vocab_size: int = DEFAULT_VOCAB_SIZE,
) -> V2Tokenizer:
    """Train a byte-level BPE tokenizer from scratch and persist it."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    if vocab_size < len(SPECIAL_TOKENS) + 256:
        raise ValueError(
            f"vocab_size={vocab_size} is too small for byte-level BPE plus "
            f"{len(SPECIAL_TOKENS)} special tokens"
        )
    tokenizer = Tokenizer(models.BPE(unk_token=None))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=list(SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
        min_frequency=2,
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    wrapped = V2Tokenizer(tokenizer)
    wrapped.save(out_dir)
    return wrapped
