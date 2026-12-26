from pathlib import Path

from tinylm.tokenizer import ByteLevelBPE, load_tokenizer, save_tokenizer

SAMPLE = (
    "AIA Engineering Limited Annual Report 2024-25. "
    "The Company is engaged in manufacturing of high chrome grinding media. "
    "Revenue from operations grew 12% to ₹ 4,28,744 Lakhs; don't stop!\n"
)


def test_train_roundtrip_small():
    tok = ByteLevelBPE.train(SAMPLE * 20, vocab_size=300, verbose=False)
    assert tok.vocab_size == 300
    ids = tok.encode(SAMPLE)
    assert tok.decode(ids) == SAMPLE


def test_save_load_roundtrip(tmp_path):
    tok = ByteLevelBPE.train(SAMPLE * 20, vocab_size=300, verbose=False)
    p = tmp_path / "tokenizer.json"
    save_tokenizer(tok, p)
    tok2 = load_tokenizer(p)
    assert tok2.vocab_size == tok.vocab_size
    assert tok2.merges == tok.merges
    assert tok2.encode(SAMPLE) == tok.encode(SAMPLE)
    assert tok2.decode(tok2.encode(SAMPLE)) == SAMPLE


def test_all_bytes_roundtrip():
    text = "".join(chr(i) for i in range(32, 127)) + "\n₹–—’“”\t"
    tok = ByteLevelBPE.train(text * 5, vocab_size=280, verbose=False)
    ids = tok.encode(text)
    assert tok.decode(ids) == text


def test_corpus_tokenizer_roundtrip():
    tok_path = Path("models/tinylm-30m/tokenizer.json")
    corpus = Path("data/processed/corpus.md")
    if not tok_path.exists() or not corpus.exists():
        return
    tok = load_tokenizer(tok_path)
    assert tok.vocab_size == 8192
    text = corpus.read_text(encoding="utf-8")
    ids = tok.encode(text)
    assert max(ids) < 8192
    assert tok.decode(ids) == text
