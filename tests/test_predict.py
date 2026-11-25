"""Tests for methods/lfm/predict.py: loading the model (with a LoRA adapter) and turning replies into prediction lines."""
import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from text2sql.methods.lfm import MODEL_NAME
from text2sql.methods.lfm.predict import generate, load_model, to_prediction
from text2sql.methods.lfm.train import LORA

RAPTORS = ["Player", "No.", "Nationality", "Position", "Years in Toronto", "School/Club Team"]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """A 2-layer LFM2 (one conv block, one attention block) saved with the real tokenizer, plus two LoRA adapters
    for it with our LORA settings: "fresh" (B starts at zero, as in training) and "trained" (random B)."""
    try:
        config = AutoConfig.from_pretrained(MODEL_NAME)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    except OSError:
        pytest.skip("LFM2.5 config not downloaded")
    config.update({"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2, "num_attention_heads": 4,
                   "num_key_value_heads": 2, "layer_types": ["conv", "full_attention"]})
    root = tmp_path_factory.mktemp("tiny")
    torch.manual_seed(0)
    AutoModelForCausalLM.from_config(config).save_pretrained(root / "base")
    tokenizer.save_pretrained(root / "base")
    for name, init in (("fresh", True), ("trained", False)):
        base = AutoModelForCausalLM.from_pretrained(root / "base")
        get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", init_lora_weights=init, **LORA)).save_pretrained(root / name)
    return root


def _logits(model, tokenizer):
    """The model's next-token scores for a fixed input, on the CPU in float32 so two runs can be compared."""
    inputs = tokenizer("SELECT", return_tensors="pt").to(model.device)
    with torch.no_grad():
        return model(**inputs).logits.float().cpu()


class TestLoadModel:
    """load_model(name, adapter=None) -> (model, tokenizer); an adapter's LoRA weights are merged into the model."""

    def test_adapter_changes_the_outputs(self, tiny):
        """a trained adapter must reach the model, or every fine-tuned score would really be the base model's."""

        base = _logits(*load_model(tiny / "base"))
        tuned = _logits(*load_model(tiny / "base", adapter=tiny / "trained"))
        assert not torch.allclose(base, tuned)

    def test_untrained_adapter_changes_nothing(self, tiny):
        """B starts at zero, so a fresh adapter is exactly the base model: W + B·A = W."""

        base = _logits(*load_model(tiny / "base"))
        fresh = _logits(*load_model(tiny / "base", adapter=tiny / "fresh"))
        assert torch.equal(base, fresh)

    def test_adapter_is_merged_into_the_weights(self, tiny):
        """once merged, no LoRA layers remain, so generation runs at the base model's speed."""

        model, _ = load_model(tiny / "base", adapter=tiny / "trained")
        assert not any("lora_" in name for name, _ in model.named_parameters())


QUESTIONS = [[{"role": "user", "content": "How many points did the Ferrari driver score?"}],
             [{"role": "user", "content": "Which team won?"}]]


def _library_generate(model, tokenizer, conversations, num_beams=1):
    """The library's own single best reply per conversation (greedy, or beam search's top answer), as a reference."""
    texts = [tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in conversations]
    inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=6, do_sample=False, num_beams=num_beams)
    return tokenizer.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


class TestGenerate:
    """generate(model, tokenizer, conversations, num_beams=1) -> per conversation, its replies best first."""

    def test_greedy_is_unchanged(self, tiny):
        """num_beams=1 gives one reply per question, the library's plain greedy reply, so earlier runs stay valid."""

        model, tokenizer = load_model(tiny / "base")
        candidates = generate(model, tokenizer, QUESTIONS, max_new_tokens=6)
        assert [len(replies) for replies in candidates] == [1, 1]
        assert [replies[0] for replies in candidates] == _library_generate(model, tokenizer, QUESTIONS)

    def test_beam_returns_num_beams_replies_per_question(self, tiny):
        """beam search keeps every finished candidate, not just the best, so a rule can choose among them later."""

        model, tokenizer = load_model(tiny / "base")
        candidates = generate(model, tokenizer, QUESTIONS, max_new_tokens=6, num_beams=3)
        assert [len(replies) for replies in candidates] == [3, 3]

    def test_first_beam_reply_is_beam_searchs_best(self, tiny):
        """each question's first reply is beam search's top answer, so the candidates are best first and in order."""

        model, tokenizer = load_model(tiny / "base")
        candidates = generate(model, tokenizer, QUESTIONS, max_new_tokens=6, num_beams=3)
        assert [replies[0] for replies in candidates] == _library_generate(model, tokenizer, QUESTIONS, num_beams=3)


class TestToPrediction:
    """to_prediction(reply, header) -> {"query": {sel, agg, conds}} or {"error": reason}; never raises."""

    def test_valid_sql_becomes_a_query(self):
        """a parseable reply, even wrapped in a code fence, becomes the line the official scorer reads."""

        reply = """```sql\nSELECT "Position" FROM table WHERE "School/Club Team" = 'Butler CC (KS)';\n```"""
        line = to_prediction(reply, RAPTORS)
        assert line == {"query": {"sel": 3, "agg": 0, "conds": [[5, 0, "Butler CC (KS)"]]}}

    @pytest.mark.parametrize("reply", [
        pytest.param("I don't know.", id="no SQL"),
        pytest.param('SELECT "Points" FROM table', id="unknown column"),
        pytest.param('SELECT "Player" FROM table ORDER BY "No." DESC LIMIT 1', id="SQL WikiSQL can't express"),
    ])
    def test_unparseable_reply_becomes_an_error(self, reply):
        """the run keeps going; the scorer counts the line as wrong and the reason is kept for error analysis."""

        line = to_prediction(reply, RAPTORS)
        assert set(line) == {"error"} and line["error"]
