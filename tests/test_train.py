"""Tests for methods/lfm/train.py: turning WikiSQL examples into LFM2.5 fine-tuning data."""
import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM
from trl import SFTConfig

from text2sql.methods.lfm import MODEL_NAME
from text2sql.methods.lfm.prompt import SYSTEM_PROMPTS, build_messages
from text2sql.methods.lfm.train import (LORA, LORA_TARGETS, TRAINING, build_training_example, check_lengths,
                                        latest_checkpoint_step)
from text2sql.sql import to_sql

# Dev table 1-10015132-11, the same question test_prompt.py uses.
RAPTORS = {
    "question": "What position does the player who played for butler cc (ks) play? ",
    "sql": {"sel": 3, "agg": 0, "conds": [[5, 0, "Butler CC (KS)"]]},
    "table_id": "1-10015132-11",
    "table": {"header": ["Player", "No.", "Nationality", "Position", "Years in Toronto", "School/Club Team"],
              "types": ["text", "real", "text", "text", "text", "text"], "rows": []},
}


@pytest.fixture(scope="module")
def tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(MODEL_NAME)
    except OSError:
        pytest.skip("LFM2.5 tokenizer not downloaded")


def _ids(tokenizer, messages, **kwargs):
    """Token ids of a conversation rendered with the model's chat template, the way TRL tokenizes it."""
    return tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True, **kwargs)["input_ids"]


class TestBuildTrainingExample:
    """build_training_example(example, prompt="v2") -> {"prompt": [system, user], "completion": [assistant]}."""

    def test_prompt_is_the_inference_prompt(self):
        """training must show the model exactly what it will see when it is evaluated."""

        result = build_training_example(RAPTORS)
        assert result["prompt"] == build_messages(RAPTORS, prompt="v2")

    def test_completion_is_the_gold_sql(self):
        """the answer it learns is the gold query, written in the same style as the 3-shot answers."""

        result = build_training_example(RAPTORS)
        assert result["completion"] == [{"role": "assistant",
                                          "content": to_sql(RAPTORS["sql"], RAPTORS["table"]["header"])}]

    def test_prompt_version_passes_through(self):
        """a v1 run trains on the v1 instructions, so prompt versions stay comparable after fine-tuning."""

        result = build_training_example(RAPTORS, prompt="v1")
        assert result["prompt"][0]["content"] == SYSTEM_PROMPTS["v1"]

    def test_trl_trains_only_the_answer_and_stop_token(self, tokenizer):
        """TRL masks every token up to where prompt and prompt+completion differ; an exact prefix means it masks
        exactly the prompt, so the trained part is the SQL plus <|im_end|>."""

        result = build_training_example(RAPTORS)
        prompt_ids = _ids(tokenizer, result["prompt"], add_generation_prompt=True)
        full_ids = _ids(tokenizer, result["prompt"] + result["completion"])
        assert full_ids[: len(prompt_ids)] == prompt_ids
        trained = tokenizer.decode(full_ids[len(prompt_ids):])
        assert trained.startswith("SELECT") and "<|im_end|>" in trained


class TestCheckLengths:
    """check_lengths(data, tokenizer, max_length) -> the longest example's token count; raises if any is too long."""

    def test_returns_the_longest_when_all_fit(self, tokenizer):
        """the count is what TRL will see: prompt plus completion through the chat template."""

        data = [build_training_example(RAPTORS)]
        expected = len(_ids(tokenizer, data[0]["prompt"] + data[0]["completion"]))
        assert check_lengths(data, tokenizer, max_length=640) == expected

    def test_refuses_examples_that_would_be_cut(self, tokenizer):
        """TRL cuts long examples from the end, where the SQL is, so training must stop instead."""

        with pytest.raises(ValueError, match="1 of 1"):
            check_lengths([build_training_example(RAPTORS)], tokenizer, max_length=10)


class TestTrainingSettings:
    """LORA and TRAINING: the settings every fine-tuning run uses, checked before a GPU session is spent on them."""

    def test_training_settings_build_a_valid_sft_config(self, tmp_path):
        """a misspelled or removed option (like transformers 5's warmup_ratio) fails here, not on Colab."""

        config = SFTConfig(output_dir=str(tmp_path), **TRAINING)
        assert (config.max_length, config.pad_to_multiple_of, config.packing, config.warmup_steps) == (640, 64, False, 0.03)

    def test_batch_is_eight_with_accumulation_set_explicitly(self):
        """accumulation is written out, not left to a default: Unsloth's trainer fills in 2 when it is unset."""

        assert (TRAINING["per_device_train_batch_size"], TRAINING.get("gradient_accumulation_steps")) == (8, 1)

    def test_lora_settings_build_a_valid_lora_config(self):
        """the adapter settings are ones PEFT accepts: rank 16, scale alpha/r = 1."""

        config = LoraConfig(task_type="CAUSAL_LM", **LORA)
        assert (config.r, config.lora_alpha) == (16, 16)


@pytest.fixture
def lfm_layout():
    """LFM2.5's real layers on PyTorch's meta device: every shape, no weights, so nothing is downloaded or computed."""
    try:
        config = AutoConfig.from_pretrained(MODEL_NAME)
    except OSError:
        pytest.skip("LFM2.5 config not downloaded")
    with torch.device("meta"):
        return AutoModelForCausalLM.from_config(config)


class TestLoraTargets:
    """LORA_TARGETS: which layers get adapters, checked on LFM2.5's real layer layout before a GPU run."""

    def test_default_is_the_list_every_run_so_far_used(self):
        """attention_mlp is today's list, so retraining an existing model reproduces it."""

        assert LORA_TARGETS["attention_mlp"] == ["q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3"]

    def test_conv_targets_reach_every_conv_projection(self, lfm_layout):
        """the regex adds the 10 conv blocks' in_proj and out_proj: 11,108,352 trainable numbers, the proposal's count."""

        model = get_peft_model(lfm_layout, LoraConfig(task_type="CAUSAL_LM",
                                                      **{**LORA, "target_modules": LORA_TARGETS["attention_mlp_conv"]}))
        wrapped = {name.split(".lora_A")[0] for name, _ in model.named_parameters() if ".lora_A" in name}
        assert sum(".conv." in name for name in wrapped) == 20
        assert sum(p.numel() for name, p in model.named_parameters() if "lora_" in name) == 11_108_352


class TestLatestCheckpointStep:
    """latest_checkpoint_step(folder) -> the step of the newest checkpoint-<step> folder, or None if there is none."""

    def test_no_folder_means_a_fresh_run(self, tmp_path):
        """a run that was never cut has no checkpoints folder."""

        assert latest_checkpoint_step(tmp_path / "checkpoints") is None

    def test_empty_folder_means_a_fresh_run(self, tmp_path):
        """a run cut before its first save has nothing to resume from."""

        (tmp_path / "checkpoints").mkdir()
        assert latest_checkpoint_step(tmp_path / "checkpoints") is None

    def test_newest_is_by_step_number_not_by_name(self, tmp_path):
        """checkpoint-1000 is newer than checkpoint-500, although "500" sorts after "1000" as text."""

        for step in (500, 1000):
            (tmp_path / f"checkpoint-{step}").mkdir()
        assert latest_checkpoint_step(tmp_path) == 1000
