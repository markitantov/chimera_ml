import json
import logging
from pathlib import Path
import warnings

import torch

from ambivalence_recognition.inference.utils import SAMPLE_RATE


def transcribe(samples, device: str) -> str:
    from transformers import WhisperFeatureExtractor, pipeline

    class MaskedWhisperFeatures(WhisperFeatureExtractor):
        def __call__(self, *args, **kwargs):
            kwargs["return_attention_mask"] = True
            return super().__call__(*args, **kwargs)

    model_id = "openai/whisper-large-v3"
    revision = "06f233fe06e710322aca913c1bc4249a0d71fce1"
    asr = pipeline(
        "automatic-speech-recognition", model=model_id, revision=revision, device=torch.device(device),
        feature_extractor=MaskedWhisperFeatures.from_pretrained(model_id, revision=revision),
        chunk_length_s=30, model_kwargs={"use_safetensors": True},
    )
    asr.model.config.forced_decoder_ids = None
    asr.generation_config.forced_decoder_ids = None

    # Transformers 4.46's chunked pipeline still uses these deprecated internal APIs.
    logger = logging.getLogger("transformers.models.whisper.modeling_whisper")

    def keep_log(record):
        return not record.getMessage().startswith("Passing a tuple of `past_key_values` is deprecated")

    logger.addFilter(keep_log)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message=r"The input name `inputs` is deprecated\.", category=FutureWarning,
                module=r"transformers\.models\.whisper\.generation_whisper",
            )
            result = asr(
                {"raw": samples, "sampling_rate": SAMPLE_RATE}, generate_kwargs={"task": "transcribe"},
            )
    finally:
        logger.removeFilter(keep_log)
    return result["text"].strip()


def text_features(
    text: str, checkpoint_path: Path, config_path: Path,
    tokenizer_path: Path, tokenizer_config_path: Path, device: str,
):
    from safetensors.torch import load_file
    from transformers import AddedToken, RobertaConfig, RobertaForSequenceClassification, RobertaTokenizerFast

    # The resolver caches individual files; neither their names nor a shared directory are required.
    config = RobertaConfig.from_json_file(config_path)
    tokenizer_config = json.loads(tokenizer_config_path.read_text(encoding="utf-8"))
    if "added_tokens_decoder" in tokenizer_config:
        tokenizer_config["added_tokens_decoder"] = {
            int(index): AddedToken(**token) for index, token in tokenizer_config["added_tokens_decoder"].items()
        }

    tokenizer = RobertaTokenizerFast(tokenizer_file=str(tokenizer_path), **tokenizer_config)
    # Transformers applies the checkpoint's legacy LayerNorm gamma/beta mapping.
    model, loading_info = RobertaForSequenceClassification.from_pretrained(
        None, config=config, state_dict=load_file(str(checkpoint_path)), output_loading_info=True,
    )
    if any(loading_info.values()):
        raise RuntimeError(f"RoBERTa checkpoint did not load strictly: {loading_info}")

    model = model.to(device).eval()
    tokens = tokenizer(text, truncation=True, padding="max_length", max_length=128, return_tensors="pt")
    inputs = {key: tokens[key].to(device) for key in ("input_ids", "attention_mask")}
    outputs = model(**inputs, output_hidden_states=True)
    length = int(inputs["attention_mask"].sum())
    return outputs.hidden_states[-1][:, :length].float(), outputs.logits.float()
