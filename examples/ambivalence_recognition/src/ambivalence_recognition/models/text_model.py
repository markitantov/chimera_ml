import logging
from pathlib import Path
import warnings

import torch

from ambivalence_recognition.inference.utils import SAMPLE_RATE, cached_hf_model, require_file


def transcribe(samples, device: str) -> str:
    from transformers import WhisperFeatureExtractor, pipeline

    class MaskedWhisperFeatures(WhisperFeatureExtractor):
        def __call__(self, *args, **kwargs):
            kwargs["return_attention_mask"] = True
            return super().__call__(*args, **kwargs)

    files = (
        "config.json", "model.safetensors", "generation_config.json",
        "preprocessor_config.json", "tokenizer_config.json", "tokenizer.json",
        "vocab.json", "merges.txt", "normalizer.json", "added_tokens.json", "special_tokens_map.json",
    )
    model_dir = cached_hf_model(
        "openai/whisper-large-v3", "06f233fe06e710322aca913c1bc4249a0d71fce1", files,
    )
    asr = pipeline(
        "automatic-speech-recognition", model=str(model_dir), device=torch.device(device),
        feature_extractor=MaskedWhisperFeatures.from_pretrained(model_dir, local_files_only=True),
        chunk_length_s=30, model_kwargs={"use_safetensors": True, "local_files_only": True},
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


def text_features(text: str, weights: Path, device: str):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_dir = weights / "roberta_bah"
    require_file(model_dir / "model.safetensors")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True, use_safetensors=True,
    ).to(device).eval()
    tokens = tokenizer(text, truncation=True, padding="max_length", max_length=128, return_tensors="pt")
    inputs = {key: tokens[key].to(device) for key in ("input_ids", "attention_mask")}
    outputs = model(**inputs, output_hidden_states=True)
    length = int(inputs["attention_mask"].sum())
    return outputs.hidden_states[-1][:, :length].float(), outputs.logits.float()
