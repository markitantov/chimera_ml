import json
from pathlib import Path

import torch
from chimera_ml.core.batch import Batch
from chimera_ml.core.types import ModelOutput
from chimera_ml.models.base import BaseModel


class TextModel(BaseModel):
    def __init__(self, config, checkpoint_path: Path):
        from safetensors.torch import load_file
        from transformers import RobertaForSequenceClassification

        super().__init__()
        model, loading_info = RobertaForSequenceClassification.from_pretrained(
            None,
            config=config,
            state_dict=load_file(str(checkpoint_path)),
            output_loading_info=True,
        )
        if any(loading_info.values()):
            raise RuntimeError(f"RoBERTa checkpoint did not load strictly: {loading_info}")
        
        self.model = model

    def forward(self, batch: Batch) -> ModelOutput:
        input_ids = batch.inputs.get("input_ids")
        attention_mask = batch.inputs.get("attention_mask")
        if input_ids is None or attention_mask is None:
            raise ValueError("TextModel requires 'input_ids' and 'attention_mask' in Batch.inputs.")
        
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        return ModelOutput(preds=outputs.logits, aux={"hidden_states": outputs.hidden_states[-1]})


class TextFeatureExtractor:
    """Tokenize transcripts and run the fine-tuned RoBERTa model."""

    def __init__(
        self,
        checkpoint_path: Path,
        config_path: Path,
        tokenizer_path: Path,
        tokenizer_config_path: Path,
        device: str | torch.device,
    ) -> None:
        from transformers import AddedToken, RobertaConfig, RobertaTokenizerFast

        self.device = torch.device(device)
        config = RobertaConfig.from_json_file(config_path)
        tokenizer_config = json.loads(tokenizer_config_path.read_text(encoding="utf-8"))
        if "added_tokens_decoder" in tokenizer_config:
            tokenizer_config["added_tokens_decoder"] = {
                int(index): AddedToken(**token) for index, token in tokenizer_config["added_tokens_decoder"].items()
            }
        
        self.tokenizer = RobertaTokenizerFast(tokenizer_file=str(tokenizer_path), **tokenizer_config)
        self.model = TextModel(config, checkpoint_path).to(self.device).eval()

    @torch.inference_mode()
    def __call__(self, text: str) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self.tokenizer(text, truncation=True, padding="max_length", max_length=128, return_tensors="pt")
        inputs = {key: tokens[key].to(self.device) for key in ("input_ids", "attention_mask")}
        output = self.model(Batch(inputs=inputs, targets=None))
        length = int(inputs["attention_mask"].sum())
        return output.aux["hidden_states"][:, :length].float().cpu(), output.preds.float().cpu()
