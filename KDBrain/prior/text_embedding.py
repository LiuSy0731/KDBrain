
import torch
from transformers import BertTokenizer, BertModel

class TextEmbeddingGenerator:
    def __init__(self, device):
        self.device = device
        local_model_path = "./pretrained_models/BioMedBERT"

        self.tokenizer = BertTokenizer.from_pretrained(local_model_path)
        self.bert_model = BertModel.from_pretrained(local_model_path).to(device)
        self.bert_model.eval()

    def get_embeddings(self, text_list):
        inputs = self.tokenizer(text_list, return_tensors="pt", padding=True, truncation=True, max_length=64).to(
            self.device)
        with torch.no_grad():
            outputs = self.bert_model(**inputs)
        return outputs.last_hidden_state[:, 0, :]
