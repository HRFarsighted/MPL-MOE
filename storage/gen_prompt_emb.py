import torch
import torch.nn as nn
from transformers import GPT2Tokenizer, GPT2Model

import torch
import torch.nn as nn
from transformers import GPT2Tokenizer, GPT2Model

class GenPromptEmb(nn.Module):
    def __init__(
        self,
        data_path='FRED',
        model_name='/home/hour/hr/Hour/TimeMachine-main/TimeCMA/Embeddings/gpt2',
        device='cuda:0',
        input_len=96,
        d_model=768,
        layer=12,
        divide='train'
    ):
        super(GenPromptEmb, self).__init__()
        self.data_path = data_path
        self.device = device
        self.input_len = input_len
        self.model_name = model_name
        self.d_model = d_model
        self.layer = layer
        self.len = self.input_len - 1
        self.tokenizer = GPT2Tokenizer.from_pretrained('/home/hour/hr/Hour/TimeMachine-main/TimeCMA/Embeddings/gpt2')
        self.model = GPT2Model.from_pretrained('/home/hour/hr/Hour/TimeMachine-main/TimeCMA/Embeddings/gpt2').to(self.device)
        #self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        #self.model = GPT2Model.from_pretrained(model_name).to(self.device)

    def _prepare_prompt(self, input_template, in_data, in_data_mark, i, j,
                        fft_low, fft_high, smooth_score, edge_score):

        values = in_data[i, :, j].flatten().tolist()
        values_str = ", ".join([str(float(value)) for value in values])

        trends = torch.sum(torch.diff(in_data[i, :, j].flatten()))
        trends_str = f"{trends.item():.4f}"


        if self.data_path in ['FRED', 'ILI']:
            start_date = f"{int(in_data_mark[i, 0, 2]):02d}/{int(in_data_mark[i, 0, 1]):02d}/{int(in_data_mark[i, 0, 0]):04d}"
            end_date = f"{int(in_data_mark[i, self.len, 2]):02d}/{int(in_data_mark[i, self.len, 1]):02d}/{int(in_data_mark[i, self.len, 0]):04d}"
        elif self.data_path in ['ETTh1', 'ETTh2', 'ECL']:
            start_date = f"{int(in_data_mark[i, 0, 2]):02d}/{int(in_data_mark[i, 0, 1]):02d}/{int(in_data_mark[i, 0, 0]):04d} {int(in_data_mark[i, 0, 4]):02d}:00"
            end_date = f"{int(in_data_mark[i, self.len, 2]):02d}/{int(in_data_mark[i, self.len, 1]):02d}/{int(in_data_mark[i, self.len, 0]):04d} {int(in_data_mark[i, self.len, 4]):02d}:00"
        else:  # ETTm1, ETTm2, Weather
            start_date = f"{int(in_data_mark[i, 0, 2]):02d}/{int(in_data_mark[i, 0, 1]):02d}/{int(in_data_mark[i, 0, 0]):04d} {int(in_data_mark[i, 0, 4]):02d}:{int(in_data_mark[i, 0, 5]):02d}"
            end_date = f"{int(in_data_mark[i, self.len, 2]):02d}/{int(in_data_mark[i, self.len, 1]):02d}/{int(in_data_mark[i, self.len, 0]):04d} {int(in_data_mark[i, self.len, 4]):02d}:{int(in_data_mark[i, self.len, 5]):02d}"


        low_mag = float(torch.norm(fft_low[i, :, j]))
        high_mag = float(torch.norm(fft_high[i, :, j]))
        low_str = f"{low_mag:.4f}"
        high_str = f"{high_mag:.4f}"

        smooth_str = f"{smooth_score:.4f}"
        edge_str = f"{edge_score:.4f}"

        in_prompt = input_template.replace("value1, ..., valuen", values_str)
        in_prompt = in_prompt.replace("Trends", trends_str)
        in_prompt = in_prompt.replace("LowMag", low_str).replace("HighMag", high_str)
        in_prompt = in_prompt.replace("SmoothScore", smooth_str).replace("EdgeScore", edge_str)
        in_prompt = in_prompt.replace("[t1]", start_date).replace("[t2]", end_date)

        tokenized_prompt = self.tokenizer.encode(in_prompt, return_tensors="pt", truncation=True, max_length=1024).to(self.device)
        return tokenized_prompt

    def forward(self, tokenized_prompt):
        with torch.no_grad():
            prompt_embeddings = self.model(tokenized_prompt).last_hidden_state
        return prompt_embeddings

    def generate_embeddings(self, in_data, in_data_mark):
        input_templates = {
            'FRED': "From [t1] to [t2], the values were value1, ..., valuen every month, the total trend value was Trends. In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore.",
            'ILI': "From [t1] to [t2], the values were value1, ..., valuen every week, the total trend value was Trends. In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore.",
            'ETTh1': "From [t1] to [t2], the values were value1, ..., valuen every hour, the total trend value was Trends. In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore.",
            'ETTh2': "From [t1] to [t2], the values were value1, ..., valuen every hour, the total trend value was Trends. In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore.",
            'ECL': "From [t1] to [t2], the values were value1, ..., valuen every hour, the total trend value was Trends. In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore.",
            'ETTm1': "From [t1] to [t2], the values were value1, ..., valuen every 15 minutes, the total trend value was Trends. In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore.",
            'ETTm2': "From [t1] to [t2], the values were value1, ..., valuen every 15 minutes, the total trend value was Trends. In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore.",
            'Weather': "From [t1] to [t2], the values were value1, ..., valuen every 10 minutes. the total trend value was Trends. In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore."
        }

        input_template = input_templates.get(self.data_path, input_templates['FRED'])

        tokenized_prompts = []
        max_token_count = 0

        fft_all = torch.fft.fft(in_data, dim=1)   # [B, T, C]
        half_len = in_data.shape[1] // 2
        fft_low = fft_all[:, :half_len, :]  
        fft_high = fft_all[:, half_len:, :] 

        for i in range(len(in_data)):
            for j in range(in_data.shape[2]):
                series = in_data[i, :, j]
                diff2 = torch.diff(series, n=2)
                smooth_score = diff2.abs().mean().item()
                edge_score = diff2.abs().std().item()

                tokenized_prompt = self._prepare_prompt(
                    input_template, in_data, in_data_mark, i, j,
                    fft_low, fft_high, smooth_score, edge_score
                ).to(self.device)

                max_token_count = max(max_token_count, tokenized_prompt.shape[1])
                tokenized_prompts.append((i, tokenized_prompt.to(self.device), j))

        in_prompt_emb = torch.zeros((len(in_data), max_token_count, self.d_model, in_data.shape[2]),
                                    dtype=torch.float32, device=self.device)

        for i, tokenized_prompt, j in tokenized_prompts:
            prompt_embeddings = self.forward(tokenized_prompt)
            padding_length = max_token_count - tokenized_prompt.shape[1]
            if padding_length > 0:
                last_token_embedding = prompt_embeddings[:, -1, :].unsqueeze(1)
                padding = last_token_embedding.repeat(1, padding_length, 1)
                prompt_embeddings_padded = torch.cat([prompt_embeddings, padding], dim=1)
            else:
                prompt_embeddings_padded = prompt_embeddings

            in_prompt_emb[i, :max_token_count, :, j] = prompt_embeddings_padded

        last_token_emb = in_prompt_emb[:, max_token_count - 1:max_token_count, :, :]
        return last_token_emb.squeeze()