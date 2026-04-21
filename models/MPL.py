import torch.nn as nn
from einops import rearrange
from layers.StandardNorm import Normalize
from layers.Cross_Modal_Align import CrossModal
import torch
import torch.nn.functional as F


class FrequencyDecomposer(nn.Module):
    def __init__(self, energy_ratio=0.9):
        super().__init__()
        self.energy_ratio = energy_ratio

    def batch_fft_energy(self, x):
     
        B, T, D = x.shape

        x_freq = torch.fft.fft(x, dim=1)
        power = torch.abs(x_freq) ** 2   


        sorted_vals, sorted_idx = torch.sort(power, dim=1, descending=True)   # [B, T, D]
        total_energy = power.sum(dim=1, keepdim=True)                         # [B, 1, D]


        cum_energy = torch.cumsum(sorted_vals, dim=1) / (total_energy + 1e-8)  # [B, T, D]

   
        cutoff_mask = cum_energy < self.energy_ratio
        keep_num = cutoff_mask.sum(dim=1) + 1   

 
        mask = torch.zeros_like(power, dtype=torch.bool)  # [B, T, D]
        arange_idx = torch.arange(T, device=x.device).view(1, T, 1).expand(B, T, D)  # [B, T, D]
        keep_num_exp = keep_num.unsqueeze(1)  # [B, 1, D]
        mask.scatter_(1, sorted_idx, arange_idx < keep_num_exp)

  
        x_freq_main = x_freq * mask

  
        time_main = torch.fft.ifft(x_freq_main, dim=1).real
        time_residual = x - time_main
        return time_main, time_residual



class SparseMoE(nn.Module):
    def __init__(self, input_dim, num_experts=4, top_k=2, device="cuda:0"):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gating = nn.Linear(input_dim, num_experts).to(device)

    def forward(self, expert_inputs):
        adjusted = [exp.permute(0, 2, 1) for exp in expert_inputs]   # [B,N,C]
        combined = torch.stack(adjusted, dim=1)  # [B,E,N,C]
        B, E, N, C = combined.shape

        expert_feat = combined.mean(dim=2)  # [B,E,C]

        gate_input = expert_feat.reshape(B * E, C)   # [B*E, C]
        gate_logits = self.gating(gate_input)        # [B*E, E]

        gate_logits = gate_logits.view(B, E, E)      # [B,E,E]
        gate_scores = gate_logits[:, torch.arange(E), torch.arange(E)]  # [B,E]
        gate_scores = F.softmax(gate_scores, dim=-1)  # [B,E]

        topk_val, topk_idx = torch.topk(gate_scores, self.top_k, dim=-1)
        mask = torch.zeros_like(gate_scores).scatter_(1, topk_idx, 1.0)
        sparse_scores = gate_scores * mask
        sparse_scores = sparse_scores / (sparse_scores.sum(dim=-1, keepdim=True) + 1e-9)  # [B,E]

        sparse_scores = sparse_scores.view(B, E, 1, 1)  # [B,E,1,1]
        out = (combined * sparse_scores).sum(dim=1)     # [B,N,C]
        out = out.permute(0, 2, 1)  # [B,C,N]

        load = gate_scores.mean(dim=0)  # [E]
        balance_loss = -(load * torch.log(load + 1e-9)).sum()

        return out, balance_loss

class SecondOrderDiff(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):

        B, C, T = x.shape
       
        x_padded = F.pad(x, (1, 1), mode='replicate')  # [B, C, D+2]

        kernel = torch.tensor([1, -2, 1], dtype=torch.float32, device=x.device).view(1, 1, 3)
        kernel = kernel.repeat(C, 1, 1)  # [C, 1, 3]

        diff2 = F.conv1d(x_padded, kernel, padding=0, groups=C)  # [B, C, D]

        return diff2  # [B, C, D]

class Dual(nn.Module):
    def __init__(self, device="cuda:0", channel=32, num_nodes=7, seq_len=96, pred_len=96,
                 dropout_n=0.1, d_llm=768, e_layer=1, d_layer=1, d_ff=32, head=8,
                 energy_ratio=0.9, num_experts=4, top_k=3):
        super().__init__()

        self.device = device
        self.channel = channel
        self.num_nodes = num_nodes
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.dropout_n = dropout_n
        self.d_llm = d_llm
        self.e_layer = e_layer
        self.d_layer = d_layer
        self.d_ff = d_ff
        self.head = head
        self.num_experts = num_experts
        self.top_k = top_k
        self.energy_ratio = energy_ratio

        self.normalize_layers = Normalize(self.num_nodes, affine=False).to(self.device)
        self.length_to_feature0 = nn.Linear(self.seq_len, self.channel).to(self.device)
        self.length_to_feature1 = nn.Linear(self.seq_len, self.channel).to(self.device)
        self.length_to_feature2 = nn.Linear(self.seq_len, self.channel).to(self.device)
        self.length_to_feature3 = nn.Linear(self.seq_len, self.channel).to(self.device)
        # Prompt encoder
        self.prompt_encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_llm, nhead=self.head, batch_first=True,
            norm_first=True, dropout=self.dropout_n).to(self.device)
        self.prompt_encoder = nn.TransformerEncoder(self.prompt_encoder_layer, num_layers=self.e_layer).to(self.device)

        # Cross-modal
        self.cross = CrossModal(d_model=self.num_nodes, n_heads=1, d_ff=self.d_ff,
                                norm='LayerNorm', attn_dropout=self.dropout_n,
                                dropout=self.dropout_n, pre_norm=True, activation="gelu",
                                res_attention=True, n_layers=1, store_attn=False).to(self.device)

        # Decoder
        self.decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.channel, nhead=self.head, batch_first=True,
            norm_first=True, dropout=self.dropout_n).to(self.device)
        self.decoder = nn.TransformerDecoder(self.decoder_layer, num_layers=self.d_layer).to(self.device)

        self.c_to_length = nn.Linear(self.channel, self.pred_len, bias=True).to(self.device)

        self.FFTdecomposer = FrequencyDecomposer(energy_ratio=energy_ratio)
        
        self.diff_second = SecondOrderDiff()

        self.moe = SparseMoE(input_dim=self.channel,  num_experts=self.num_experts, top_k=self.top_k, device=self.device)
    
    def param_num(self):
            return sum([param.nelement() for param in self.parameters()])

    def count_trainable_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, input_data, input_data_mark, embeddings):
        input_data = input_data.float()
        embeddings = embeddings.float()

        # RevIN
        input_data = self.normalize_layers(input_data, 'norm') # [B, L, N]

        low_freq, high_freq = self.FFTdecomposer.batch_fft_energy(input_data)  # [B, L, N]
        
        diff_second = self.diff_second(input_data.permute(0,2,1)).permute(0,2,1) # [B, L, N]
        #print("low_freq:", low_freq.shape, "high_freq:", high_freq.shape)

        # shape: [B, L, N] → [B, N, E] --> # [B, E, N]
        input_data = self.length_to_feature0(input_data.permute(0, 2, 1)).permute(0, 2, 1)
        low_freq = self.length_to_feature1(low_freq.permute(0, 2, 1)).permute(0, 2, 1)
        high_freq = self.length_to_feature2(high_freq.permute(0, 2, 1)).permute(0, 2, 1)
        diff_second = self.length_to_feature3(diff_second.permute(0, 2, 1)).permute(0, 2, 1)
        #print("inputdata after length_to_feature:", input_data.shape)
        #print("low_freq after length_to_feature:", low_freq.shape, "high_freq after length_to_feature:", high_freq.shape)
        # embeddings: [B, E, N]
        embeddings = embeddings.float() # [B, E, N, 1] 32, 768, 21, 1
        #print("embeddings before prompt encoder:", embeddings.shape)
        embeddings = embeddings.squeeze(-1) # [B, E, N]
        #print("embeddings after squeeze:", embeddings.shape)
        embeddings = embeddings.permute(0,2,1) # [B, N, E]
        embeddings = self.prompt_encoder(embeddings) # [B, N, E]
        embeddings = embeddings.permute(0,2,1) # [B, E, N]
        #print("embeddings after permute:", embeddings.shape)

        # Cross-modal experts
        expert_ts = self.cross(input_data, embeddings, embeddings) + input_data
        expert_low = self.cross(low_freq, embeddings, embeddings) + low_freq
        expert_high = self.cross(high_freq, embeddings, embeddings) + high_freq
        expert_diff = self.cross(diff_second, embeddings, embeddings) + diff_second

        fused, balance_loss = self.moe([expert_ts, expert_low, expert_high, expert_diff])
        fused = fused.permute(0, 2, 1) #+ input_data.permute(0,2,1) # [B, N, C]

        # Decoder
        dec_out = self.decoder(fused, fused)
        dec_out = self.c_to_length(dec_out)  # [B, N, L]
        dec_out = dec_out.permute(0, 2, 1)   # [B, L, N]

        # RevIN 
        dec_out = self.normalize_layers(dec_out, 'denorm')

        return dec_out, balance_loss
