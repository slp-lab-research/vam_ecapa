import os
import random
import math
import warnings
import torch
import argparse
import numpy as np
import torch.nn as nn
import torch.optim as opt
import soundfile as sf
import librosa
import torchaudio
import torch.nn.functional as F
import sys

from transformers import WavLMModel
from ecapa import ECAPA_TDNN, AttentiveStatsPool
from utils import *


# TVAMSP module (Sec. 3.2): Transformer layer -> Vector Archive Mapping -> Attentive Statistics Pooling
# G : number of archives, archive_len (l2) : number of vectors per archive
class CodebookAttention(nn.Module):
    def __init__(self, hidden_dim = 768, G = 4, T = 1, archive_len = 149,
                 use_transformer = True, transformer_residual = True, use_vam = True, use_asp = True,
                 num_heads = 8, ffn_dim = 2048, dropout = 0.1, asp_channels = 128,
                 use_position_codebook = False):
        super().__init__()
        self.G = G # num of archives
        self.hidden_dim = hidden_dim
        self.T = T
        self.use_vam = use_vam
        self.transformer_residual = transformer_residual

        self.sequence_lengths = {
            1: 49, # 1s
            2: 99, # 2s
            3: 149 # 3s
        }

        # (3.2.1) Transformer layer : f -> O1
        self.transformer = nn.TransformerEncoderLayer(
            d_model = hidden_dim,
            nhead = num_heads,
            dim_feedforward = ffn_dim,
            dropout = dropout,
            batch_first = True
        ) if use_transformer else None

        # (3.2.2) Vector Archive Mapping : O1 -> O2
        self.mapping_temp = nn.Parameter(torch.tensor(1.0))

        self.key_proj = nn.Linear(hidden_dim, hidden_dim)
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)
        self.value_proj = nn.Linear(hidden_dim, hidden_dim)

        # Library L : [G, l2, D]
        self.archive = nn.Parameter(torch.randn(G, archive_len, hidden_dim) * 0.02)

        self.layer_norm = nn.LayerNorm(hidden_dim)

        # (3.2.3) Attentive Statistics Pooling : O2 -> O3 = O2 + s
        if use_asp:
            self.asp = AttentiveStatsPool(hidden_dim, attention_channels = asp_channels, global_context_att = False)
            self.asp_proj = nn.Linear(hidden_dim * 2, hidden_dim) # W_p
        else:
            self.asp = None

        # (not in the paper) frame-aligned codebook used by the earlier version of this model.
        # It ties the model to a fixed number of input frames, so it is off by default.
        if use_position_codebook:
            self.codebook_temp = nn.Parameter(torch.tensor(1.0))
            self.T_codebook = nn.Parameter(torch.randn(G, self.sequence_lengths[T], hidden_dim) * 0.02)
        else:
            self.T_codebook = None

    def select_best_codebook(self, features, codebook):
        
        
        B = features.size(0)
        
        # Normalize features and codebook
        norm_features = F.normalize(features, p = 2, dim = -1) # [B, V, D]
        norm_codebook = F.normalize(codebook, p = 2, dim = -1) # [B, V, D]
        
    
        similarities = []
        for g in range(self.G):
            # codebook[g] : [seq_len, D]
            # norm_features : [B, seq_len, D]
            sim = torch.matmul(norm_features, norm_codebook[g].transpose(0, 1)) # [B, seq_len, V]
            sim = sim.mean(dim = [1, 2]) 
            similarities.append(sim)
            
        attention_scores = torch.stack(similarities, dim = 1) # [B, G]
        attention_scores = attention_scores / self.temperature # scailing
        
        # Gumbel softmax -> codebook choose
        gumbel_temp = 0.2 # Gumbel softmax temperature
        soft_selections = F.gumbel_softmax(attention_scores, tau = gumbel_temp, hard = True) # [B, G]
        
        # declare codebook
        selected_codebooks = codebook # [G, V, D]
        selected_codebooks = selected_codebooks.unsqueeze(0).expand(B, -1, -1, -1) # [B, G, V, 768] ([B, G, V, D])
        
        # dimension adjust
        soft_selections = soft_selections.unsqueeze(-1).unsqueeze(-1) # [B, G] -> [B, G, 1, 1]

        selected_codebook = torch.mul(selected_codebooks, soft_selections).sum(dim = 1) # [B, V, D]
        
        return selected_codebook
        
#     # original codebook_attention's forward method  
#     def forward(self, features, T):
#         # features : [B, V, hidden_dim]
#         B = features.size(0)
        
#         # choose the codebook with T s
#         if T == 1:
#             codebook_idx = 0
#             mapping_idx = 0
#         elif T == 2:
#             codebook_idx = 1
#             mapping_idx = 1
        
#         # print("Original features size:", features.size()) # debugging
#         # Choose the codebook with best similar T feature
#         T_codebook = self.select_best_codebook(features, self.T_codebooks[codebook_idx])
#         # print("T_codebook size:", T_codebook.size()) # debugging
        

#         three_sec_mapping = self.three_sec_mappings[mapping_idx] # [G, 149, D]
        
#         three_sec_mapping = three_sec_mapping.unsqueeze(0) # [1, G, 149, D]
#         three_sec_mapping = three_sec_mapping.expand(T_codebook.size(0), -1, -1, -1) # [B, G, 149, D]
        
        
#         norm_T = F.normalize(T_codebook, p = 2, dim = -1)
#         norm_three = F.normalize(three_sec_mapping, p = 2, dim = -1)
        
#         # print("norm_T size: ", norm_T.size())
#         # print("norm_three size: ", norm_three.size()) 
        
#         norm_three_t = norm_three.transpose(-2, -1) # [B, G, D, 149]
        
#         similarity = torch.matmul(norm_T.unsqueeze(1), norm_three_t) # [B, G, V, 149]
#         attention_weights = F.softmax(similarity / self.temperature, dim = -1)
        
#         three_sec_repr = torch.matmul(attention_weights, norm_three).mean(dim = 1) # [B, V, D]
        
#         # print("final three_sec_repr size: ", three_sec_repr.size()) 
        
#         return three_sec_repr

#  # forward ver1.
#     def forward(self, features, T):
#         B = features.size(0)
    

#         if T == 1:
#             codebook_idx = 0
#             mapping_idx = 0
#         elif T == 2:
#             codebook_idx = 1
#             mapping_idx = 1
            
#         T_codebook = self.T_codebooks[codebook_idx]  # [G, V, D]
        
#         # feature and T_codebook scailing
#         features = features * 10
#         T_codebook = T_codebook * 10
        
#         # Feature normalize & calculate attention score
#         norm_features = F.normalize(features, p = 2, dim = -1)  # [B, V, D]
#         norm_codebook = F.normalize(T_codebook, p = 2, dim = -1)  # [G, V, D]
    
#         # Compute attention scores
#         attention_scores = torch.einsum('bvd,gvd->bg', norm_features, norm_codebook)  # [B, G]
#         attention_weights = F.softmax(attention_scores * F.softplus(self.temperature), dim = -1) # [B, G]
        
#         # Select codebook vectors
#         selected_codebook = torch.einsum('bg,gvd->bvd', attention_weights, T_codebook)  # [B, V, D]
#         selected_codebook = selected_codebook + features # residual connection
        
#         # 3s mapping and attention
#         three_sec_mapping = self.three_sec_mappings[mapping_idx] * 10 # [G, 149, D]
#         norm_mapping = F.normalize(three_sec_mapping, p = 2, dim = -1)  # [G, 149, D]
    
#         # Compute mapping attention
#         mapping_scores = torch.einsum('bvd,gld->bvl', selected_codebook, norm_mapping)  # [B, V, 149]
#         mapping_weights = F.softmax(mapping_scores * F.softplus(self.temperature), dim = -1)
    
#         # Final representation
#         three_sec_repr = torch.einsum('bvl,gld->bvd', mapping_weights, three_sec_mapping)  # [B, V, D]
    
#         if self.training:
#             print("Attention stats:")
#             print("attention_weights mean:", attention_weights.mean().item())
#             print("attention_weights std:", attention_weights.std().item())
#             print("mapping_weights mean:", mapping_weights.mean().item())
#             print("mapping_weights std:", mapping_weights.std().item())
        
#         return three_sec_repr

    def position_codebook_attention(self, features):
        # (not in the paper) each frame attends over the G codebook vectors at its own position
        features = self.layer_norm(features) # [B, V, D]
        queries = self.query_proj(features) # [B, V, D]
        keys = self.key_proj(self.T_codebook).permute(1, 0, 2) # [V, G, D]
        values = self.value_proj(self.T_codebook).permute(1, 0, 2) # [V, G, D]

        attention_logits = torch.einsum('bvd,vgd->bvg', queries, keys) # [B, V, G]
        attention_logits = attention_logits / (self.hidden_dim ** 0.5)
        attention_logits = attention_logits * 5.0

        attention_weights = F.softmax(attention_logits * torch.tanh(self.codebook_temp), dim = -1)
        attention_weights = F.dropout(attention_weights, p = 0.1, training = self.training)

        selected_codebook = torch.einsum('bvg,vgd->bvd', attention_weights, values)
        return selected_codebook + features # residual connection

    def vector_archive_mapping(self, o1):
        # Query from the layer-normalised input, Keys / Values from the learnable Library
        queries = self.query_proj(self.layer_norm(o1)) # [B, l1, D]
        keys = self.key_proj(self.archive).sum(dim = 0) # Eq. (1) K_agg : [l2, D]
        values = self.value_proj(self.archive).sum(dim = 0) # Eq. (1) V_agg : [l2, D]

        # Eq. (2), (3) : A = Q K_agg^T, softmax(A / tau) with a learnable temperature
        mapping_logits = torch.matmul(queries, keys.transpose(0, 1)) # [B, l1, l2]
        mapping_logits = mapping_logits / (self.hidden_dim ** 0.5)
        mapping_logits = mapping_logits * 10.0
        mapping_weights = F.softmax(mapping_logits * F.softplus(self.mapping_temp * 5.0), dim = -1)
        mapping_weights = F.dropout(mapping_weights, p = 0.1, training = self.training)

        # Eq. (4) : O2 = A_hat V_agg + O1
        return torch.matmul(mapping_weights, values) + o1

    def forward(self, features, T = None):
        # features : [B, l1, D], any number of frames l1 (T is kept only for backward compatibility)

        # (3.2.1) Transformer layer with residual connection : f -> O1
        o1 = features
        if self.transformer is not None:
            transformed = self.transformer(features)
            o1 = transformed + features if self.transformer_residual else transformed

        if self.T_codebook is not None:
            o1 = self.position_codebook_attention(o1)

        # (3.2.2) Vector Archive Mapping : O1 -> O2
        o2 = self.vector_archive_mapping(o1) if self.use_vam else o1

        # (3.2.3) Attentive statistics : s = W_p [mu ; sigma], O3 = O2 + s (broadcast over time)
        o3 = o2
        if self.asp is not None:
            stats = self.asp(o2.transpose(1, 2)) # Eq. (5), (6) : [B, 2D]
            summary = self.asp_proj(stats) # [B, D]
            o3 = o2 + summary.unsqueeze(1)

        return o3


# G : num of archives
class WavLMWithCodebook(nn.Module):
    def __init__(self, layer_weighting, G = 4, T = 1, **tvamsp_kwargs): ### backbone 제거
        super().__init__()

        # self.wavlm = backbone
        self.layer_weighting = layer_weighting
        self.hidden_dim = 768
        self.T = T

        # TVAMSP module
        self.codebook_attention = CodebookAttention(
            hidden_dim = self.hidden_dim,
            G = G,
            T = T,
            **tvamsp_kwargs
        )

        # layer optimization
        self.layer_norm = nn.LayerNorm(self.hidden_dim)

    def forward(self, features):
        features = self.layer_norm(features)
        three_sec_repr = self.codebook_attention(features, self.T)

        return three_sec_repr


class ConvLayer(nn.Module):
    def __init__(self, in_channels = 768, out_channels = 768):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size = 3, stride = 1, padding = 1),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Conv1d(out_channels, out_channels, kernel_size = 3, stride = 1, padding = 1),
            nn.BatchNorm1d(out_channels),
            nn.ReLU()
        )

    def forward(self, x):
        return self.conv(x)


class codebook_ECAPA(nn.Module):
    def __init__(self, layer_weighting, G = 4, feat_dim = 768, channels = 512, emb_dim = 192,
                global_context_att = True, T = 1, use_conv = False, **tvamsp_kwargs):
        super().__init__()

        # self.backbone = backbone
        self.T = T

        self.wavlm_codebook = WavLMWithCodebook(
            layer_weighting = layer_weighting,
            G = G,
            T = T,
            **tvamsp_kwargs
        )

        # (not in the paper) conv block used by the earlier version of this model, off by default
        self.conv_layer = ConvLayer(in_channels = feat_dim, out_channels = feat_dim) if use_conv else None

        self.ecapa_tdnn = ECAPA_TDNN(
            feat_dim = feat_dim,
            channels = channels,
            emb_dim = emb_dim,
            global_context_att = global_context_att
        )


    def forward(self, features):

        # TVAMSP output O3 : [B, l1, D]
        three_sec_repr = self.wavlm_codebook(features)

        # reshape [B, l1, D] -> [B, D, l1]
        three_sec_repr = three_sec_repr * 5
        three_sec_repr = three_sec_repr.transpose(1, 2)

        if self.conv_layer is not None:
            three_sec_repr = self.conv_layer(three_sec_repr)

        embedding = self.ecapa_tdnn(three_sec_repr)

        # embedding scaling, normalization
        embedding = embedding * 5
        embedding = F.normalize(embedding, p = 2, dim = 1)

        return embedding
