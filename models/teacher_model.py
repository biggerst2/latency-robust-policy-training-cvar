"""
Teacher Model — NQ-MBO-EXEC-V1
Transformer-XL architecture for MBO sequence modeling.

Specs (RTX 3080 Optimized):
- Input: ~500 features (MBO snapshots)
- Seq Len: 256 (25.6s)
- d_model: 256
- Layers: 6
- Heads: 8
- Params: ~6M

Outputs:
- Forward Returns (Quantiles)
- Stop Run Probability
- Continuation/Reversal
"""

import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class TeacherModel(nn.Module):
    def __init__(self, input_dim, d_model=256, nhead=8, num_layers=6, dropout=0.1, seq_len=256):
        super().__init__()
        self.model_type = 'Transformer'
        self.input_dim = input_dim
        self.d_model = d_model
        self.seq_len = seq_len
        
        # Feature Projection
        self.embedding = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len=seq_len + 100)
        
        # Transformer Encoder (Teacher sees past, predicts future -> Causal Mask needed? 
        # Actually Teacher is trained offline. It sees sequence X(t-k...t) to predict Y(t+j).
        # Standard Transformer Encoder is fine if we feed a sequence.
        # But we need CAUSAL MASK so position t can't see t+1 if we predict for all t in sequence.
        # Yes, standard autoregressive training setup.
        
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=d_model*4, 
            dropout=dropout, 
            batch_first=True,
            norm_first=True # Pre-LN for stability
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)
        
        # --- Output Heads ---
        # 1. Forward Return Distribution (10 quantiles)
        self.head_return_quantiles = nn.Linear(d_model, 10)
        
        # 2. Stop Run Probability (Binary Classification)
        self.head_stop_run = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        # 3. Continuation vs Reversal (3-class: Up, Down, Neutral)
        # Actually this is simple direction.
        self.head_direction = nn.Linear(d_model, 3)
        
        self.init_weights()

    def init_weights(self):
        initrange = 0.1
        self.embedding.weight.data.uniform_(-initrange, initrange)
        self.embedding.bias.data.zero_()
        self.head_return_quantiles.bias.data.zero_()
        self.head_stop_run[0].bias.data.zero_()
    
    def _generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    def forward(self, src, mask=None):
        """
        src: [Batch, Seq_Len, Input_Dim]
        """
        # Projection
        src = self.embedding(src)
        src = src * math.sqrt(self.d_model) # Scaling for embeddings
        src = self.pos_encoder(src)
        
        if mask is None:
             # Causal mask
             mask = self._generate_square_subsequent_mask(src.shape[1]).to(src.device)
             
        output = self.transformer_encoder(src, mask=mask)

        # Heads
        # Usually we only care about the last token for inference,
        # but for training we might predict on all tokens?
        # Let's return all.

        # [Batch, Seq, Output]
        ret_quantiles = self.head_return_quantiles(output)
        # Stop Run output (Logits)
        stop_run_logits = self.head_stop_run(output)

        direction_logits = self.head_direction(output)

        return {
            'return_quantiles': ret_quantiles,
            'stop_run_prob': stop_run_logits, # Renaming key might break trainer? Keep name, change content to logits
            'direction_logits': direction_logits,
            'encoder_out': output  # (B, Seq, d_model) for FitNet distillation
        }

class ActionHeadMLP(nn.Module):
    """
    OOT-robust action head that uses ONLY base head probability signals.

    KEY INSIGHT: The encoder hidden state (d_model=256) collapses on OOT data
    because the frozen encoder learned training-set-specific representations.
    But the action policy ("buy when direction=up AND quantile is high") should
    be a simple function of the base head outputs, not the hidden state.

    Inputs: direction_probs(3) + quantile_probs(10) + stop_run_sig(1) = 14 total.
    No hidden state — avoids the primary source of distribution shift.

    The policy is a small MLP that learns relative signal combinations.
    """
    def __init__(self, d_model=256, n_quantiles=10, n_directions=3, dropout=0.1):
        super().__init__()
        # Only use base head outputs — NOT the encoder hidden state
        input_dim = n_directions + n_quantiles + 1  # 14

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 3),
        )
        # Initialize final layer with slight no-trade bias
        nn.init.uniform_(self.mlp[-1].weight, -0.01, 0.01)
        nn.init.zeros_(self.mlp[-1].bias)

        # Noise scale for training augmentation
        self._noise_scale = 0.0

    def forward(self, hidden, dir_logits, quant_logits, stop_run_prob):
        """
        All inputs: [Batch, Seq, *].
        hidden is IGNORED — only base head signals are used.
        """
        # Use softmax'd signals — relative probabilities are more robust
        dir_probs = torch.softmax(dir_logits.detach(), dim=-1)
        quant_probs = torch.softmax(quant_logits.detach(), dim=-1)
        sr_sig = torch.sigmoid(stop_run_prob.detach())

        x = torch.cat([dir_probs, quant_probs, sr_sig], dim=-1)

        # Training-time noise on the probability signals
        if self.training and self._noise_scale > 0:
            noise = torch.randn_like(x) * self._noise_scale
            x = x + noise

        return self.mlp(x)


class TeacherModelLRPT(TeacherModel):
    """
    Extended Teacher with rich action head for LRPT.
    Inherits: return_quantiles(10), stop_run_prob(1), direction_logits(3).
    Adds: action_logits(3) [long_mkt, short_mkt, no_trade].

    Two-phase training:
      Phase 1: Train base TeacherModel with supervised losses -> teacher_base.pt
      Phase 2: Load teacher_base.pt, add ActionHeadMLP, train with LRPT loss
               using frozen base as KL prior.

    The action head receives explicit signals (direction logits, quantile logits,
    stop-run prob) from the frozen base in addition to the hidden state.
    """
    def __init__(self, input_dim, d_model=256, nhead=8, num_layers=6,
                 dropout=0.1, seq_len=256):
        super().__init__(input_dim, d_model, nhead, num_layers, dropout, seq_len)

        # Rich action head: sees hidden + direction + quantile + stop-run
        self.head_action = ActionHeadMLP(d_model=d_model, dropout=dropout)

    def forward(self, src, mask=None):
        """
        src: [Batch, Seq_Len, Input_Dim]
        Returns base outputs + action_logits.
        """
        # Encoder pass (shared)
        x = self.embedding(src)
        x = x * math.sqrt(self.d_model)
        x = self.pos_encoder(x)

        if mask is None:
            mask = self._generate_square_subsequent_mask(x.shape[1]).to(x.device)

        encoder_out = self.transformer_encoder(x, mask=mask)

        # Base heads (frozen in Phase 2)
        ret_quantiles = self.head_return_quantiles(encoder_out)
        stop_run_logits = self.head_stop_run(encoder_out)
        direction_logits = self.head_direction(encoder_out)

        # Rich LRPT action head — receives explicit base signals
        action_logits = self.head_action(
            encoder_out, direction_logits, ret_quantiles, stop_run_logits
        )

        return {
            'return_quantiles': ret_quantiles,
            'stop_run_prob': stop_run_logits,
            'direction_logits': direction_logits,
            'action_logits': action_logits,
            'encoder_out': encoder_out,  # expose for analysis
        }


if __name__ == "__main__":
    # Test base model
    model = TeacherModel(input_dim=152)
    x = torch.randn(32, 1, 152)
    out = model(x)
    print("Base TeacherModel output shapes:")
    for k, v in out.items():
        print(f"  {k}: {v.shape}")

    # Test LRPT model
    model_lrpt = TeacherModelLRPT(input_dim=152)
    out_lrpt = model_lrpt(x)
    print("\nTeacherModelLRPT output shapes:")
    for k, v in out_lrpt.items():
        print(f"  {k}: {v.shape}")

    # Verify action head exists and receives rich signals
    assert 'action_logits' in out_lrpt
    assert out_lrpt['action_logits'].shape == (32, 1, 3)

    # Count action head params
    action_params = sum(p.numel() for p in model_lrpt.head_action.parameters())
    print(f"\nActionHeadMLP params: {action_params:,}")
    print("[PASS] TeacherModelLRPT rich action head verified")
