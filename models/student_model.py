import torch
import torch.nn as nn
import torch.nn.functional as F

class StudentModel(nn.Module):
    """
    CNN-LSTM Student Model for NQ-MBO-EXEC-V1.
    Designed for low-latency CPU inference (<100ms).
    
    Architecture:
    - Input: (Batch, Seq_Len, Features) ~ (B, 60, 50)
    - Encoder: 1D CNNs to extract local temporal patterns from bar data.
    - Temporal: LSTM to capture sequence dependencies over 1 minute.
    - Bottleneck: Low-rank projection for efficiency.
    - Heads: Multi-task outputs matching Teacher (Quantiles, Stop Run, Direction).
    """
    def __init__(self, input_dim=50, seq_len=60, d_model=64, num_quantiles=10):
        super(StudentModel, self).__init__()
        
        self.input_dim = input_dim
        self.seq_len = seq_len
        
        # --- 1. Feature Extractor (CNN) ---
        # Conv1: Capture immediate 3-step patterns (e.g., 3-bar reversals)
        self.conv1 = nn.Conv1d(in_channels=input_dim, out_channels=32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(32)
        
        # Conv2: Capture slightly broader patterns
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(64)
        
        # --- 2. Temporal Backbone (LSTM) ---
        # Input to LSTM is (Batch, Seq, Features)
        self.lstm = nn.LSTM(input_size=64, hidden_size=d_model, batch_first=True)
        
        # --- 3. Bottleneck ---
        self.bottleneck = nn.Linear(d_model, 32)
        self.dropout = nn.Dropout(0.2)
        
        # --- 4. Heads (Matching Teacher) ---
        
        # Head 1: Forward Return Quantiles (Cross-Entropy)
        # Predicts which quantile bin (0-9) the return falls into
        self.head_quantiles = nn.Sequential(
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, num_quantiles)
        )
        
        # Head 2: Stop Run Probability (BCE)
        # Predicts probability of a stop run event in next window
        # LOGITS output (for BCEWithLogitsLoss coherence with Teacher)
        self.head_stop_run = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1) # Logit
        )
        
        # Head 3: Direction (3-class classification)
        # Down / Range / Up
        self.head_direction = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 3)
        )
        
    def forward(self, x):
        """
        x: (Batch, Seq_Len, Input_Dim)
        """
        # Permute for CNN: (Batch, Input_Dim, Seq_Len)
        x = x.permute(0, 2, 1)
        
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        
        # Permute back for LSTM: (Batch, Seq_Len, Features)
        x = x.permute(0, 2, 1)
        
        # LSTM
        lstm_out, (hn, cn) = self.lstm(x)
        
        # Take last time step
        last_step = lstm_out[:, -1, :]
        
        # Bottleneck
        embedding = self.dropout(F.relu(self.bottleneck(last_step)))
        
        # Heads
        quantiles_logits = self.head_quantiles(embedding)
        stop_run_logits = self.head_stop_run(embedding)
        direction_logits = self.head_direction(embedding)
        
        return {
            'return_quantiles': quantiles_logits,
            'stop_run_prob': stop_run_logits,
            'direction_logits': direction_logits,
            'embedding': embedding # Useful for analysis
        }

class StudentActionHeadMLP(nn.Module):
    """
    OOT-robust action head for student — mirrors teacher's ActionHeadMLP.

    Uses ONLY base head probability signals (no embedding).
    The embedding/hidden state collapses on OOT data, but the relative
    direction/quantile/stop-run signals remain meaningful.

    Inputs: direction_probs(3) + quantile_probs(10) + stop_run_sig(1) = 14 total.
    """
    def __init__(self, bottleneck_dim=32, n_quantiles=10, n_directions=3):
        super().__init__()
        # Only use base head outputs — NOT the embedding
        input_dim = n_directions + n_quantiles + 1  # 14

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 3),
        )
        nn.init.uniform_(self.mlp[-1].weight, -0.01, 0.01)
        nn.init.zeros_(self.mlp[-1].bias)

        # Noise scale for training augmentation
        self._noise_scale = 0.0

    def forward(self, embedding, dir_logits, quant_logits, stop_run_logits):
        # embedding is IGNORED — only base head signals used for OOT robustness
        dir_probs = F.softmax(dir_logits.detach(), dim=-1)
        quant_probs = F.softmax(quant_logits.detach(), dim=-1)
        sr_sig = torch.sigmoid(stop_run_logits.detach())

        x = torch.cat([dir_probs, quant_probs, sr_sig], dim=-1)

        # Training-time noise on probability signals
        if self.training and self._noise_scale > 0:
            noise = torch.randn_like(x) * self._noise_scale
            x = x + noise

        return self.mlp(x)


class StudentModelLRPT(StudentModel):
    """
    Extended Student with rich action head for LRPT.
    Inherits all base heads. Adds action_logits(3) [long_mkt, short_mkt, no_trade].

    The action head receives explicit base-head signals (direction, quantiles,
    stop-run) plus the bottleneck embedding — matching the teacher's ActionHeadMLP
    pattern so distillation transfers the right signal combination.
    """
    def __init__(self, input_dim=50, seq_len=60, d_model=64, num_quantiles=10):
        super().__init__(input_dim, seq_len, d_model, num_quantiles)

        # Rich action head: sees embedding + direction + quantile + stop-run
        self.head_action = StudentActionHeadMLP(
            bottleneck_dim=32, n_quantiles=num_quantiles, n_directions=3
        )

    def forward(self, x):
        base_out = super().forward(x)
        emb = base_out['embedding']            # (B, 32)
        dir_l = base_out['direction_logits']    # (B, 3)
        quant_l = base_out['return_quantiles']  # (B, 10)
        sr_l = base_out['stop_run_prob']        # (B, 1)

        base_out['action_logits'] = self.head_action(emb, dir_l, quant_l, sr_l)
        return base_out


class StudentModelV3(nn.Module):
    """
    V3 Student Model with 4 output heads for adaptive exits.

    Architecture: Same proven CNN-LSTM backbone, but with:
      - direction_head: 3-class (down/neutral/up) -- same as before
      - mfe_head: regression (predicted MFE magnitude in ticks)
      - hold_bin_head: 5-class (optimal hold duration bucket)
      - quality_head: binary (is this a clean move or choppy?)

    Input: (B, seq_len, input_dim) -- default (B, 60, 49) for V3 features
    """

    def __init__(self, input_dim=49, seq_len=60, d_model=64, n_hold_bins=5):
        super().__init__()

        self.input_dim = input_dim
        self.seq_len = seq_len
        self.d_model = d_model
        self.n_hold_bins = n_hold_bins

        # --- Encoder: CNN for local patterns ---
        self.conv1 = nn.Conv1d(in_channels=input_dim, out_channels=32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(32)

        self.conv2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(64)

        # --- Temporal: LSTM ---
        self.lstm = nn.LSTM(input_size=64, hidden_size=d_model, batch_first=True)

        # --- Bottleneck ---
        self.bottleneck = nn.Linear(d_model, 32)
        self.dropout = nn.Dropout(0.2)

        # --- Head 1: Direction (3-class) ---
        self.head_direction = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 3),
        )

        # --- Head 2: MFE magnitude (regression) ---
        self.head_mfe = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

        # --- Head 3: Hold duration bin (5-class) ---
        self.head_hold_bin = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, n_hold_bins),
        )

        # --- Head 4: Quality (binary) ---
        self.head_quality = nn.Sequential(
            nn.Linear(32, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
        )

    def forward(self, x):
        """
        x: (B, seq_len, input_dim)

        Returns dict with:
            direction_logits: (B, 3)
            mfe_pred: (B, 1)  -- predicted MFE in normalized units
            hold_bin_logits: (B, 5)
            quality_logit: (B, 1)  -- raw logit for BCEWithLogitsLoss
            embedding: (B, 32)  -- bottleneck for analysis
        """
        # CNN: (B, input_dim, seq_len)
        x = x.permute(0, 2, 1)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))

        # LSTM: (B, seq_len, 64)
        x = x.permute(0, 2, 1)
        lstm_out, _ = self.lstm(x)
        last_step = lstm_out[:, -1, :]

        # Bottleneck
        embedding = self.dropout(F.relu(self.bottleneck(last_step)))

        return {
            'direction_logits': self.head_direction(embedding),
            'mfe_pred': self.head_mfe(embedding),
            'hold_bin_logits': self.head_hold_bin(embedding),
            'quality_logit': self.head_quality(embedding),
            'embedding': embedding,
        }


if __name__ == "__main__":
    # Test base model
    model = StudentModel(input_dim=152, seq_len=1)
    x = torch.randn(32, 1, 152)
    out = model(x)
    print("Base StudentModel:")
    for k, v in out.items():
        print(f"  {k}: {v.shape}")

    # Test LRPT model with rich action head
    model_lrpt = StudentModelLRPT(input_dim=152, seq_len=1)
    out_lrpt = model_lrpt(x)
    print("\nStudentModelLRPT (rich action head):")
    for k, v in out_lrpt.items():
        print(f"  {k}: {v.shape}")

    assert 'action_logits' in out_lrpt
    assert out_lrpt['action_logits'].shape == (32, 3)

    # Count params
    n_params = sum(p.numel() for p in model_lrpt.parameters())
    action_params = sum(p.numel() for p in model_lrpt.head_action.parameters())
    print(f"\nTotal params: {n_params:,} ({'<100k PASS' if n_params < 100000 else 'FAIL'})")
    print(f"Action head params: {action_params:,}")
    print("[PASS] StudentModelLRPT rich action head verified")
