import torch
import torch.nn as nn


class TemporalGRUModel(nn.Module):
    """冠军配方组件 2 (权重 30%)：单向因果时序 GRU (Causal Temporal GRU)

    输入张量形状:
      - x_cont:   (Batch, T=55, F_cont)  单只股票在某交易日收盘前 55 个时间桶的特征序列
      - stock_id: (Batch,)               股票编号 (0..199)
    注意【防泄露核心】：必须使用 bidirectional=False（单向 GRU）！
    这样第 t 个时间步的隐藏状态 h_t 只依赖 0..t 的历史盘口，绝不会偷看 t+1..540 的未来价格。
    """

    def __init__(
        self,
        num_cont_features: int,
        num_stocks: int = 200,
        stock_emb_dim: int = 16,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.stock_emb = nn.Embedding(num_stocks, stock_emb_dim)
        in_dim = num_cont_features + stock_emb_dim

        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,  # 严禁双向！防止未来时间步信息泄露
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x_cont: torch.Tensor, stock_id: torch.Tensor) -> torch.Tensor:
        # stock_id: (B,) -> 扩展到 55 个时间步 (B, T, emb_dim)
        B, T, _ = x_cont.shape
        s_emb = self.stock_emb(stock_id).unsqueeze(1).expand(B, T, -1)
        h_in = self.input_proj(torch.cat([x_cont, s_emb], dim=-1))
        h_seq, _ = self.gru(h_in)
        # 残差拼接：兼顾当前时刻瞬时盘口特征 h_in 与时序记忆特征 h_seq
        out = self.head(torch.cat([h_in, h_seq], dim=-1)).squeeze(-1)  # (B, T)
        return out


class CrossStockTransformer(nn.Module):
    """冠军配方组件 3 (权重 20%)：横截面股票注意力网络 (Cross-Stock Transformer)

    输入张量形状:
      - x_cont:    (Batch, S=200, F_cont) 同一时刻 (date_id, seconds_in_bucket) 全市场 200 只股票截面
      - pad_mask:  (Batch, S=200)         True 表示该时刻某股票缺失（需在 Attention 中屏蔽）
    核心直觉：同一时刻 200 只股票是同时观测到的（无未来泄露），通过 Self-Attention 让每只股票
    自动关注同板块龙头股与全市场资金流向，直接拟合相对指数的超额收益关系。
    """

    def __init__(
        self,
        num_cont_features: int,
        num_stocks: int = 200,
        stock_emb_dim: int = 16,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.stock_emb = nn.Embedding(num_stocks, stock_emb_dim)
        self.register_buffer("stock_arange", torch.arange(num_stocks, dtype=torch.long))

        self.input_proj = nn.Sequential(
            nn.Linear(num_cont_features + stock_emb_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # Pre-LN 结构在金融高噪声数据上收敛更稳
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, x_cont: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        B, S, _ = x_cont.shape
        s_emb = self.stock_emb(self.stock_arange).unsqueeze(0).expand(B, S, -1)
        h_in = self.input_proj(torch.cat([x_cont, s_emb], dim=-1))
        h_ctx = self.encoder(h_in, src_key_padding_mask=pad_mask)
        pred = self.head(torch.cat([h_in, h_ctx], dim=-1)).squeeze(-1)  # (B, S)
        # 在输出层直接扣除有效股票的截面均值，使网络天然对齐相对收益目标
        valid = (~pad_mask).float()
        mean_pred = (pred * valid).sum(dim=1, keepdim=True) / (valid.sum(dim=1, keepdim=True) + 1e-6)
        return pred - mean_pred
