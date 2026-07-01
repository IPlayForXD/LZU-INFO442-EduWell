# ==============================================================================
# app.py (Production Deployment with Real Trained Model - Emoji Free)
# ==============================================================================
import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import joblib
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure reproducibility and device setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ------------------------------------------------------------------------------
# 1. Define Model Architecture Classes (Must match Model 3 exactly)
# ------------------------------------------------------------------------------
class Embed(nn.Module):
    def __init__(self, dim, num_discrete):
        super().__init__()
        self.embeds = nn.ModuleList([nn.Embedding(num_classes, dim) for num_classes in num_discrete])

    def forward(self, x):
        out = [emb(x[:, i]) for i, emb in enumerate(self.embeds)]
        return torch.stack(out, dim=1)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class RationalActivationChannel(nn.Module):
    def __init__(self, num_features, m=3, n=2):
        super().__init__()
        self.num_features = num_features
        self.m = m
        self.n = n
        self.a = nn.Parameter(torch.randn(num_features, m + 1) * 0.02)
        self.b = nn.Parameter(torch.randn(num_features, n) * 0.02)
        with torch.no_grad():
            self.a.fill_(0.0)
            self.a[:, 1].fill_(1.0)
            self.b.fill_(0.0)

    def forward(self, x):
        num = self.a[:, 0].unsqueeze(0)
        x_pow = x
        num = num + self.a[:, 1].unsqueeze(0) * x_pow
        for i in range(2, self.m + 1):
            x_pow = x_pow * x
            num = num + self.a[:, i].unsqueeze(0) * x_pow

        den = torch.ones_like(x)
        x_pow = x
        for i in range(self.n):
            den = den + torch.abs(self.b[:, i].unsqueeze(0)) * torch.abs(x_pow)
            x_pow = x_pow * x

        return num / den


class KATKANHead(nn.Module):
    def __init__(self, in_features, hidden_features, out_features=1):
        super().__init__()
        self.act1 = RationalActivationChannel(in_features)
        self.drop1 = nn.Dropout(0.1)
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act2 = RationalActivationChannel(hidden_features)
        self.drop2 = nn.Dropout(0.1)
        self.fc2 = nn.Linear(hidden_features, out_features)

    def forward(self, x):
        x = self.act1(x)
        x = self.drop1(x)
        x = self.fc1(x)
        x = self.act2(x)
        x = self.drop2(x)
        x = self.fc2(x)
        return x


class TabularLinearAttention(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias=True):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.qk = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.elu = nn.ELU()
        self.lepe = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)

    def forward(self, x):
        b, n, c = x.shape
        num_heads = self.num_heads
        head_dim = c // num_heads

        qk = self.qk(x).reshape(b, n, 2, c).permute(2, 0, 1, 3)
        q, k, v = qk[0], qk[1], x

        q = self.elu(q) + 1.0
        k = self.elu(k) + 1.0

        q = q.reshape(b, n, num_heads, head_dim).permute(0, 2, 1, 3)
        k = k.reshape(b, n, num_heads, head_dim).permute(0, 2, 1, 3)
        v = v.reshape(b, n, num_heads, head_dim).permute(0, 2, 1, 3)

        z = 1 / (q @ k.mean(dim=-2, keepdim=True).transpose(-2, -1) + 1e-6)
        kv = (k.transpose(-2, -1) * (n ** -0.5)) @ (v * (n ** -0.5))
        x_attn = q @ kv * z

        x_attn = x_attn.transpose(1, 2).reshape(b, n, c)
        v_seq = v.transpose(1, 2).reshape(b, n, c).transpose(1, 2)
        x_lepe = self.lepe(v_seq).transpose(1, 2)

        return x_attn + x_lepe


class TabularMLLABlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=True, drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio

        self.cpe1 = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.norm1 = norm_layer(dim)
        self.in_proj = nn.Linear(dim, dim)
        self.act_proj = nn.Linear(dim, dim)
        self.dwc = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.act = nn.SiLU()
        self.attn = TabularLinearAttention(dim=dim, num_heads=num_heads, qkv_bias=qkv_bias)
        self.out_proj = nn.Linear(dim, dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.cpe2 = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer, drop=drop)

    def forward(self, x):
        x = x + self.cpe1(x.transpose(1, 2)).transpose(1, 2)
        shortcut = x

        x = self.norm1(x)
        act_res = self.act(self.act_proj(x))
        x_proj = self.in_proj(x)
        x_dwc = self.act(self.dwc(x_proj.transpose(1, 2)).transpose(1, 2))

        x_attn = self.attn(x_dwc)
        x_out = self.out_proj(x_attn * act_res)

        x = shortcut + self.drop_path(x_out)
        x = x + self.cpe2(x.transpose(1, 2)).transpose(1, 2)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class TabMLLAKATKAN(nn.Module):
    def __init__(self, categories, num_continuous, dim=32, depth=3, heads=4):
        super().__init__()
        self.num_categories = len(categories)
        self.use_shared_categ_embed = True

        shared_embed_dim = int(dim // 8)
        self.shared_category_embed = nn.Parameter(torch.zeros(self.num_categories, shared_embed_dim))
        nn.init.normal_(self.shared_category_embed, std=0.02)

        self.categorical_embeds = Embed(dim - shared_embed_dim, num_discrete=categories)
        self.num_special_tokens = 2
        self.special_token_embed = nn.Embedding(2, dim - shared_embed_dim)

        self.mlla_blocks = nn.ModuleList([
            TabularMLLABlock(dim=dim, num_heads=heads, drop_path=0.1) for _ in range(depth)
        ])

        self.num_continuous = num_continuous
        if num_continuous > 0:
            self.norm = nn.LayerNorm(num_continuous)

        num_flat_features = (dim * self.num_categories) + num_continuous
        self.ln = nn.LayerNorm(num_flat_features)
        self.kan_head = KATKANHead(num_flat_features, hidden_features=64, out_features=1)

    def forward(self, x_categ, x_cont):
        xs = []
        if self.num_categories > 0:
            is_special_token = x_categ < 0
            categ_embed = self.categorical_embeds(x_categ.clamp_min(0))
            if is_special_token.any():
                special_token_ids = (x_categ + 1).abs().clamp_max(self.num_special_tokens - 1)
                special_embed = self.special_token_embed(special_token_ids)
                categ_embed = torch.where(is_special_token[..., None], special_embed, categ_embed)

            if self.use_shared_categ_embed:
                shared_categ_embed = self.shared_category_embed.unsqueeze(0).repeat(categ_embed.shape[0], 1, 1)
                categ_embed = torch.cat((categ_embed, shared_categ_embed), dim=-1)

            x = categ_embed
            for blk in self.mlla_blocks:
                x = blk(x)

            flat_categ = x.reshape(x.shape[0], -1)
            xs.append(flat_categ)

        if self.num_continuous > 0:
            normed_cont = self.norm(x_cont)
            xs.append(normed_cont)

        feats = torch.cat(xs, dim=-1)
        feats = self.ln(feats)
        return self.kan_head(feats)


# ------------------------------------------------------------------------------
# 2. Page & Layout Setup
# ------------------------------------------------------------------------------
st.set_page_config(page_title="Student Risk Triage Dashboard", layout="wide")

st.title("Student Well-being and Retention Risk Diagnostic Portal")
st.markdown("### Deployment of Proposed TabMLLA-KAT-KAN Model")


# ------------------------------------------------------------------------------
# 3. Load Model and Preprocessing Metadata
# ------------------------------------------------------------------------------
@st.cache_resource
def load_assets():
    model_path = 'tabmlla_kat_kan_model.pth'
    meta_path = 'model_metadata.joblib'

    if not os.path.exists(model_path) or not os.path.exists(meta_path):
        st.error(
            f"Missing required model weights ({model_path}) or metadata ({meta_path}). Please run export steps first.")
        st.stop()

    metadata = joblib.load(meta_path)

    # Initialize real model
    model = TabMLLAKATKAN(
        categories=metadata['cat_dims'],
        num_continuous=len(metadata['num_cols']),
        dim=32, depth=3, heads=4
    )
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    model.to(device)

    return model, metadata


# ------------------------------------------------------------------------------
# 5. Main Streamlit Execution Logic
# ------------------------------------------------------------------------------
def main():
    model, metadata = load_assets()

    # Sidebar Mode Configuration
    mode = st.sidebar.selectbox("Choose Mode", ["Single Diagnosis", "Batch Upload (CSV)"])

    if mode == "Single Diagnosis":
        st.subheader("Individual Student Diagnostic Evaluation")

        col1, col2 = st.columns(2)

        cat_cols = metadata['cat_cols']
        num_cols = metadata['num_cols']

        with col1:
            st.markdown("#### Categorical Characteristics")
            cat_inputs = {}
            for i, col in enumerate(cat_cols):
                dim_size = metadata['cat_dims'][i]
                cat_inputs[col] = st.selectbox(f"{col} (Encoded Token ID)", list(range(dim_size)), key=f"cat_{col}")

        with col2:
            st.markdown("#### Continuous Metrics")
            num_inputs = {}
            for col in num_cols:
                if "gpa" in col.lower() or "grade" in col.lower():
                    num_inputs[col] = st.slider(f"{col}", 0.0, 4.0, 2.5, step=0.1)
                elif "age" in col.lower():
                    num_inputs[col] = st.slider(f"{col}", 15.0, 60.0, 20.0, step=1.0)
                else:
                    num_inputs[col] = st.number_input(f"{col}", value=0.0)

        if st.button("Run Inference & Diagnostic Analysis", type="primary"):
            x_cat = torch.tensor([[cat_inputs[col] for col in cat_cols]], dtype=torch.long, device=device)
            x_num = torch.tensor([[num_inputs[col] for col in num_cols]], dtype=torch.float, device=device)

            with torch.no_grad():
                logits = model(x_cat, x_num)
                prob = torch.sigmoid(logits).item()

            # Classify risk and assign Action Tiers
            if prob >= 0.80:
                st.error("Urgent Intervention Flagged (Tier 1: High Risk)")
                action = "Assign a counselor for immediate direct outreach."
            elif prob >= 0.40:
                st.warning("Active Monitoring Flagged (Tier 2: Moderate Risk)")
                action = "Recommend stress-management and academic advising workshops."
            else:
                st.success("Routine Wellness Flagged (Tier 3: Low Risk)")
                action = "Incorporate in standard student body updates and normal wellness emails."

            st.metric(label="Predicted Crisis Probability", value=f"{prob:.2%}")
            st.markdown(f"**Recommended Stakeholder Action:** `{action}`")

    else:
        st.subheader("Batch Processing and Institutional Risk Reports")
        st.markdown(
            "Upload a CSV file containing columns for categorical and continuous metrics to analyze the whole class.")

        uploaded_file = st.file_uploader("Upload CSV", type="csv")

        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            st.write("### Raw Uploaded Data Preview", df.head())

            # Verify required columns exist
            missing_cols = [c for c in metadata['cat_cols'] + metadata['num_cols'] if c not in df.columns]
            if missing_cols:
                st.error(f"Your uploaded CSV is missing columns: {missing_cols}")
            else:
                if st.button("Generate Diagnostic Report", type="primary"):
                    # Create a deep copy of the DataFrame for safe processing
                    processed_df = df.copy()

                    # 1. Process Categorical Columns
                    for col in metadata['cat_cols']:
                        # Fill missing values with default 0
                        processed_df[col] = processed_df[col].fillna(0)

                        # Apply label encoders if they exist in the metadata
                        if 'encoders' in metadata and col in metadata['encoders']:
                            le = metadata['encoders'][col]
                            # Handle unseen labels by mapping them to the first known class
                            processed_df[col] = processed_df[col].apply(
                                lambda x: x if x in le.classes_ else le.classes_[0]
                            )
                            processed_df[col] = le.transform(processed_df[col].astype(str))
                        elif 'mappings' in metadata and col in metadata['mappings']:
                            mapping = metadata['mappings'][col]
                            processed_df[col] = processed_df[col].map(mapping).fillna(0).astype(int)
                        else:
                            # Fallback: Try converting to integer directly.
                            # If it's a string, dynamically convert it to categorical category codes.
                            try:
                                processed_df[col] = pd.to_numeric(processed_df[col]).astype(int)
                            except Exception:
                                processed_df[col] = processed_df[col].astype('category').cat.codes

                    # 2. Process Continuous Columns
                    for col in metadata['num_cols']:
                        # Force coerce string representations of numbers to float, fill NaNs with 0.0
                        processed_df[col] = pd.to_numeric(processed_df[col], errors='coerce').fillna(0.0)

                    # Extract values and explicitly convert to NumPy numeric arrays before casting to PyTorch Tensors
                    x_cat_array = processed_df[metadata['cat_cols']].values.astype(np.int64)
                    x_num_array = processed_df[metadata['num_cols']].values.astype(np.float32)

                    x_cat_data = torch.tensor(x_cat_array, dtype=torch.long, device=device)
                    x_num_data = torch.tensor(x_num_array, dtype=torch.float, device=device)

                    with torch.no_grad():
                        logits = model(x_cat_data, x_num_data)
                        probs = torch.sigmoid(logits).squeeze(-1).cpu().numpy()

                    df['Risk Probability'] = probs

                    def get_tier(p):
                        if p >= 0.80:
                            return 'Tier 1 (High Risk)'
                        elif p >= 0.40:
                            return 'Tier 2 (Moderate Risk)'
                        else:
                            return 'Tier 3 (Low Risk)'

                    df['Risk Tier'] = df['Risk Probability'].apply(get_tier)

                    st.write("### Inference Results Table", df)

                    fig, ax = plt.subplots(figsize=(6, 4))
                    sns.countplot(
                        data=df,
                        x='Risk Tier',
                        palette=['#f7a8a8', '#fcd390', '#a1dbb2'],
                        ax=ax,
                        order=['Tier 1 (High Risk)', 'Tier 2 (Moderate Risk)', 'Tier 3 (Low Risk)']
                    )
                    ax.set_title("Distribution of Action Tiers in Uploaded Roster")
                    st.pyplot(fig)


# ------------------------------------------------------------------------------
# 6. Direct Entrypoint for Python Shell (Supports streamlit.runtime.exists)
# ------------------------------------------------------------------------------
if __name__ == '__main__':
    from streamlit.runtime import exists
    from streamlit.web import cli as stcli

    if not exists():
        sys.argv = ["streamlit", "run", __file__]
        sys.exit(stcli.main())
    else:
        main()
