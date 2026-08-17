import torch


class CustomTextEncoder(torch.nn.Module):
    """CLIP 文本塔的轻量封装：支持传入 token 张量（prompt 学习）与 dtype 覆盖。"""

    def __init__(self, clip_model, tokenizer, dtype=torch.float16):
        super().__init__()
        self.dtype = dtype

        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.token_embedding = clip_model.token_embedding

        self.tokenizer = tokenizer

    def forward(self, token_ids, token_tensors=None, enable_pos_emb=False, dtype=None):
        """The forward function to compute representations for the prompts.

        Args:
            token_ids (torch.tensor): the token ids, which
                contains the <eos> token.
            token_tensors (torch.Tensor, optional): the tensor
                embeddings for the token ids. Defaults to None.
            enable_pos_emb (bool, optional): adds the learned
                positional embeddings if true. Defaults to False.
            dtype (torch.dtype, optional): 覆盖默认 self.dtype，
                供 prompt 专用混合精度路径使用。

        Returns:
            (torch.Tensor, torch.Tensor): prompt 的 EOS 向量表示与
            文本塔最后一层输出。
        """
        dtype = self.dtype if dtype is None else dtype
        if token_tensors is not None:
            text_features = token_tensors
        else:
            text_features = self.token_embedding(token_ids)

        text_features = text_features.type(dtype)
        x = (
            text_features + self.positional_embedding.type(dtype)
            if enable_pos_emb
            else text_features
        )
        x = x.permute(1, 0, 2)
        text_feature = self.transformer(x)

        x = text_feature.permute(1, 0, 2)
        x = self.ln_final(x)
        tf = (
            x[
                torch.arange(x.shape[0]), token_ids.argmax(dim=-1)
            ]  # POS of <EOS>
            @ self.text_projection
        )
        return tf, text_feature
