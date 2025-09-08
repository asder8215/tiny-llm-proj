import mlx.core as mx
from .basics import softmax, linear


# scaled dot product attention is as follows:
# Attention = softmax(QK^T/sqrt(d_k) + M)V
def scaled_dot_product_attention_simple(
    query: mx.array, # N.. x L x D = Q
    key: mx.array,   # N.. x L x D = K
    value: mx.array, # N.. x L x D = V
    scale: float | None = None, # 1/sqrt(d_k) otherwise 1/D
    mask: mx.array | None = None, # M
) -> mx.array:
    # if the scale is not provided we use
    # scale = 1/sqrt(D). We can get D from
    # the last shape factor of Q/K/V
    scale_factor = scale
    if scale_factor is None:
        scale_factor = mx.rsqrt(query.shape[-1])
    
    # QK^T (for K -> K^T we need to swap the last two axis)
    qk_t = mx.matmul(query, key.swapaxes(-2, -1))
    
    # QK^T * scale
    qk_t_scaled = qk_t * scale_factor
    
    # (QK^T * scale + M)
    qk_t_m = qk_t_scaled if mask is None else qk_t_scaled + mask
    
    # softmax(QK^T * scale + M), softmax the last axis
    qk_t_m_softmax = mx.softmax(qk_t_m, -1)
    
    # softmax(QK^T * scale + M)V
    qk_t_m_v = mx.matmul(qk_t_m_softmax, value)
    
    return qk_t_m_v


class SimpleMultiHeadAttention:
    def __init__(
        self,
        hidden_size: int, # D
        num_heads: int,   # H
        wq: mx.array,     # (H x D) x E
        wk: mx.array,     # (H x D) x E
        wv: mx.array,     # (H x D) x E
        wo: mx.array,     # E x (H x D)
    ):
        self.hidden_size = hidden_size
        self.num_heads = num_heads

        assert self.hidden_size % self.num_heads == 0
        self.head_dim = hidden_size // num_heads

        weight_shape = (hidden_size, num_heads * self.head_dim)
        assert wq.shape == wk.shape == wv.shape == weight_shape
        out_weight_shape = (num_heads * self.head_dim, hidden_size)
        assert wo.shape == out_weight_shape

        self.wq = wq
        self.wk = wk
        self.wv = wv
        self.wo = wo

    def __call__(
        self,
        query: mx.array, # N x L x E
        key: mx.array,   # N x L x E
        value: mx.array, # N x L x E
        mask: mx.array | None = None,
    ) -> mx.array:
        
        # Make sure that the shapes are all equal (otherwise
        # we can't process this correctly)
        assert query.shape == key.shape == value.shape

        # Apply linear function to Q/K/V first
        query = linear(query, self.wq)
        key = linear(key, self.wk)
        value = linear(value, self.wv)

        # Need to reshape from N x L x E -> N x L x H x D
        N, L, _ = query.shape
        query = mx.reshape(query, (N, L, self.num_heads, self.head_dim))
        key = mx.reshape(key, (N, L, self.num_heads, self.head_dim))
        value = mx.reshape(value, (N, L, self.num_heads, self.head_dim))

        # Transpose matrices from N x L x H x D -> N x H x L x D
        query_T = mx.transpose(query, [0, 2, 1, 3])
        key_T = mx.transpose(key, [0, 2, 1, 3])
        value_T = mx.transpose(value, [0, 2, 1, 3])

        # Attention applied to each head of the token
        output = scaled_dot_product_attention_simple(query_T, key_T, value_T, None, mask)
        
        # Transpose output from N x H x L x D -> N x L x H x D
        output = mx.transpose(output, [0, 2, 1, 3])

        # Reshape output from N x L x H x D -> N x L x (H x D)
        output = mx.reshape(output, (N, L, self.hidden_size))

        # Apply linear function on output
        output = linear(output, self.wo)

        return output


def causal_mask(L: int, S: int, dtype: mx.Dtype) -> mx.array:
    pass


def scaled_dot_product_attention_grouped(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    scale: float | None = None,
    mask: mx.array | str | None = None,
) -> mx.array:
    pass


def flash_attention(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    scale: float | None = None,
) -> mx.array:
    pass
