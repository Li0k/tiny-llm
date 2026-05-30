from typing import Any

import mlx.core as mx

from .embedding import Embedding
from .kv_cache import TinyKvCache
from .layer_norm import RMSNorm
from .paged_kv_cache import TinyKvPagedCache, TinyKvPagedPool
from .quantize import QuantizedWeights, dequantize_linear, quantized_linear
from .qwen3_week2 import Qwen3TransformerBlock


class Qwen3ModelWeek3:
    def __init__(
        self,
        mlx_model: Any,
        page_size: int = 128,
    ):
        self.num_hidden_layers = mlx_model.args.num_hidden_layers
        self.hidden_size = mlx_model.args.hidden_size
        self.vocab_size = mlx_model.args.vocab_size
        self.page_size = page_size
        self.page_pool = TinyKvPagedPool(page_size=self.page_size)
        self.precision = mx.bfloat16

        self.embedding = Embedding(
            vocab_size=self.vocab_size,
            embedding_dim=self.hidden_size,
            weight=dequantize_linear(mlx_model.model.embed_tokens),
        )

        self.layers_inner = []
        for i in range(mlx_model.args.num_hidden_layers):
            layer = mlx_model.model.layers[i]
            block = Qwen3TransformerBlock(
                num_attention_heads=mlx_model.args.num_attention_heads,
                num_kv_heads=mlx_model.args.num_key_value_heads,
                hidden_size=mlx_model.args.hidden_size,
                head_dim=mlx_model.args.head_dim,
                intermediate_size=mlx_model.args.intermediate_size,
                rms_norm_eps=mlx_model.args.rms_norm_eps,
                wq=QuantizedWeights.from_mlx_layer(layer.self_attn.q_proj),
                wk=QuantizedWeights.from_mlx_layer(layer.self_attn.k_proj),
                wv=QuantizedWeights.from_mlx_layer(layer.self_attn.v_proj),
                wo=QuantizedWeights.from_mlx_layer(layer.self_attn.o_proj),
                q_norm=layer.self_attn.q_norm.weight,
                k_norm=layer.self_attn.k_norm.weight,
                w_gate=QuantizedWeights.from_mlx_layer(layer.mlp.gate_proj),
                w_up=QuantizedWeights.from_mlx_layer(layer.mlp.up_proj),
                w_down=QuantizedWeights.from_mlx_layer(layer.mlp.down_proj),
                w_input_layernorm=layer.input_layernorm.weight,
                w_post_attention_layernorm=layer.post_attention_layernorm.weight,
                max_seq_len=mlx_model.args.max_position_embeddings,
                theta=mlx_model.args.rope_theta,
                use_flash_attention=False,
            )
            self.layers_inner.append(block)

        self.norm = RMSNorm(
            mlx_model.args.hidden_size,
            weight=mlx_model.model.norm.weight,
            eps=mlx_model.args.rms_norm_eps,
        )

        if not mlx_model.args.tie_word_embeddings:
            self.w_lm_head = QuantizedWeights.from_mlx_layer(mlx_model.lm_head)
        else:
            self.w_lm_head = None

    def create_kv_cache(self) -> list[TinyKvCache]:
        return [TinyKvPagedCache(self.page_pool) for _ in range(self.num_hidden_layers)]

    def __call__(
        self,
        inputs: mx.array,
        offset: int | list[int] | mx.array,
        cache: list[TinyKvCache],
    ) -> mx.array:
        h = self.embedding(inputs)

        for layer in range(self.num_hidden_layers):
            h = self.layers_inner[layer](h, offset, cache[layer], mask="causal")

        h = self.norm(h)

        if self.w_lm_head is not None:
            logits = quantized_linear(h, self.w_lm_head)
        else:
            logits = self.embedding.as_linear(h)

        return logits
