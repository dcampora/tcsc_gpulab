"""Capture the lab model's attention weights and display them in BertViz."""

from html import escape

import torch
from IPython.display import HTML, display

from llm_lab.engine import Engine, check_length, load_assets, load_weights, token_tensor


@torch.inference_mode()
def attention_inputs(sentence, *, heads, hide_sink=False):
    tokenizer = load_assets().tokenizer
    encoding = tokenizer.encode(sentence, add_special_tokens=False)
    check_length(encoding.ids, 1)
    attention = []

    class AttentionProbe(Engine):
        def attention_weights(self, q, k, allowed):
            weights = super().attention_weights(q, k, allowed)
            shown = weights[:, :heads]
            if hide_sink:
                shown = shown.clone()
                shown[..., 0] = 0
                remaining = shown.sum(dim=-1, keepdim=True)
                shown = shown / remaining.masked_fill(remaining == 0, 1)
            attention.append(shown)
            return weights

    engine = AttentionProbe(load_weights(torch.device("cpu"), torch.float32))
    if not 1 <= heads <= engine.q_heads:
        raise ValueError(f"Choose between 1 and {engine.q_heads} heads.")
    engine.forward(token_tensor([encoding.ids], engine))
    return attention, encoding.tokens


def display_bertviz(view):
    source = escape(view.data, quote=True)
    display(HTML(f'<iframe title="BertViz attention heads" sandbox="allow-scripts" '
                 f'style="width:100%;height:380px;border:0" srcdoc="{source}"></iframe>'))
