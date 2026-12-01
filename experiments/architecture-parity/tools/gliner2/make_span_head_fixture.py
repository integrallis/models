"""Writes the tiny span-head fixture that GlinerSpanHeadTest replays.

Builds the publisher's own span-architecture heads from gliner2 2.2.0 (the version locked in
requirements-macos-x86_64.lock) at a toy width with seeded random weights, runs them along the
publisher's entity-inference route, and saves weights, inputs and outputs in one Safetensors file:

  count_pred(prompt).argmax()                       SpanExtractorModel.count_pred, runtime.py
  count_embed(labels, count)[0]                     CountLSTMv2 instance 0 (entities use only it)
  span_rep.score_queries(words, queries)            SpanMarkerV0's factorized scorer, mask_invalid

Weights use the checkpoint's tensor names, so the Java loader reads them as it reads
fastino/gliner2-base-v1. The one departure from the checkpoint geometry: CountLSTMv2 hard-codes a
128-wide DownscaledTransformer, and this fixture builds the publisher's DownscaledTransformer at
width 16 instead (still 4 heads, 2 layers), to keep the file small. The Java head reads that width
from the tensor shapes. Usage: make_span_head_fixture.py OUTPUT.safetensors
"""
import sys

import torch
from safetensors.torch import save_file

from gliner2.layers import CountLSTMv2, DownscaledTransformer, SpanRepLayer, create_mlp

HIDDEN, MAX_WIDTH, LABELS, WORDS, COUNTS = 8, 3, 3, 5, 20


def main():
    torch.manual_seed(20261201)
    span_rep = SpanRepLayer(span_mode='markerV0', hidden_size=HIDDEN, max_width=MAX_WIDTH, dropout=0.1)
    count_pred = create_mlp(input_dim=HIDDEN, intermediate_dims=[HIDDEN * 2], output_dim=COUNTS,
                            dropout=0., activation='relu', add_layer_norm=False)
    count_embed = CountLSTMv2(hidden_size=HIDDEN)
    count_embed.transformer = DownscaledTransformer(HIDDEN, hidden_size=16, num_heads=4, num_layers=2,
                                                    dropout=0.1)
    modules = {'span_rep': span_rep, 'count_pred': count_pred, 'count_embed': count_embed}
    with torch.no_grad():
        for module in modules.values():
            for parameter in module.parameters():
                parameter.copy_(torch.randn_like(parameter) * 0.5)
    for module in modules.values():
        module.eval()
    prompt = torch.randn(HIDDEN)
    labels = torch.randn(LABELS, HIDDEN)
    words = torch.randn(WORDS, HIDDEN)
    with torch.inference_mode():
        count_logits = count_pred(prompt.unsqueeze(0))[0]
        count = int(count_logits.argmax())
        queries = count_embed(labels, max(count, 1))[0]
        logits = span_rep.score_queries(words.unsqueeze(0), queries.unsqueeze(0),
                                        torch.tensor([WORDS]), mask_invalid=True)[0]
    tensors = {f'{prefix}.{name}': value.detach().clone().contiguous()
               for prefix, module in modules.items() for name, value in module.state_dict().items()}
    tensors.update({
        'test.prompt': prompt, 'test.labels': labels, 'test.words': words,
        'test.count_logits': count_logits.clone(), 'test.queries': queries.clone(),
        # Invalid spans are -inf in the publisher's output; stored as 0 with a validity mask.
        'test.logits': torch.where(torch.isinf(logits), torch.zeros_like(logits), logits).clone(),
        'test.valid': (~torch.isinf(logits)).to(torch.float32),
    })
    save_file(tensors, sys.argv[1], metadata={
        'generator': 'experiments/architecture-parity/tools/gliner2/make_span_head_fixture.py',
        'gliner2': __import__('importlib.metadata').metadata.version('gliner2'),
        'torch': torch.__version__, 'predicted_count': str(count)})
    print(f'count={count} logits={tuple(logits.shape)}')


if __name__ == '__main__':
    main()
