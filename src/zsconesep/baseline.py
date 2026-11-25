# Positive feature paths adapted from pinned iLearn-Lab/CVPR26-ConeSep BLIP-2.
# Copyright (c) 2022, salesforce.com, inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# Original notices and licenses are retained in third_party/ConeSep.
"""E3 matched BLIP-2 CIR baseline; no ConeSep detection, negatives or unlearning.

The positive feature paths mirror pinned ConeSep, with ordinary symmetric
in-batch cross entropy over max-query-token similarities. No new neural modules.
Torch is imported lazily so source/data utilities work on CPU without torch.
"""
from __future__ import annotations


def configure(model):
    # This parameter remains in the upstream state dict for portable retrieval,
    # but is neither used by this forward nor passed to the baseline optimizer.
    model.negative_tokens.requires_grad_(False)
    return model


def symmetric_infonce(query, target, temperature=.07):
    import torch
    import torch.nn.functional as F
    if query.ndim != 2 or target.ndim != 3 or query.shape[0] != target.shape[0] or query.shape[1] != target.shape[2]:
        raise ValueError('Need query [B,D] and target [B,Q,D]')
    if query.shape[0] < 2 or not 0 < temperature:
        raise ValueError('Need batch >=2 and positive temperature')
    logits = torch.einsum('bd,gqd->bgq', query, target).max(dim=-1).values / temperature
    labels = torch.arange(query.shape[0], device=query.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


def forward(model, samples):
    import torch
    import torch.nn.functional as F
    image, target = samples['image'], samples['target']
    image_embeds = model.ln_vision(model.visual_encoder(image))
    image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long, device=image.device)
    queries = model.query_tokens.expand(image_embeds.shape[0], -1, -1)
    query_atts = torch.ones(queries.size()[:-1], dtype=torch.long, device=image.device)
    text = model.tokenizer(samples['text_input'], padding='max_length', truncation=True,
                           max_length=model.max_txt_len, return_tensors='pt').to(image.device)
    fusion = model.Qformer.bert(text.input_ids, query_embeds=queries,
        attention_mask=torch.cat([query_atts, text.attention_mask], dim=1),
        encoder_hidden_states=image_embeds, encoder_attention_mask=image_atts, return_dict=True)
    target_embeds = model.ln_vision(model.visual_encoder(target))
    target_atts = torch.ones(target_embeds.size()[:-1], dtype=torch.long, device=target.device)
    target_output = model.Qformer.bert(query_embeds=queries,
        encoder_hidden_states=target_embeds, encoder_attention_mask=target_atts,
        use_cache=True, return_dict=True)
    # Upstream uses position 32 with its fixed 32 query tokens. Fail on any
    # architecture drift rather than silently choosing a different text feature.
    if queries.shape[1] != 32:
        raise ValueError('Pinned baseline requires the original 32 query tokens')
    query_features = F.normalize(model.text_proj(fusion.last_hidden_state[:, 32, :]), dim=-1)
    target_features = F.normalize(model.vision_proj(target_output.last_hidden_state), dim=-1)
    return {'loss_infonce': symmetric_infonce(query_features, target_features, model.temp)}
