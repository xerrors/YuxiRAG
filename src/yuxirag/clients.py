"""Explicit HTTP model adapters configured by the command-line runner."""
import json
import os
import threading
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import requests


class Models:
    def __init__(self, config, log_path):
        self.config = config
        self.log = Path(log_path)
        self.log.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def validate(self, roles):
        """Fail before dispatch if any service needed by this stage is unconfigured."""
        for role in roles:
            entry = self.config.get(role) if isinstance(self.config, dict) else None
            if not isinstance(entry, dict):
                raise ValueError(f"Missing model configuration for {role}")
            for field in ("base_url", "model", "api_key_env"):
                if not isinstance(entry.get(field), str) or not entry[field].strip():
                    raise ValueError(f"Missing {role}.{field}")
            address = urlsplit(entry["base_url"])
            if (address.scheme not in {"http", "https"} or not address.hostname
                    or address.username is not None or address.query or address.fragment):
                raise ValueError(f"Invalid {role}.base_url")
            timeout = entry.get("timeout", 180)
            if type(timeout) not in (int, float) or not np.isfinite(timeout) or timeout <= 0:
                raise ValueError(f"Invalid {role}.timeout")
            if not os.environ.get(entry["api_key_env"], "").strip():
                raise ValueError(f"Set the environment variable specified by {role}.api_key_env")

    def request(self, role, payload, endpoint):
        config = self.config[role]
        secret = os.environ.get(config['api_key_env'])
        if not secret:
            raise ValueError(f"Set {config['api_key_env']} before calling {role}")
        payload = {'model': config['model'], **payload}
        url = config['base_url'].rstrip('/') + '/' + endpoint
        response = requests.post(url, json=payload, headers={'Authorization': 'Bearer ' + secret},
                                 timeout=config.get('timeout', 180))
        # Keep the actual output locally; credentials are never recorded.
        with self.lock, self.log.open('a') as stream:
            stream.write(json.dumps({'role': role, 'request': payload, 'status': response.status_code,
                                     'response': response.text.replace(secret, '[redacted]')}, ensure_ascii=False) + '\n')
        response.raise_for_status()
        return response.json()

    def chat(self, role, messages, *, temperature=0, max_tokens=512):
        body = {'messages': messages, 'temperature': temperature, 'max_tokens': max_tokens}
        if role == 'reader':
            body.update(reasoning_effort='low', stream=False)
        else:
            body['chat_template_kwargs'] = {'enable_thinking': False}
        data = self.request(role, body, 'chat/completions')
        if role == 'reader':
            choices = data.get('choices', [])
            if data.get('model') != self.config[role]['model'] or len(choices) != 1:
                raise ValueError('Expected one completion from the selected reader')
            choice, usage = choices[0], data.get('usage') or {}
            message = choice.get('message') or {}
            if (choice.get('finish_reason') != 'stop' or message.get('role') != 'assistant'
                    or not isinstance(message.get('content'), str) or not message['content'].strip()
                    or message.get('tool_calls') or message.get('function_call')
                    or any(type(usage.get(k)) is not int or usage[k] < 0
                           for k in ('prompt_tokens', 'completion_tokens', 'total_tokens'))):
                raise ValueError('Incomplete reader response')
        return data['choices'][0]['message']['content'] or ''

    def encode(self, texts):
        vectors = []
        for offset in range(0, len(texts), 64):
            batch = texts[offset:offset + 64]
            data = self.request('embedding', {'input': batch, 'encoding_format': 'float'}, 'embeddings')['data']
            if sorted(x['index'] for x in data) != list(range(len(batch))):
                raise ValueError('Incomplete embedding response')
            vectors.extend(x['embedding'] for x in sorted(data, key=lambda x: x['index']))
        result = np.asarray(vectors, dtype=np.float32)
        if len(result) and (result.ndim != 2 or not np.isfinite(result).all()):
            raise ValueError('Invalid embedding response')
        return result

    def score(self, query, ids, texts):
        if not ids or len(ids) != len(texts) or len(set(ids)) != len(ids):
            raise ValueError('Reranking requires unique aligned candidate IDs')
        response = self.request('reranker', {'query': query, 'documents': texts, 'top_n': len(ids),
                                                'return_documents': False}, 'rerank')
        items = response['results']
        if sorted(x['index'] for x in items) != list(range(len(ids))):
            raise ValueError('Incomplete reranking response')
        scores = {ids[x['index']]: float(x['relevance_score']) for x in items}
        if not np.isfinite(list(scores.values())).all():
            raise ValueError('Nonfinite relevance score')
        return scores


class SpacyNER:
    def __init__(self, model_name):
        import spacy
        self.model = spacy.load(model_name)
        self.lock = threading.Lock()

    def entities(self, text):
        with self.lock:
            document = self.model(text)
        return sorted({span.text.lower() for span in document.ents if span.label_ not in {'CARDINAL', 'ORDINAL'}})


class LocalSelectionScorer:
    """FP16 BGE for the final selection only. Use a local, explicit checkpoint."""

    def __init__(self, checkpoint):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=True, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            checkpoint, torch_dtype=torch.float16, attn_implementation="sdpa", local_files_only=True
        ).eval().to('cuda' if torch.cuda.is_available() else 'cpu')
        self.lock = threading.Lock()

    def __call__(self, query, ids, texts):
        import torch

        if not ids or len(ids) != len(texts) or len(ids) != len(set(ids)):
            raise ValueError('Local BGE needs unique IDs aligned with passages')
        # Concurrent queries share one accelerator. Keep each complete score request together.
        with self.lock, torch.inference_mode():
            tok = self.tokenizer
            tokens = tok([query] * len(ids), texts, padding=False, truncation='only_second',
                         max_length=8192, return_attention_mask=False)['input_ids']
            if len(tokens) != len(ids) or any(not 0 < len(t) <= 8192 for t in tokens):
                raise ValueError('Invalid BGE tokenization')
            order = sorted(range(len(tokens)), key=lambda i: -len(tokens[i]))
            scores, start = {}, 0
            while start < len(order):
                width = (len(tokens[order[start]]) + 7) // 8 * 8
                batch = order[start:start + min(96, 8192 // width)]
                inputs = torch.tensor(
                    [tokens[j] + [tok.pad_token_id] * (width - len(tokens[j])) for j in batch],
                    dtype=torch.long, device=self.model.device,
                )
                logits = self.model(input_ids=inputs, attention_mask=inputs.ne(tok.pad_token_id).long()).logits
                if logits.shape != (len(batch), 1) or not torch.isfinite(logits).all():
                    raise RuntimeError('Expected one finite BGE logit per passage')
                for j, value in zip(batch, logits[:, 0].float().sigmoid().cpu().tolist(), strict=True):
                    scores[ids[j]] = value
                start += len(batch)
            return scores
