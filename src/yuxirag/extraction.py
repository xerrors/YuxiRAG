"""Three-stage extraction and deterministic graph assembly."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

from json_repair import repair_json

from .graph import Chunk, Entity, Event, Graph, Relation


def parse_objects(content, *, classifier=False, flatten=False):
    try:
        items = json.loads(repair_json(content))
        if classifier and isinstance(items, dict):
            return [items]
        if classifier and flatten and isinstance(items, list):
            items = [obj for item in items for obj in (item if isinstance(item, list) else [item])]
        return items if isinstance(items, list) and all(isinstance(x, dict) for x in items) else []
    except (ValueError, TypeError):
        return []


def route_messages(text, guidance):
    descriptions = "\n".join(f"- {p['intent_id']}: {p['intent_name']} — {p['description']}" for p in guidance)
    return [
        {"role": "system", "content": "You are an ontology expert. Identify ALL applicable intents for the input text. Disable thinking mode. Directly output the JSON.Return ONLY a JSON array; no extra text."},
        {"role": "user", "content": f"Text to classify:\n{text}\n\nCandidate intents (id: name):\n{descriptions}\n\n"
         'Output: a JSON array of objects [{"intent_id":"...","intent_name":"...","confidence":0.0-1.0,"rationale":"..."}]. '
         'Include all applicable intents sorted by confidence (desc); if none apply, return [].'},
    ]


def extraction_messages(text, prompts, guidance, stage):
    blocks = []
    for p in guidance:
        blocks.append("\n".join([
            f"intent_id: {p.get('intent_id', '')}", f"intent_name: {p.get('intent_name', '')}",
            f"description: {p.get('description', '')}",
            f"guiding_questions: {', '.join(p.get('guiding_questions', []))}",
            f"preferred_entities: {', '.join(p.get('target_schema', {}).get('entities', []))}",
            f"preferred_relations: {', '.join(p.get('target_schema', {}).get('relations', []))}",
            f"noise_filter: {p.get('noise_filter', '')}",
        ]))
    selected = "\n\n".join(blocks)
    system = prompts['system'] + ("\n\nIntent Protocol Guidance:\n" + selected if blocks else "")
    user = f"{prompts[stage]}\n\n{prompts['passage_start']}\n{text}\n\nIntents:\n" + selected
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def extract_corpus(passages, chat, prompts, guidance=(), workers=20, *, dataset=None):
    """Parallel requests; executor.map preserves input order for graph construction."""
    protocols = {p['intent_id']: p for p in guidance}

    def extract(item):
        text = item['text']
        selected, errors, routes, outputs = {}, [], [], {}
        if protocols:
            try:
                response = chat(route_messages(text, guidance), temperature=0.6, max_tokens=16384)
                for route in parse_objects(response, classifier=True, flatten=dataset != 'musique'):
                    identifier = route.get('intent_id')
                    try:
                        confidence = float(route.get('confidence', 0))
                    except (ValueError, TypeError):
                        continue
                    if identifier in protocols and confidence >= 0.5:
                        if identifier not in selected or confidence > selected[identifier]['confidence']:
                            selected[identifier] = {**route, 'confidence': confidence}
                routes = list(selected.values())
            except Exception as error:
                errors.append({'stage': 'guidance', 'error': type(error).__name__})
        for stage in ('entity_relation', 'event_entity', 'event_relation'):
            try:
                response = chat(extraction_messages(text, prompts, [p for p in guidance if p['intent_id'] in selected], stage),
                                temperature=0.2, max_tokens=16384)
                objects = parse_objects(response)
                if stage == 'event_entity':
                    standardized = []
                    for obj in objects:
                        event, entities = obj.get('Event'), obj.get('Entity')
                        if event is None or entities is None:
                            continue
                        if isinstance(entities, str):
                            entities = [entities]
                        elif isinstance(entities, list):
                            entities = [str(x) for x in entities if isinstance(x, (str, int))]
                        else:
                            continue
                        standardized.append({'Event': str(event), 'Entity': entities})
                    objects = standardized
                outputs[stage] = objects
            except Exception as error:
                outputs[stage] = []
                errors.append({'stage': stage, 'error': type(error).__name__})
        return {**item, 'routes': routes, 'extractions': outputs, 'errors': errors}

    with ThreadPoolExecutor(max_workers=workers) as executor:
        yield from executor.map(extract, passages)


def identifier(text, prefix):
    return prefix + hashlib.md5(str(text).encode('utf-8')).hexdigest()[:16]


def build_graph(records):
    graph = Graph({})
    names, seen_relations = {}, set()

    def entity(name, chunk):
        node = names.get(name.lower(), identifier(name, 'ent_'))
        if node not in graph.entities:
            graph.entities[node] = Entity(node, name)
            names[name.lower()] = node
        if chunk not in graph.entities[node].source_chunks:
            graph.entities[node].source_chunks.append(chunk)
        return node

    def event(description, chunk):
        node = identifier(description, 'evt_')
        if node not in graph.events:
            graph.events[node] = Event(node, description)
        if chunk not in graph.events[node].source_chunks:
            graph.events[node].source_chunks.append(chunk)
        return node

    def relation(head, label, tail, kind, chunk=None):
        node = identifier(f'{head}-{label}-{tail}', 'rel_')
        if node not in seen_relations:
            graph.relations.append(Relation(node, head, tail, label, kind, source_chunk=chunk))
            seen_relations.add(node)

    for record in records:
        text = record.get('text', '')
        if not text:
            continue
        chunk = identifier(text, 'chunk_')
        graph.chunks.setdefault(chunk, Chunk(chunk, text, str(record.get('idx', ''))))
        output = record.get('extractions') or {}
        for row in output.get('entity_relation') or []:
            head, label, tail = row.get('Head'), row.get('Relation'), row.get('Tail')
            if head and label and tail:
                relation(entity(head, chunk), label, entity(tail, chunk), 'entity_relation', chunk)
        for row in output.get('event_entity') or []:
            description, entities = row.get('Event'), row.get('Entity')
            if description and entities:
                eid = event(description, chunk)
                for name in entities:
                    relation(eid, 'participant', entity(name, chunk), 'event_participant', chunk)
        for row in output.get('event_relation') or []:
            head, label, tail = row.get('Head'), row.get('Relation'), row.get('Tail')
            if head and label and tail:
                relation(event(head, chunk), label, event(tail, chunk), 'event_relation', chunk)
    for collection, kind in ((graph.entities, 'entity_mention_edge'), (graph.events, 'event_mention_edge')):
        for node, obj in collection.items():
            for chunk in obj.source_chunks:
                relation(chunk, 'mention', node, kind)
    return graph
