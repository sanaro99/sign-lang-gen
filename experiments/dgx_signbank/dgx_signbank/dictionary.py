"""Complete Sign Bank mappings, with the project's Step-2 target normalization."""
import csv
import json
import re
from pathlib import Path
from .legacy.cleaning import clean_gloss
from .storage import file_hash


def build_dictionary(csv_paths, translations_path):
    path = Path(translations_path)
    translations = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(translations, dict) or any(k in translations for k in ('entries', 'vocab', 'meta')):
        raise ValueError('Use the original uncapped translation JSON, not a legacy dictionary artifact')
    entries, vocab = {}, set()
    def add(word, label):
        if not isinstance(word, str) or not isinstance(label, str):
            raise ValueError('Dictionary keys and candidates must be strings')
        word = ' '.join(word.lower().split())
        label = clean_gloss(label.strip())
        if label:
            vocab.add(label)
            if word:
                entries.setdefault(word, set()).add(label)
    for word, labels in translations.items():
        if not isinstance(labels, list):
            raise ValueError('Original translation JSON must map English phrases to lists of glosses')
        for label in labels:
            add(word, label)
    for csv_path in csv_paths:
        with Path(csv_path).open(encoding='utf-8-sig', newline='') as fh:
            reader = csv.DictReader(fh)
            columns = ['main entry gloss label', 'entry/variant gloss label']
            if not set(columns) <= set(reader.fieldnames or []):
                raise ValueError(f'{csv_path}: missing Sign Bank label columns')
            for row in reader:
                for col in columns:
                    label = clean_gloss((row[col] or '').strip())
                    if label:
                        vocab.add(label)
                        # Infer only literal single-word labels. Do not invent compound-head synonyms.
                        bare = re.sub(r'^(?:\([^)]*\))*', '', label)
                        if re.fullmatch(r'[A-Z]+(?:_\d+)?', bare):
                            add(re.sub(r'_\d+$', '', bare).lower(), label)
    if not entries or not vocab:
        raise ValueError('Dictionary is empty')
    return {'entries': {w: sorted(labels) for w, labels in sorted(entries.items())},
            'vocab': sorted(vocab), 'meta': {
                'schema': 'global-signbank-v1', 'candidate_cap': None,
                'normalization': 'project-Step2; preserve phrases and all candidates',
                'sources': {str(Path(p).name): file_hash(p) for p in [*csv_paths, path]},
                'citation': 'Neidle and Metaxas, ASLLRP Sign Bank, Boston and Rutgers Universities',
                'licence': 'Research/education, non-commercial; no redistribution'}}


def render_dictionary(dictionary):
    return json.dumps({'english_to_gloss': dictionary['entries'], 'additional_allowed_glosses': dictionary['vocab']},
                      ensure_ascii=False, separators=(',', ':'))
