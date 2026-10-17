"""Message assembly: a global dictionary always precedes all examples."""
from .dictionary import render_dictionary

CONDITIONS = {
    'A': {'selection': 'retrieval', 'k': 50, 'prompt': 'current', 'dictionary': False},
    'B': {'selection': 'retrieval', 'k': 50, 'prompt': 'current', 'dictionary': True},
    'C': {'selection': 'retrieval', 'k': 50, 'prompt': 'minimal', 'dictionary': False},
    'D': {'selection': 'retrieval', 'k': 50, 'prompt': 'minimal', 'dictionary': True},
    **{f'static8_{i}': {'selection': 'static', 'k': 8, 'prompt': 'current', 'dictionary': False, 'set_seed': i} for i in (1, 2, 3)},
    'static50': {'selection': 'static', 'k': 50, 'prompt': 'current', 'dictionary': False, 'set_seed': 7},
    'fullpool': {'selection': 'full', 'k': None, 'prompt': 'minimal', 'dictionary': True},
}


def format_shots(examples):
    return '\n\n'.join(f"English: {e['text']}\nGloss: {e['gloss']}" for e in examples)


def build_messages(text, examples, dictionary, prompt_text, messages_mode=False):
    system = prompt_text
    if dictionary is not None:
        system += '\n\nVocabulary dictionary (all entries, prepared ASLLRP notation):\n' + render_dictionary(dictionary)
        system += '\nUse these lexical signs with the indexing/agreement forms illustrated in the examples. Productive fs-X-X fingerspelling remains permitted for out-of-vocabulary words.'
    messages = [{'role': 'system', 'content': system}]
    parts = []
    if messages_mode:
        for start in range(0, len(examples), 200):
            messages.append({'role': 'assistant', 'content': format_shots(examples[start:start+200])})
    else:
        parts.append('### Examples\n' + format_shots(examples))
    if dictionary is not None:
        parts.append('Restrict lexical gloss choices to the provided vocabulary and its permitted structural forms; fingerspell out-of-vocabulary words.')
    parts.append(f'### Translate this sentence\nEnglish: {text}\nGloss:')
    messages.append({'role': 'user', 'content': '\n\n'.join(parts)})
    return messages
