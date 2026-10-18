"""Both historical sign-F1 and an explicitly versioned fingerspelling diagnostic."""
import re
from collections import Counter
import sacrebleu
from .legacy.sign_selection import lexical_core, sign_selection_f1


def core_fs_v2(token):
    t = token
    while re.match(r'^\([^)]*\)', t): t = re.sub(r'^\([^)]*\)', '', t)
    t = re.sub(r':[a-z](?:/[a-z])*$', '', t)
    m = re.fullmatch(r'(?:ns-|#)*fs-([A-Za-z]+(?:-[A-Za-z]+)*)', t)
    return m.group(1).replace('-', '').upper() if m else lexical_core(token)


def sentence_f1(hypothesis, reference, core=core_fs_v2):
    h = Counter(c for t in hypothesis.split() if (c := core(t)))
    r = Counter(c for t in reference.split() if (c := core(t)))
    n = sum(h.values()) + sum(r.values())
    return 2 * sum((h & r).values()) / n if n else 0.0


def score(hypotheses, references):
    if len(hypotheses) != len(references) or not references:
        raise ValueError('Nonempty aligned predictions and references required')
    legacy = sign_selection_f1(hypotheses, references)
    b = sacrebleu.metrics.BLEU(tokenize='none'); result = b.corpus_score(hypotheses, [references])
    return {'n': len(references), 'bleu4': result.score / 100,
            'bleu_signature': str(b.get_signature()),
            'chrf': sacrebleu.corpus_chrf(hypotheses, [references]).score / 100,
            'sign_f1': legacy['f1'], 'sign_precision': legacy['precision'], 'sign_recall': legacy['recall'],
            'sign_f1_fs_v2': sum(sentence_f1(h, r) for h, r in zip(hypotheses, references)) / len(references)}
