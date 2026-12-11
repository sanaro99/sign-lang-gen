"""Cross-utterance referents, signing-space choices and directional verbs (design §7.12).

One `Discourse` per stream keeps referent IDs across sentences:
- each confidently identified speaker becomes a referent with a fixed locus (a yaw angle in the
  signing space: positive = toward the signer's left);
- named people from SignIR mentions become third-person referents with their own locus;
- English pronouns resolve to referents when that is unambiguous: I/me/my -> the current speaker,
  you -> the other speaker when exactly two have been heard, he/she/they -> the one third person.
Anything else is recorded in `ambiguous` and left unresolved, never guessed.

Directional verbs take their agent and recipient from SignIR roles when present, otherwise from
a simple English word-order rule (recorded as the basis), and choose the recorded form whose
movement matches: away from the signer, or toward the signer.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

SPEAKER_LOCI = (-25.0, 25.0, -45.0, 45.0)        # first speaker on the signer's right
THIRD_LOCI = (40.0, -40.0, 60.0, -60.0)
FIRST = {"i", "me", "my", "mine", "myself"}
SECOND = {"you", "your", "yours", "yourself"}
THIRD = {"he", "him", "his", "she", "her", "hers", "they", "them", "their"}
# Directional verbs with the recorded forms the motion library has (glosses in the library).
DIRECTIONAL = {"BRING": {"away": "BRING", "toward": "BRING-TO-ME"}}
VERB_WORDS = {"bring": "BRING", "brings": "BRING", "brought": "BRING", "bringing": "BRING"}


@dataclass
class Referent:
    id: str
    label: str
    kind: str                    # "speaker" or "person"
    yaw_deg: float
    first_utterance: str
    speaker: str | None = None

    def to_dict(self) -> dict:
        return {"id": self.id, "label": self.label, "kind": self.kind, "locus": {"yawDeg": self.yaw_deg},
                "firstUtterance": self.first_utterance, **({"speaker": self.speaker} if self.speaker else {})}


@dataclass
class Resolution:
    current: str | None                     # referent id of the current speaker (the signer's "I")
    addressee: str | None
    pronouns: dict[int, str]                # English word index -> referent id
    verbs: list[dict]                       # directional verbs with agent/recipient/form
    ambiguous: list[dict]
    referents: list[dict]


@dataclass
class Discourse:
    referents: dict[str, Referent] = field(default_factory=dict)
    by_speaker: dict[str, str] = field(default_factory=dict)
    by_label: dict[str, str] = field(default_factory=dict)
    last_third: str | None = None

    def _speaker_ref(self, speaker: str, utt: str) -> str:
        if speaker not in self.by_speaker:
            n = len(self.by_speaker)
            rid = f"r{len(self.referents) + 1}"
            self.referents[rid] = Referent(rid, f"speaker {n + 1}", "speaker",
                                           SPEAKER_LOCI[n % len(SPEAKER_LOCI)], utt, speaker)
            self.by_speaker[speaker] = rid
        return self.by_speaker[speaker]

    def _person_ref(self, label: str, utt: str) -> str:
        key = label.lower()
        if key not in self.by_label:
            n = sum(1 for r in self.referents.values() if r.kind == "person")
            rid = f"r{len(self.referents) + 1}"
            self.referents[rid] = Referent(rid, label, "person", THIRD_LOCI[n % len(THIRD_LOCI)], utt)
            self.by_label[key] = rid
        return self.by_label[key]

    def resolve(self, utterance_id: str, words: list[str], speaker: str, speaker_confidence: float,
                signir: dict | None) -> Resolution:
        ambiguous: list[dict] = []
        current = self._speaker_ref(speaker, utterance_id) if speaker_confidence >= 0.5 or not self.by_speaker \
            else self.by_speaker.get(speaker)
        others = [rid for spk, rid in self.by_speaker.items() if spk != speaker]
        addressee = others[0] if len(others) == 1 else None
        graph = (signir or {}).get("graph") or {}
        mention_ref: dict[str, str] = {}
        for m in graph.get("mentions", []):
            if m.get("form") == "name" or m.get("kind") == "person":
                mention_ref[m["id"]] = self._person_ref(m["label"].title(), utterance_id)
        clean = [re.sub(r"[^\w']", "", w.lower()) for w in words]
        pronouns: dict[int, str] = {}
        for i, w in enumerate(clean):
            if w in FIRST and current:
                pronouns[i] = current
            elif w in SECOND:
                if addressee:
                    pronouns[i] = addressee
                else:
                    ambiguous.append({"word": words[i], "index": i, "reason":
                                      "addressee unknown: fewer or more than two speakers heard so far"})
            elif w in THIRD:
                third = [r for r in self.referents.values() if r.kind == "person"]
                if len(third) == 1:
                    pronouns[i] = third[0].id
                else:
                    ambiguous.append({"word": words[i], "index": i,
                                      "reason": f"{len(third)} third-person referents; pronoun not resolved"})
        names = {i: self.by_label[c] for i, c in enumerate(clean) if c in self.by_label}
        verbs = []
        for i, w in enumerate(clean):
            gloss = VERB_WORDS.get(w)
            if not gloss:
                continue
            agent, recipient, basis = self._roles_from_signir(graph, w, mention_ref)
            if agent is None or recipient is None:
                a2, r2 = self._roles_by_order(i, clean, pronouns, names)
                agent, recipient = agent or a2, recipient or r2
                basis = basis + ["english_word_order_rule"] if basis else ["english_word_order_rule"]
            entry = {"verb": gloss, "wordIndex": i, "agent": agent, "recipient": recipient, "basis": basis}
            if agent and recipient:
                entry["form"] = "toward" if recipient == current else "away"
                entry["fromYawDeg"] = 0.0 if agent == current else self.referents[agent].yaw_deg
                entry["toYawDeg"] = 0.0 if recipient == current else self.referents[recipient].yaw_deg
            else:
                ambiguous.append({"word": words[i], "index": i,
                                  "reason": "directional verb without a resolved agent and recipient; citation form used"})
            verbs.append(entry)
        used = set(pronouns.values()) | set(names.values()) | ({current} if current else set())
        if addressee:
            used.add(addressee)
        for v in verbs:
            used |= {x for x in (v.get("agent"), v.get("recipient")) if x}
        return Resolution(current, addressee, pronouns, verbs, ambiguous,
                          [self.referents[r].to_dict() for r in sorted(used)])

    @staticmethod
    def _roles_from_signir(graph: dict, word: str, mention_ref: dict[str, str]):
        for e in graph.get("events", []):
            if e.get("predicate") and word.startswith(e["predicate"][:4]):
                roles = {r["role"]: mention_ref.get(r["mention_id"]) for r in e.get("roles", [])}
                if roles.get("agent") or roles.get("recipient"):
                    return roles.get("agent"), roles.get("recipient"), ["signir_roles"]
                return None, None, ["signir_event_without_person_roles"]
        return None, None, []

    @staticmethod
    def _roles_by_order(i: int, clean: list[str], pronouns: dict[int, str], names: dict[int, str]):
        refs = {**names, **pronouns}
        before = [refs[j] for j in range(i - 1, -1, -1) if j in refs and clean[j] not in ("my", "your", "his", "her", "their")]
        after = [refs[j] for j in range(i + 1, min(len(clean), i + 4)) if j in refs]
        return (before[0] if before else None), (after[0] if after else None)
