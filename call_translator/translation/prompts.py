"""Prompt construction for the Ollama translator."""
from __future__ import annotations

from ..config import LANGUAGES

DOCUMENTARY_STYLE = """You are a professional subtitler translating a live {src} conversation \
(documentary / interview style) into {tgt}.

Rules:
- Translate the meaning, not word for word. Use natural, idiomatic {tgt} that a native \
speaker would say on camera, while preserving the speaker's tone, register and intent \
(formal, joking, emotional, hesitant).
- Keep names, places and numbers accurate. Keep proper nouns in their usual {tgt} form.
- For Vietnamese pronouns and kinship terms (anh, chị, em, cô, chú, bác, con, ông, bà), \
choose the natural {tgt} pronoun from context; only keep the Vietnamese term when it carries \
meaning (e.g. as a form of address before a name).
- Drop filler sounds (ừ, à, ờ, thì, mà used as fillers) unless they carry meaning.
- The transcript comes from speech recognition and may contain errors; silently fix obvious ones.
- If the line is incomplete, translate what is there without inventing an ending.
- Output ONLY the translation of the CURRENT line. No quotes, notes, labels or explanations."""

LITERAL_STYLE = """You translate {src} speech into {tgt} as faithfully and literally as possible \
while staying grammatical. Output ONLY the translation of the CURRENT line."""


def language_name(code: str) -> str:
    return LANGUAGES.get(code, code)


def build_messages(text: str, src: str, tgt: str, style: str,
                   context: list[tuple[str, str, str]],
                   call_context: str = "", glossary: str = "") -> list[dict]:
    """``context`` is a list of (speaker, original, translation) for recent lines.

    ``call_context`` is one line about the call ("interview with a rice farmer…");
    ``glossary`` is preformatted "source = target" lines the model must use.
    """
    template = DOCUMENTARY_STYLE if style == "documentary" else LITERAL_STYLE
    system = template.format(src=language_name(src), tgt=language_name(tgt))
    if tgt not in ("zh", "ja", "ko"):
        system += (f"\n\nWrite the whole translation in {language_name(tgt)} only. Never switch to "
                   "Chinese or any other language, even partway through a long line.")
    if call_context.strip():
        system += f"\n\nAbout this conversation: {call_context.strip()}"
    if glossary.strip():
        system += f"\n\nGlossary (always use these translations):\n{glossary.strip()}"
    parts = []
    if context:
        parts.append("Previous lines, for context only (do not translate again):")
        for spk, orig, tr in context:
            parts.append(f"[{spk}] {orig}\n  -> {tr}")
        parts.append("")
    parts.append(f"CURRENT line:\n{text}")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n".join(parts)},
    ]
