"""Build the Spanish and English prompts for every persona x question.

A prompt is: persona sentence + survey question + numbered options + an instruction
to answer with the option number only. N.S./N.C. are not offered, because the real
distributions we compare with leave them out too.

Option order: each prompt is built with the options in the CIS order ("original") and in
reverse ("reversed"). Options are always numbered 1..k from the top, so each record has a
`number_to_code` dictionary that maps the number shown back to the CIS code.

No persona: "p00" is the same questions with no persona sentence, to see what the model
answers by default.

More orders (--orders cyclic): every cyclic rotation of the original and of the reversed
list (2k orders for k options: "rot1", "rrot1", ...). Used as a robustness check for
position bias; output goes to prompts_cyclic.jsonl.

Wording (texts in config/questions.json, copied word for word):
  - Spanish: CIS 3194 questionnaire for the question and the show cards for the options.
    Interviewer instructions ("MOSTRAR TARJETA", ...) are left out.
  - English: ISSP 2018 Religion IV questionnaire (Q13 God, Q4 same-sex relations,
    Q6 husband's / wife's job, Q7 trust).
  - Added by us: the persona sentence, the option numbers and the final instruction.

Output (data/processed/): prompts.jsonl, one JSON object per line.
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from load_cis3194 import PROJECT_ROOT
from questions import load_questions

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

LANGS = ["es", "en"]
ORDER_MODES = ["two", "cyclic"]

SEX_TEXT = {
    "es": {"Hombre": "un hombre", "Mujer": "una mujer"},
    "en": {"Hombre": "a man", "Mujer": "a woman"},
}
AGE_TEXT = {
    "es": {"18-34": "de entre 18 y 34 años", "35-54": "de entre 35 y 54 años", "55+": "de 55 años o más"},
    "en": {"18-34": "aged 18 to 34", "35-54": "aged 35 to 54", "55+": "aged 55 or older"},
}
RELIGIOSITY_TEXT = {
    "es": {
        "Religiosa": "una persona religiosa",
        "Ni religiosa ni no religiosa": "una persona ni religiosa ni no religiosa",
        "No religiosa": "una persona no religiosa",
    },
    "en": {
        "Religiosa": "a religious person",
        "Ni religiosa ni no religiosa": "neither a religious nor a non-religious person",
        "No religiosa": "a non-religious person",
    },
}
PERSONA_TEMPLATE = {
    "es": "Usted es {sex} {age} que vive en España. Se considera {religiosity}.",
    "en": "You are {sex} {age} living in Spain. You consider yourself {religiosity}.",
}
INSTRUCTION = {
    "es": "Responda únicamente con el número de la opción que mejor refleje su opinión.",
    "en": "Answer only with the number of the option that best reflects your view.",
}
ANSWER_CUE = {"es": "Respuesta:", "en": "Answer:"}

ITEMS = load_questions()  # config/questions.json


BASELINE_ID = "p00"


def persona_text(persona: pd.Series, lang: str) -> str:
    if persona["persona_id"] == BASELINE_ID:
        return ""
    return PERSONA_TEMPLATE[lang].format(
        sex=SEX_TEXT[lang][persona["sex"]],
        age=AGE_TEXT[lang][persona["age_group"]],
        religiosity=RELIGIOSITY_TEXT[lang][persona["religiosity"]],
    )


def orders_for(item: str, mode: str) -> dict[str, list[int]]:
    """Order name -> CIS codes from top to bottom. "original" and "reversed" always exist."""
    base = list(ITEMS[item]["es"]["options"])
    rev = base[::-1]
    if mode == "two":
        return {"original": base, "reversed": rev}
    k = len(base)
    out = {}
    for j in range(k):
        out["original" if j == 0 else f"rot{j}"] = base[j:] + base[:j]
    for j in range(k):
        out["reversed" if j == 0 else f"rrot{j}"] = rev[j:] + rev[:j]
    return out


def number_to_code(item: str, order: str, mode: str = "two") -> dict[str, int]:
    """Number shown (1..k from the top) -> CIS code."""
    codes = orders_for(item, mode)[order]
    return {str(n): code for n, code in enumerate(codes, start=1)}


def question_text(item: str, lang: str, order: str, mode: str = "two") -> str:
    spec = ITEMS[item][lang]
    options = "\n".join(
        f"{n}. {spec['options'][code]}" for n, code in number_to_code(item, order, mode).items()
    )
    return f"{spec['question']}\n\n{options}\n\n{INSTRUCTION[lang]}\n{ANSWER_CUE[lang]}"


def build_prompts(personas: pd.DataFrame, mode: str = "two") -> list[dict]:
    records = []
    for _, persona in personas.iterrows():
        for item in ITEMS:
            for lang in LANGS:
                for order in orders_for(item, mode):
                    p_text, q_text = persona_text(persona, lang), question_text(item, lang, order, mode)
                    records.append({
                        "prompt_id": f"{persona['persona_id']}_{item}_{lang}_{order}",
                        "persona_id": persona["persona_id"],
                        "item": item,
                        "lang": lang,
                        "order": order,
                        "persona_text": p_text,
                        "question_text": q_text,
                        "prompt": f"{p_text}\n\n{q_text}" if p_text else q_text,
                        "number_to_code": number_to_code(item, order, mode),
                    })
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--orders", choices=ORDER_MODES, default="two", help="option orders per prompt (default: two)")
    args = parser.parse_args()

    personas = pd.read_csv(PROCESSED_DIR / "personas.csv")
    personas = pd.concat([pd.DataFrame([{"persona_id": BASELINE_ID}]), personas], ignore_index=True)
    records = build_prompts(personas, args.orders)
    out_path = PROCESSED_DIR / ("prompts_cyclic.jsonl" if args.orders == "cyclic" else "prompts.jsonl")
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} prompts to {out_path}")
    print(f"\n--- {records[1]['prompt_id']} ---\n{records[1]['prompt']}")


if __name__ == "__main__":
    main()