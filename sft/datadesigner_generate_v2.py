#!/usr/bin/env python3
"""NeMo Data Designer pipeline: generate grounded closed-book QA pairs from the annual report.

Model endpoint: OpenCode Go (OpenAI-compatible) -> deepseek-v4.1-flash (DeepSeek V4.1 Flash 1214)
Requires env OPENCODE_API_KEY (never hard-code it).

Usage:
  .tools/dd-venv/bin/python sft/datadesigner_generate.py --preview 2
  .tools/dd-venv/bin/python sft/datadesigner_generate.py --num-records 492 --out sft/dd_artifacts
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

import data_designer.config as dd
from data_designer.interface import DataDesigner

ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / "sft" / "dd_seeds_v2.parquet"
DEFAULT_ART = ROOT / "sft" / "dd_artifacts_v2"

ENDPOINT = "https://opencode.ai/inference/go/openai/v1"
MODEL_ID = "deepseek-v4.1-flash"
PROVIDER = "opencode-go"


class QuestionAnswer(BaseModel):
    question: str = Field(..., description="A fully self-contained question about a fact in the passage.")
    answer: str = Field(..., description="A short (<=12 words) exact answer supported by the passage.")


class QACheck(BaseModel):
    grounded: Literal["Yes", "No"] = Field(..., description="Is the answer fully supported by the passage?")
    self_contained: Literal["Yes", "No"] = Field(..., description="Does the question make sense without the passage?")
    concise: Literal["Yes", "No"] = Field(..., description="Is the answer short and not yes/no?")
    reason: str = Field(..., description="One short sentence explaining the verdict.")


QA_PROMPT = """You are creating a high-quality closed-book question-answer dataset from the AIA Engineering Limited Annual Report FY 2024-25.

<passage page="{{ page }}">
{{ passage }}
</passage>

Write EXACTLY ONE question-answer pair about a concrete fact stated in this passage.

Focus for this question: {{ focus }}.

Rules:
- The question must be fully self-contained: name the company (AIA Engineering Limited) and the relevant context (statement/note/table/metric) and period (FY 2024-25 or as at 31 March 2025) so it is unambiguous without reading the passage.
- Prefer questions about numbers, percentages, dates, names, roles, policies or short factual items.
- The answer must be short (1-12 words or a number) and directly stated in the passage.
- The answer should appear VERBATIM in the passage where possible; do not compute or paraphrase numerical values.
- Do NOT ask yes/no questions or questions about page numbers, formatting, disclaimers or boilerplate.
- If the passage has no clear, unambiguous factual question, return question "NOT_ANSWERABLE" and answer "".
"""

CHECK_PROMPT = """You are a strict data-quality judge for a closed-book QA dataset.

<passage>
{{ passage }}
</passage>

<question>
{{ question_answer.question }}
</question>

<answer>
{{ question_answer.answer }}
</answer>

Judge the pair:
- grounded = Yes only if the answer is fully and exactly supported by the passage and the question is unambiguous.
- self_contained = Yes only if the question can be understood without the passage (company/context/period named, no vague pronouns like "this passage").
- concise = Yes only if the answer is <= 12 words and not yes/no or "not stated".
Return grounded, self_contained, concise and a short reason.
"""


def build_config(model_alias: str = "deepseek") -> dd.DataDesignerConfigBuilder:
    model_configs = [
        dd.ModelConfig(
            alias=model_alias,
            model=MODEL_ID,
            provider=PROVIDER,
            inference_parameters=dd.ChatCompletionInferenceParams(
                temperature=0.2,
                top_p=0.95,
                max_tokens=2048,
                max_parallel_requests=12,
                timeout=300,
            ),
        )
    ]
    cb = dd.DataDesignerConfigBuilder(model_configs=model_configs)
    cb.with_seed_dataset(dd.LocalFileSeedSource(path=str(SEED)), sampling_strategy=dd.SamplingStrategy.ORDERED)
    cb.add_column(dd.LLMStructuredColumnConfig(
        name="question_answer", model_alias=model_alias, prompt=QA_PROMPT, output_format=QuestionAnswer,
    ))
    cb.add_column(dd.LLMStructuredColumnConfig(
        name="qa_check", model_alias=model_alias, prompt=CHECK_PROMPT, output_format=QACheck,
    ))
    return cb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=int, default=0, help="generate N preview records and exit")
    ap.add_argument("--num-records", type=int, default=492)
    ap.add_argument("--out", type=Path, default=DEFAULT_ART)
    ap.add_argument("--dataset-name", type=str, default="aia_qa_dd_v2")
    args = ap.parse_args()

    api_key = os.environ.get("OPENCODE_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("OPENCODE_API_KEY env var is required")
    session = os.environ.get("OPENCODE_SESSION_ID") or "ses_datadesigner_" + os.urandom(8).hex()
    provider = dd.ModelProvider(
        name=PROVIDER, endpoint=ENDPOINT, provider_type="openai", api_key=api_key,
        extra_headers={"x-opencode-session": session},
    )
    dd_inst = DataDesigner(artifact_path=args.out, model_providers=[provider])
    dd_inst.set_run_config(dd.RunConfig(display_tui=False, disable_early_shutdown=True))
    cb = build_config()
    if args.preview:
        pv = dd_inst.preview(config_builder=cb, num_records=args.preview)
        try:
            pv.display_sample_record()
        except Exception:
            pass
        print(pv.dataset.head(args.preview).to_json(orient="records", force_ascii=False, indent=1))
        return
    results = dd_inst.create(config_builder=cb, num_records=args.num_records, dataset_name=args.dataset_name)
    print("FINAL_DATASET_PATH:", results.artifact_storage.final_dataset_path)


if __name__ == "__main__":
    main()
