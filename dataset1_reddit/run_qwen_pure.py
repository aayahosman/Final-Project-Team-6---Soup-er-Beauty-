import json
import pandas as pd
from typing import Literal
from pydantic import BaseModel, Field
from vllm import LLM, SamplingParams
from vllm.sampling_params import GuidedDecodingParams

# 1. Define independent classification schema
class PureQwenCoding(BaseModel):
    is_beauty_discourse: bool = Field(
        description="True if the comment substantively discusses physical appearance, beauty standards, lookism, plastic surgery, makeup, or body image; False otherwise."
    )
    primary_focus: Literal[
        "Not_Applicable",
        "Actor_Appearance_Gossip",
        "Societal_Lookism_Critique",
        "Character_Plot_Discussion",
        "Cross_Cultural_Comparison"
    ]
    stance_toward_beauty_norms: Literal[
        "Not_Applicable",
        "Critical_or_Feminist",
        "Reinforcing_or_Objectifying",
        "Empathetic_to_Suffering",
        "Neutral_or_Descriptive"
    ]
    mentions_cosmetic_surgery: bool = Field(
        description="True if plastic surgery or cosmetic procedures are explicitly mentioned."
    )

# 2. Load unbiased input data (Qwen sees zero LDA information)
df = pd.read_csv("pure_qwen_input_4500.csv")

SYSTEM_PROMPT = (
    "You are a computational social scientist coding Reddit comments about Korean dramas. "
    "Independently determine whether each comment engages with beauty standards, physical appearance, "
    "or lookism, and classify its primary focus and stance. If unrelated to appearance or beauty, "
    "set is_beauty_discourse to false and categorical fields to 'Not_Applicable'."
)

prompts = []
for _, row in df.iterrows():
    year_info = row["year"] if "year" in df.columns and pd.notna(row["year"]) else "Unknown"
    user_msg = (
        f"Drama: {row['drama']} ({row['era']})\n"
        f"Thread Title: {row['thread_title']}\n"
        f"Comment Year: {year_info}\n"
        f"Comment Text: {row['text']}\n\n"
        "Output the structured JSON classification."
    )
    prompts.append(
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

# 3. Initialize vLLM with Qwen2.5-14B-Instruct
llm = LLM(
    model="Qwen/Qwen2.5-14B-Instruct",
    tensor_parallel_size=1,
    max_model_len=2048,
    gpu_memory_utilization=0.90,
)

guided_decoding_params = GuidedDecodingParams(json=PureQwenCoding.model_json_schema())
sampling_params = SamplingParams(
    temperature=0.0,
    max_tokens=256,
    guided_decoding=guided_decoding_params,
)

# 4. Run batch inference and save results
outputs = llm.generate(prompts, sampling_params)

coded_records = []
for out in outputs:
    raw_json = out.outputs[0].text
    try:
        coded_records.append(json.loads(raw_json))
    except Exception as e:
        coded_records.append({"error": str(e), "raw": raw_json})

final_df = pd.concat([df.reset_index(drop=True), pd.DataFrame(coded_records)], axis=1)
final_df.to_csv("pure_qwen_output_4500.csv", index=False, encoding="utf-8-sig")
print("Pure Qwen coding finished! Saved to pure_qwen_output_4500.csv")