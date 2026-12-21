"""Serve the final Qwen2.5-14B-Instruct prompting configuration on a GPU machine.

Run from the repo after installing requirements-backend.txt. Expose port 7860
through the chosen host's supported public endpoint. No training or evaluation.
"""
import os
from pathlib import Path
import json
import torch
from tqdm.auto import tqdm

assert torch.cuda.is_available(), "A CUDA GPU is required for the evaluated 4-bit setup."
CONFIG_PATH = Path(__file__).resolve().parent / "artifacts" / "model_config.json"
with open(CONFIG_PATH, encoding="utf-8") as f:
    config = json.load(f)
MODEL_ID = config["model"]
assert MODEL_ID == "Qwen/Qwen2.5-14B-Instruct", "Use the final 14B V3 config, not the previous 7B config."
assert config["selected_method"] == "few5_rules" and config["test_questions"] == 500, "Use the final few5_rules config."
label_map = config["label_map"]
labels = list(label_map.values())
intent_definitions = config["intent_definitions"]
BATCH_SIZE = 1
suffix = "\n\nالسؤال: ما الفرق بين القط والنمر؟\nالتصنيف:"
example_prompt = config["example_prompt"]
assert example_prompt.endswith(suffix), "Unexpected saved prompt template."
PREFIX = example_prompt[:-len(suffix)]
print("Loaded:", CONFIG_PATH, "|", MODEL_ID, "|", config["selected_method"])
print("Recorded test accuracy:", config["test_accuracy_pct"], "%")

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.padding_side = "left"
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                           bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
try:
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map="auto", dtype=torch.float16,
                                                 quantization_config=quant)
except TypeError:      # older transformers versions
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map="auto", torch_dtype=torch.float16,
                                                 quantization_config=quant)
model.eval()

letter_ids = []
for code_letter in label_map:
    ids = tokenizer.encode(code_letter, add_special_tokens=False)
    assert len(ids) == 1, f"{code_letter} is not a single token"
    letter_ids.append(ids[0])
letter_ids = torch.tensor(letter_ids)

@torch.inference_mode()
def score_prompts(prompts, batch_size=None, desc="scoring", progress=True):
    """Probabilities (N x 14) of the letters A-N as the model's first answer token."""
    batch_size = batch_size or BATCH_SIZE
    out = []
    for i in tqdm(range(0, len(prompts), batch_size), desc=desc, disable=not progress):
        texts = [tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                               add_generation_prompt=True)
                 for p in prompts[i:i + batch_size]]
        enc = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
        pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)     # correct positions with left padding
        try:
            logits = model(**enc, position_ids=pos, logits_to_keep=1, use_cache=False).logits[:, -1, :]
        except TypeError:
            hidden = model.model(**enc, position_ids=pos, use_cache=False).last_hidden_state[:, -1]
            logits = model.lm_head(hidden)
        chosen = logits[:, letter_ids.to(logits.device)].float()
        out.append(torch.softmax(chosen, dim=-1).cpu())
    return torch.cat(out).numpy()

# ---- Qwen sometimes drifts into Chinese when writing Arabic: ban every CJK / other-script token ----
import re
from transformers import LogitsProcessor, LogitsProcessorList

_FOREIGN = re.compile(r"[\u0400-\u04ff\u0e00-\u0e7f\u3000-\u9fff\uac00-\ud7af\uff00-\uffef]")
banned_ids = [i for i in range(len(tokenizer)) if _FOREIGN.search(tokenizer.decode([i]))]
print("Banned CJK/foreign tokens:", len(banned_ids))

class BanTokens(LogitsProcessor):
    def __init__(self, ids):
        self.ids = torch.tensor(ids, dtype=torch.long)
    def __call__(self, input_ids, scores):
        scores[:, self.ids.to(scores.device)] = -float("inf")
        return scores

ban_foreign = LogitsProcessorList([BanTokens(banned_ids)])
ARABIC_SYSTEM = "أنت مساعد يجيب باللغة العربية الفصحى فقط، ولا تستخدم أي لغة أخرى."

@torch.inference_mode()
def generate_text(prompt, max_new_tokens=48):
    text = tokenizer.apply_chat_template(
        [{"role": "system", "content": ARABIC_SYSTEM}, {"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True)
    enc = tokenizer(text, return_tensors="pt").to(model.device)
    gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                         repetition_penalty=1.1, logits_processor=ban_foreign,
                         pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

print("Model loaded:", MODEL_ID)
def predict_intent(question, method=None):
    prompt = f"{PREFIX}\n\nالسؤال: {question}\nالتصنيف:"
    probs = score_prompts([prompt], batch_size=1, progress=False)[0]
    return labels[int(probs.argmax())], float(probs.max())

def clean_explanation(text, intent):
    """Keep the first line, cut at the first non-Arabic-script character, make sure it is a sentence."""
    text = (text or "").strip().split("\n")[0]
    m = _FOREIGN.search(text)
    if m:
        text = text[:m.start()]
    text = text.strip(" ،,:;-")
    if len(text.split()) < 3:        # empty or too short -> fall back to the intent definition
        return f"لأن السؤال يندرج تحت تصنيف «{intent}»: {intent_definitions[intent]}."
    if not text.endswith((".", "؟", "!")):
        text += "."
    return text

def classify_with_explanation(question):
    question = (question or "").strip()
    if not question:
        return "غير محدد", "برجاء إدخال سؤال."

    intent, confidence = predict_intent(question)

    prompt = (
        f"السؤال: {question}\n"
        f"التصنيف المتوقع: {intent}\n"
        f"معنى التصنيف: {intent_definitions[intent]}\n\n"
        "اكتب جملة عربية واحدة قصيرة (لا تزيد عن 20 كلمة) تبدأ بكلمة \"لأن\" "
        "توضح لماذا ينتمي السؤال إلى هذا التصنيف.\n"
        "اكتب بالعربية فقط، ولا تجب عن السؤال نفسه ولا تكرر هذه التعليمات."
    )
    explanation = clean_explanation(generate_text(prompt), intent)
    return intent, explanation


if __name__ == "__main__":
    import gradio as gr
    demo = gr.Interface(
        fn=classify_with_explanation,
        inputs=gr.Textbox(label="Arabic question", lines=3, max_lines=6),
        outputs=[gr.Textbox(label="Predicted intent"), gr.Textbox(label="Short explanation")],
        api_name="classify",
        title="Arabic Question Intent Classification — GPU Backend"
    )
    demo.queue(default_concurrency_limit=1).launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
        share=False
    )
