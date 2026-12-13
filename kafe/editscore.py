"""EditScore-7B (Qwen2.5-VL-7B + EditScore LoRA, arXiv 2509.23909) as a batched in-process reward.

EditScore shows the VLM the source image, the edited image and the instruction and parses a JSON answer with two integer
scores, instruction following and minimal over-editing. The paper's reward uses the first. EditScore's own Qwen backend
scores one pair per generate call; this wrapper batches many pairs into one left-padded generate call and decodes greedily,
so the reward carries no sampling noise. Prompts and the JSON parser are EditScore's own (third_party/EditScore).
"""
from __future__ import annotations

import importlib.util
import os

import numpy as np
import torch

_ES = os.path.join(os.path.dirname(__file__), "..", "third_party", "EditScore")   # EditScore's own prompts and parser


def _load(name):
    spec = importlib.util.spec_from_file_location(f"_editscore_{name}", os.path.join(_ES, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _template(prompt: str, n_images: int) -> str:
    # EditScore's chat template (numbered images; transformers' template drops the vision ids)
    t = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
    t += "".join(f"<img{i}>: <|vision_start|><|image_pad|><|vision_end|>" for i in range(1, n_images + 1))
    return t + f"{prompt}<|im_end|>\n<|im_start|>assistant\n"


class EditScorer:
    def __init__(self, base: str = "Qwen/Qwen2.5-VL-7B-Instruct", lora: str = "EditScore/EditScore-7B", device="cuda",
                 score_range: int = 25, batch_size: int = 16, max_new_tokens: int = 256, max_pixels: int = 512 * 512):
        from peft import PeftModel
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        prompts, parser = _load("vie_prompts"), _load("json_parser")
        self.parse = parser.parse_vlm_output_to_dict
        self.range, self.bs, self.max_new, self.device = score_range, batch_size, max_new_tokens, torch.device(device)
        ctx = prompts._context_no_delimit_reasoning_first
        self.prompt = "\n".join([ctx, prompts._prompts_0shot_two_image_edit_rule,
                                    prompts._prompts_0shot_tie_rule_SC.replace("10", str(score_range))])
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(base, torch_dtype=torch.bfloat16)
        model = PeftModel.from_pretrained(model, lora).merge_and_unload()
        self.model = model.eval().requires_grad_(False).to(self.device)
        self.proc = AutoProcessor.from_pretrained(base, min_pixels=256 * 28 * 28 // 4, max_pixels=max_pixels)
        self.proc.tokenizer.padding_side = "left"
        self.n_parse_fail = 0

    def _gen(self, texts, images):
        enc = self.proc(text=texts, images=images, padding=True, return_tensors="pt").to(self.device)
        out = self.model.generate(**enc, max_new_tokens=self.max_new, do_sample=False)
        return self.proc.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def _scores(self, text, n):
        s = self.parse(text).get("score", [])
        try:
            s = [float(v) for v in s][:n]
        except (TypeError, ValueError):
            s = []
        if len(s) < n or any(not (0 <= v <= self.range) for v in s):
            self.n_parse_fail += 1
            s = [self.range / 2] * n                                    # EditScore's own fallback
        return [v / (self.range / 10) for v in s]

    @torch.no_grad()
    def follow(self, sources, edits, instructions) -> np.ndarray:
        """Instruction-following score in [0, 10]. sources, edits: lists of PIL images; instructions: list of str."""
        raw = []
        for i in range(0, len(edits), self.bs):
            j = slice(i, i + self.bs)
            raw += self._gen([_template(self.prompt.replace("<instruction>", ins), 2) for ins in instructions[j]],
                             [im.convert("RGB") for pair in zip(sources[j], edits[j]) for im in pair])
        return np.array([self._scores(r, 2)[0] for r in raw])

    def park(self, on_gpu: bool):
        """Moves the scorer off the GPU while the policy trains and back before sampling."""
        self.model.to(self.device if on_gpu else "cpu")
        if not on_gpu:
            torch.cuda.empty_cache()
