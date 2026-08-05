import gc
import math
import os
import random
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
import torch
import transformers
from transformers import Trainer, TrainerCallback


class SharedWeightTrainer(Trainer):
    """Trainer that removes duplicate embedding_layer.weight from state_dict before saving."""

    def _save(self, output_dir=None, state_dict=None):
        if state_dict is None:
            state_dict = self.model.state_dict()
        # embedding_layer.weight is shared with lang_model embed_tokens.weight; drop the duplicate
        state_dict = {k: v for k, v in state_dict.items() if k != "embedding_layer.weight"}
        super()._save(output_dir=output_dir, state_dict=state_dict)

    def _issue_warnings_after_load(self, load_result):
        # ALTER is not a PreTrainedModel and lacks _keys_to_ignore_on_save;
        # embedding_layer.weight is intentionally omitted from checkpoints (shared weight).
        # Patch the attribute temporarily to avoid AttributeError.
        if not hasattr(self.model, "_keys_to_ignore_on_save"):
            self.model._keys_to_ignore_on_save = None
        super()._issue_warnings_after_load(load_result)

from Dataset.radgenome_dataset_train import RadGenomeDataset_Train
from Dataset.radgenome_dataset_test import RadGenomeDataset_Test
from Model.alter import ALTER
from args.train_radgenome.defaults import DataArguments, ModelArguments, TrainingArguments
from training_utils import copy_checkpoint_tree, resolve_resume_checkpoint

REGIONS = [
    "abdomen",
    "bone",
    "breast",
    "esophagus",
    "heart",
    "lung",
    "mediastinum",
    "pleura",
    "thyroid",
    "trachea and bronchie",
]


def to_plain_tensor(value):
    if hasattr(value, "as_tensor"):
        value = value.as_tensor()
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    return torch.as_tensor(value)


@dataclass
class DataCollator(object):
    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        (
            lang_xs,
            vision_xs,
            prior_images,
            prior_vision_xs,
            mask_xs,
            prior_mask_xs,
            region2areas,
            attention_masks,
            labels,
            prior_input_ids,
            prior_attention_masks,
            has_prior,
        ) = tuple(
            [instance[key] for instance in instances]
            for key in (
                "lang_x",
                "vision_x",
                "prior_image",
                "prior_vision_x",
                "mask_x",
                "prior_mask_x",
                "region2area",
                "attention_mask",
                "label",
                "prior_input_ids",
                "prior_attention_mask",
                "has_prior",
            )
        )
        # Optional: abnormality_labels (18-class BCE supervision)
        abnormality_labels = None
        if "abnormality_labels" in instances[0]:
            abnormality_labels = torch.stack([inst["abnormality_labels"] for inst in instances], dim=0)
        # Optional ICF status text (list of str, one per sample)
        abnormality_status_text = None
        if "abnormality_status_text" in instances[0]:
            abnormality_status_text = [inst["abnormality_status_text"] for inst in instances]
        # ICF: Optional per-class progression labels (B, 18) long {0..3}
        progression = None
        if "progression" in instances[0]:
            progression = torch.stack([inst["progression"] for inst in instances], dim=0)

        lang_xs = torch.stack([to_plain_tensor(tensor) for tensor in lang_xs], dim=0)
        attention_masks = torch.stack([to_plain_tensor(tensor) for tensor in attention_masks], dim=0)
        labels = torch.stack([to_plain_tensor(tensor) for tensor in labels], dim=0)
        prior_images = torch.stack([to_plain_tensor(tensor) for tensor in prior_images], dim=0)
        prior_input_ids = torch.stack([to_plain_tensor(tensor) for tensor in prior_input_ids], dim=0)
        prior_attention_masks = torch.stack([to_plain_tensor(tensor) for tensor in prior_attention_masks], dim=0)
        has_prior = torch.tensor(has_prior, dtype=torch.bool)

        vision_temp = {area: [] for area in REGIONS}
        mask_temp = {area: [] for area in REGIONS}
        prior_vision_temp = {area: [] for area in REGIONS}
        prior_mask_temp = {area: [] for area in REGIONS}
        vision_shape = next(iter(vision_xs[0].values())).shape
        mask_shape = next(iter(mask_xs[0].values())).shape

        useless_regions = []
        for area in REGIONS:
            flag = False
            for i in range(len(vision_xs)):
                if area in vision_xs[i]:
                    vision_temp[area].append(to_plain_tensor(vision_xs[i][area]))
                    mask_temp[area].append(to_plain_tensor(mask_xs[i][area]))
                    flag = True
                else:
                    vision_temp[area].append(torch.zeros(vision_shape))
                    mask_temp[area].append(torch.zeros(mask_shape))

                if area in prior_vision_xs[i]:
                    prior_vision_temp[area].append(to_plain_tensor(prior_vision_xs[i][area]))
                    prior_mask_temp[area].append(to_plain_tensor(prior_mask_xs[i][area]))
                else:
                    prior_vision_temp[area].append(torch.zeros(vision_shape))
                    prior_mask_temp[area].append(torch.zeros(mask_shape))
            if not flag:
                useless_regions.append(area)

        images = torch.cat([to_plain_tensor(vision["image"]).unsqueeze(0) for vision in vision_xs], dim=0)

        for area in useless_regions:
            vision_temp.pop(area)
            mask_temp.pop(area)
        useful_regions = list(vision_temp.keys())

        vision_xs = {
            area: torch.cat([tensor.unsqueeze(0) for tensor in vision_temp[area]], dim=0)
            for area in useful_regions
        }
        vision_xs["image"] = images
        mask_xs = {
            area: torch.cat([tensor.unsqueeze(0) for tensor in mask_temp[area]], dim=0)
            for area in useful_regions
        }
        prior_vision_xs = {
            area: torch.cat([tensor.unsqueeze(0) for tensor in prior_vision_temp[area]], dim=0)
            for area in useful_regions
        }
        prior_mask_xs = {
            area: torch.cat([tensor.unsqueeze(0) for tensor in prior_mask_temp[area]], dim=0)
            for area in useful_regions
        }
        del vision_temp, mask_temp, prior_vision_temp, prior_mask_temp

        out = dict(
            lang_x=lang_xs,
            vision_x=vision_xs,
            prior_image=prior_images,
            prior_vision_x=prior_vision_xs,
            mask_x=mask_xs,
            prior_mask_x=prior_mask_xs,
            region2area=region2areas,
            attention_mask=attention_masks,
            labels=labels,
            prior_input_ids=prior_input_ids,
            prior_attention_mask=prior_attention_masks,
            has_prior=has_prior,
        )
        if abnormality_labels is not None:
            out["abnormality_labels"] = abnormality_labels
        if abnormality_status_text is not None:
            out["abnormality_status_text"] = abnormality_status_text
        if progression is not None:
            out["progression"] = progression
        return out


@dataclass
class EvalDataCollator(object):
    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        (
            acc_nums,
            lang_xs,
            vision_xs,
            prior_images,
            prior_vision_xs,
            mask_xs,
            prior_mask_xs,
            questions,
            gt_combined_reports,
            region2areas,
            prior_input_ids,
            prior_attention_masks,
            has_prior,
        ) = tuple(
            [instance[key] for instance in instances]
            for key in (
                "acc_num",
                "lang_x",
                "vision_x",
                "prior_image",
                "prior_vision_x",
                "mask_x",
                "prior_mask_x",
                "question",
                "gt_combined_report",
                "region2area",
                "prior_input_ids",
                "prior_attention_mask",
                "has_prior",
            )
        )

        lang_xs = torch.stack([to_plain_tensor(tensor) for tensor in lang_xs], dim=0)
        prior_images = torch.stack([to_plain_tensor(tensor) for tensor in prior_images], dim=0)
        prior_input_ids = torch.stack([to_plain_tensor(tensor) for tensor in prior_input_ids], dim=0)
        prior_attention_masks = torch.stack([to_plain_tensor(tensor) for tensor in prior_attention_masks], dim=0)
        has_prior = torch.tensor(has_prior, dtype=torch.bool)

        vision_temp = {area: [] for area in REGIONS}
        mask_temp = {area: [] for area in REGIONS}
        prior_vision_temp = {area: [] for area in REGIONS}
        prior_mask_temp = {area: [] for area in REGIONS}
        vision_shape = next(iter(vision_xs[0].values())).shape
        mask_shape = next(iter(mask_xs[0].values())).shape

        useless_regions = []
        for area in REGIONS:
            flag = False
            for i in range(len(vision_xs)):
                if area in vision_xs[i]:
                    vision_temp[area].append(to_plain_tensor(vision_xs[i][area]))
                    mask_temp[area].append(to_plain_tensor(mask_xs[i][area]))
                    flag = True
                else:
                    vision_temp[area].append(torch.zeros(vision_shape))
                    mask_temp[area].append(torch.zeros(mask_shape))

                if area in prior_vision_xs[i]:
                    prior_vision_temp[area].append(to_plain_tensor(prior_vision_xs[i][area]))
                    prior_mask_temp[area].append(to_plain_tensor(prior_mask_xs[i][area]))
                else:
                    prior_vision_temp[area].append(torch.zeros(vision_shape))
                    prior_mask_temp[area].append(torch.zeros(mask_shape))
            if not flag:
                useless_regions.append(area)

        images = torch.cat([to_plain_tensor(vision["image"]).unsqueeze(0) for vision in vision_xs], dim=0)

        for area in useless_regions:
            vision_temp.pop(area)
            mask_temp.pop(area)
        useful_regions = list(vision_temp.keys())

        vision_xs = {
            area: torch.cat([tensor.unsqueeze(0) for tensor in vision_temp[area]], dim=0)
            for area in useful_regions
        }
        vision_xs["image"] = images
        mask_xs = {
            area: torch.cat([tensor.unsqueeze(0) for tensor in mask_temp[area]], dim=0)
            for area in useful_regions
        }
        prior_vision_xs = {
            area: torch.cat([tensor.unsqueeze(0) for tensor in prior_vision_temp[area]], dim=0)
            for area in useful_regions
        }
        prior_mask_xs = {
            area: torch.cat([tensor.unsqueeze(0) for tensor in prior_mask_temp[area]], dim=0)
            for area in useful_regions
        }
        del vision_temp, mask_temp, prior_vision_temp, prior_mask_temp

        out = dict(
            acc_num=acc_nums,
            lang_x=lang_xs,
            vision_x=vision_xs,
            prior_image=prior_images,
            prior_vision_x=prior_vision_xs,
            mask_x=mask_xs,
            prior_mask_x=prior_mask_xs,
            question=questions,
            gt_combined_report=gt_combined_reports,
            region2area=region2areas,
            prior_input_ids=prior_input_ids,
            prior_attention_mask=prior_attention_masks,
            has_prior=has_prior,
        )
        if all("abnormality_labels" in inst for inst in instances):
            out["abnormality_labels"] = torch.stack(
                [to_plain_tensor(inst["abnormality_labels"]) for inst in instances], dim=0
            )
        return out


def _format_seconds(seconds):
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _simple_tokenize(text):
    return re.findall(r"\w+|[^\w\s]", str(text).lower())


def _ngram_counts(tokens, n):
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _compute_bleu_n(prediction, reference, n):
    pred_tokens = _simple_tokenize(prediction)
    ref_tokens = _simple_tokenize(reference)
    if len(pred_tokens) < n:
        return 0.0
    pred_counts = _ngram_counts(pred_tokens, n)
    ref_counts = _ngram_counts(ref_tokens, n)
    overlap = sum(min(count, ref_counts[gram]) for gram, count in pred_counts.items())
    total = sum(pred_counts.values())
    precision = overlap / max(total, 1)
    bp = 1.0 if len(pred_tokens) > len(ref_tokens) else math.exp(1 - len(ref_tokens) / max(len(pred_tokens), 1))
    return bp * precision


def _compute_rouge_n_f1(prediction, reference, n):
    pred_tokens = _simple_tokenize(prediction)
    ref_tokens = _simple_tokenize(reference)
    pred_counts = _ngram_counts(pred_tokens, n)
    ref_counts = _ngram_counts(ref_tokens, n)
    overlap = sum(min(count, ref_counts[gram]) for gram, count in pred_counts.items())
    pred_total = sum(pred_counts.values())
    ref_total = sum(ref_counts.values())
    if pred_total == 0 or ref_total == 0 or overlap == 0:
        return 0.0
    precision = overlap / pred_total
    recall = overlap / ref_total
    return 2 * precision * recall / max(precision + recall, 1e-8)


def _lcs_length(a, b):
    if not a or not b:
        return 0
    dp = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        prev = 0
        for j in range(1, len(b) + 1):
            temp = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = temp
    return dp[-1]


def _compute_rouge_l_f1(prediction, reference):
    pred_tokens = _simple_tokenize(prediction)
    ref_tokens = _simple_tokenize(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0
    lcs = _lcs_length(pred_tokens, ref_tokens)
    precision = lcs / len(pred_tokens)
    recall = lcs / len(ref_tokens)
    if precision == 0 or recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _mean_or_zero(values):
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def compute_sample_metrics(predictions, references):
    bleu_scores = {f"bleu_{n}": [] for n in range(1, 5)}
    rouge_1_scores = []
    rouge_2_scores = []
    rouge_l_scores = []
    for prediction, reference in zip(predictions, references):
        for n in range(1, 5):
            bleu_scores[f"bleu_{n}"].append(_compute_bleu_n(prediction, reference, n))
        rouge_1_scores.append(_compute_rouge_n_f1(prediction, reference, 1))
        rouge_2_scores.append(_compute_rouge_n_f1(prediction, reference, 2))
        rouge_l_scores.append(_compute_rouge_l_f1(prediction, reference))
    return {
        "bleu_1": _mean_or_zero(bleu_scores["bleu_1"]),
        "bleu_2": _mean_or_zero(bleu_scores["bleu_2"]),
        "bleu_3": _mean_or_zero(bleu_scores["bleu_3"]),
        "bleu_4": _mean_or_zero(bleu_scores["bleu_4"]),
        "rouge_1": _mean_or_zero(rouge_1_scores),
        "rouge_2": _mean_or_zero(rouge_2_scores),
        "rouge_l": _mean_or_zero(rouge_l_scores),
    }


def move_to_device(batch, device):
    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    if isinstance(batch, dict):
        return {key: move_to_device(value, device) for key, value in batch.items()}
    if isinstance(batch, list):
        return [move_to_device(value, device) for value in batch]
    if isinstance(batch, tuple):
        return tuple(move_to_device(value, device) for value in batch)
    return batch


def unwrap_model(model):
    while hasattr(model, "module"):
        model = model.module
    return model


def cleanup_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_autocast_context(args):
    use_mixed_precision = args.device.type == "cuda" and (getattr(args, "bf16", False) or getattr(args, "fp16", False))
    if not use_mixed_precision:
        return torch.autocast(device_type="cpu", enabled=False)
    autocast_dtype = torch.bfloat16 if getattr(args, "bf16", False) else torch.float16
    return torch.autocast(device_type=args.device.type, dtype=autocast_dtype)


class StepTimingCallback(TrainerCallback):
    def __init__(self):
        self.start_time = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.start_time = time.time()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_world_process_zero or not logs or self.start_time is None:
            return
        elapsed = time.time() - self.start_time
        max_steps = max(state.max_steps, 1)
        rate = elapsed / max(state.global_step, 1)
        remaining = rate * max(max_steps - state.global_step, 0)
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        log_items = ", ".join(f"{key}={value}" for key, value in logs.items() if isinstance(value, (int, float)))
        print(
            f"[{timestamp}] step={state.global_step}/{max_steps} "
            f"elapsed={_format_seconds(elapsed)} eta={_format_seconds(remaining)} {log_items}"
        )


class MemoryCleanupCallback(TrainerCallback):
    def __init__(self, cleanup_steps=50):
        self.cleanup_steps = cleanup_steps

    def on_step_end(self, args, state, control, **kwargs):
        if self.cleanup_steps > 0 and state.global_step > 0 and state.global_step % self.cleanup_steps == 0:
            cleanup_memory()
        return control

    def on_save(self, args, state, control, **kwargs):
        cleanup_memory()
        return control

    def on_train_end(self, args, state, control, **kwargs):
        cleanup_memory()
        return control


class CheckpointAliasCallback(TrainerCallback):
    def __init__(self):
        self.best_rouge_l: float = 0.0
        self.best_bleu_4: float = 0.0
        self.last_rouge_l: Optional[float] = None
        self.last_bleu_4: Optional[float] = None

    def _combined_score(self, rouge_l, bleu_4):
        return (rouge_l + bleu_4) / 2.0

    def on_save(self, args, state, control, **kwargs):
        if not state.is_world_process_zero or state.global_step <= 0:
            return control

        checkpoint_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        if not os.path.isdir(checkpoint_dir):
            return control

        copy_checkpoint_tree(checkpoint_dir, os.path.join(args.output_dir, "checkpoint-latest"))

        if self.last_rouge_l is not None and self.last_bleu_4 is not None:
            current_score = self._combined_score(self.last_rouge_l, self.last_bleu_4)
            best_score = self._combined_score(self.best_rouge_l, self.best_bleu_4)
            if current_score > best_score:
                self.best_rouge_l = self.last_rouge_l
                self.best_bleu_4 = self.last_bleu_4
                copy_checkpoint_tree(checkpoint_dir, os.path.join(args.output_dir, "checkpoint-best"))
                timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                print(
                    f"[{timestamp}] best_checkpoint step={state.global_step} "
                    f"rouge_l={self.best_rouge_l:.4f} bleu_4={self.best_bleu_4:.4f} "
                    f"combined={current_score:.4f} path={os.path.join(args.output_dir, 'checkpoint-best')}"
                )

        # Delete all numbered checkpoints — keep only checkpoint-best and checkpoint-latest on disk
        import shutil as _shutil
        for entry in os.listdir(args.output_dir):
            if re.fullmatch(r"checkpoint-\d+", entry):
                _shutil.rmtree(os.path.join(args.output_dir, entry), ignore_errors=True)

        return control


class SampleGenerationEvalCallback(TrainerCallback):
    def __init__(self, eval_dataset, eval_collator, sample_size=16, example_count=4):
        self.eval_dataset = eval_dataset
        self.eval_collator = eval_collator
        self.sample_size = sample_size
        self.example_count = example_count
        self._checkpoint_alias_cb = None

    def on_step_end(self, args, state, control, **kwargs):
        if args.eval_steps is None or args.eval_steps <= 0:
            return control
        if state.global_step == 0 or state.global_step % args.eval_steps != 0:
            return control

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()

        if state.is_world_process_zero:
            rouge_l, bleu_4 = self.run_sample_eval(args, state, kwargs["model"])
            # Pass metrics to CheckpointAliasCallback for best-model tracking
            if self._checkpoint_alias_cb is not None:
                self._checkpoint_alias_cb.last_rouge_l = rouge_l
                self._checkpoint_alias_cb.last_bleu_4 = bleu_4

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()
        return control

    def run_sample_eval(self, args, state, model):
        raw_model = unwrap_model(model)
        raw_model.eval()
        cleanup_memory()

        rng = random.Random(42)
        sample_size = min(self.sample_size, len(self.eval_dataset))
        indices = rng.sample(range(len(self.eval_dataset)), sample_size)

        predictions = []
        references = []
        examples = []
        eval_start = time.time()
        try:
            for index_id, idx in enumerate(indices, start=1):
                sample = self.eval_dataset[idx]
                batch = self.eval_collator([sample])
                reference = batch["gt_combined_report"][0]
                acc_num = batch["acc_num"][0]
                batch = move_to_device(batch, args.device)
                with torch.no_grad(), get_autocast_context(args):
                    generated = raw_model.generate(
                        batch["lang_x"],
                        batch["vision_x"],
                        batch["mask_x"],
                        batch["region2area"],
                        prior_image=batch["prior_image"],
                        prior_vision_x=batch["prior_vision_x"],
                        prior_mask_x=batch["prior_mask_x"],
                        prior_input_ids=batch["prior_input_ids"],
                        prior_attention_mask=batch["prior_attention_mask"],
                        has_prior=batch["has_prior"],
                    )[0]
                predictions.append(generated)
                references.append(reference)
                if len(examples) < self.example_count:
                    examples.append(
                        {
                            "acc_num": acc_num,
                            "pred": generated,
                            "ref": reference,
                        }
                    )

                del sample, batch, generated
                cleanup_memory()
        finally:
            cleanup_memory()

        metrics = compute_sample_metrics(predictions, references)
        duration = time.time() - eval_start
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        print(
            f"[{timestamp}] sample_eval step={state.global_step} "
            f"n={sample_size} time={_format_seconds(duration)} "
            f"BLEU-1={metrics['bleu_1']:.4f} BLEU-2={metrics['bleu_2']:.4f} "
            f"BLEU-3={metrics['bleu_3']:.4f} BLEU-4={metrics['bleu_4']:.4f} "
            f"ROUGE-1={metrics['rouge_1']:.4f} ROUGE-2={metrics['rouge_2']:.4f} "
            f"ROUGE-L={metrics['rouge_l']:.4f}"
        )
        for example_id, example in enumerate(examples, start=1):
            print(f"[sample_eval][{example_id}] acc={example['acc_num']}")
            print(f"[sample_eval][{example_id}] pred={example['pred']}")
            print(f"[sample_eval][{example_id}] ref={example['ref']}")

        raw_model.train()
        return metrics["rouge_l"], metrics["bleu_4"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    set_seed(42)
    # Pre-initialize process group with a 6-hour timeout to prevent NCCL watchdog
    # from killing ranks that are waiting for Rank 0 to finish sample-eval inference.
    import datetime
    if torch.distributed.is_available() and not torch.distributed.is_initialized():
        torch.distributed.init_process_group(
            backend="nccl",
            timeout=datetime.timedelta(hours=6),
        )
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    print("Setup Data")
    train_dataset = RadGenomeDataset_Train(
        text_tokenizer=model_args.tokenizer_path,
        data_root=data_args.data_root,
        mask_folder=data_args.mask_folder,
        csv_file=data_args.report_file,
        case_file=data_args.case_file,
        reports_root=data_args.reports_root,
        history_tokenizer=data_args.history_tokenizer_path,
        cache_dir=data_args.monai_cache_dir,
        vit_cache_dir=data_args.vit_cache_dir,
        abnormality_label_csv=data_args.abnormality_label_csv,
        use_icf=data_args.use_icf,
        region_num=(34 if getattr(model_args, "use_mgtdt", True) else 33),
    )
    eval_dataset = RadGenomeDataset_Test(
        text_tokenizer=model_args.tokenizer_path,
        data_root=data_args.data_root,
        mask_folder=os.path.join(data_args.data_root, "valid_region_mask"),
        csv_file=os.path.join(data_args.data_root, "radgenome_files", "validation_region_report.csv"),
        case_file=os.path.join(data_args.data_root, "radgenome_files", "validation_case_disorders.csv"),
        reports_root=data_args.reports_root,
        history_tokenizer=data_args.history_tokenizer_path,
        cache_dir="/tmp/alter_cache_valid",
        inferenced_id=[],
        region_num=(34 if getattr(model_args, "use_mgtdt", True) else 33),
        abnormality_label_csv=(
            data_args.abnormality_label_csv.replace("train_predicted", "valid_predicted")
            if getattr(data_args, "abnormality_label_csv", None) else None
        ),
    )

    print("Setup Model")
    model = ALTER(
        lang_model_path=model_args.lang_encoder_path,
        text_tokenizer_path=model_args.tokenizer_path,
        pretrained_visual_encoder=model_args.pretrained_visual_encoder,
        pretrained_adapter=model_args.pretrained_adapter,
        history_text_model_path=model_args.history_text_model_path,
        history_text_trainable=model_args.history_text_trainable,
        feature_cache_dir=model_args.feature_cache_dir,
        use_mgtdt=getattr(model_args, "use_mgtdt", True),
        rta_mode=getattr(model_args, "rta_mode", "cross_attn"),
        deg_mode=getattr(model_args, "deg_mode", "explicit_token"),
        ce_aux_num_labels=getattr(model_args, "ce_aux_num_labels", 0),
        ce_aux_weight=getattr(model_args, "ce_aux_weight", 0.1),
        use_icf=data_args.use_icf,
        icf_aux_weight=getattr(model_args, "icf_aux_weight", 0.1),
        icf_n_soft=getattr(model_args, "icf_n_soft", 4),
        icf_gamma_init=getattr(model_args, "icf_gamma_init", 0.0),
        icf_ss_gt_prob=getattr(model_args, "icf_ss_gt_prob", 1.0),
        use_progression=getattr(model_args, "use_progression", True),
        progression_gamma_init=getattr(model_args, "progression_gamma_init", 0.0),
        use_visual_progression=getattr(model_args, "use_visual_progression", True),
        visual_progression_gamma_init=getattr(model_args, "visual_progression_gamma_init", 0.0),
    )

    # weights-only init (env ALTER_INIT_WEIGHTS=<ckpt_dir>).
    # Fine-tune from an existing set of weights after changing the module
    # configuration: load weights only (strict=False drops missing/extra
    # modules), start a fresh optimizer, and skip the HF resume path so the
    # optimizer state cannot mismatch. Only applies when output_dir holds no
    # checkpoint, so it never overrides a normal resume.
    _init_w = os.environ.get("ALTER_INIT_WEIGHTS", "").strip()
    if _init_w and resolve_resume_checkpoint(training_args.output_dir) is None:
        from safetensors.torch import load_file as _safe_load
        _sd_path = os.path.join(_init_w, "model.safetensors")
        _sd = _safe_load(_sd_path)
        _missing, _unexpected = model.load_state_dict(_sd, strict=False)
        print(f"[ALTER_INIT_WEIGHTS] loaded {_sd_path} | missing={len(_missing)} unexpected={len(_unexpected)}", flush=True)

    trainer = SharedWeightTrainer(
        model=model,
        train_dataset=train_dataset,
        args=training_args,
        data_collator=DataCollator(),
    )
    checkpoint_alias_cb = CheckpointAliasCallback()
    trainer.add_callback(StepTimingCallback())
    trainer.add_callback(MemoryCleanupCallback(cleanup_steps=50))
    trainer.add_callback(checkpoint_alias_cb)
    eval_cb = SampleGenerationEvalCallback(
        eval_dataset=eval_dataset,
        eval_collator=EvalDataCollator(),
        sample_size=128,
        example_count=4,
    )
    eval_cb._checkpoint_alias_cb = checkpoint_alias_cb
    trainer.add_callback(eval_cb)
    resume_checkpoint = resolve_resume_checkpoint(training_args.output_dir)
    if resume_checkpoint:
        print(f"Resume training from checkpoint: {resume_checkpoint}")
    trainer.train(resume_from_checkpoint=resume_checkpoint)
    trainer.save_state()


if __name__ == "__main__":
    main()
