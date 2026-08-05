import os
import random
from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np
import pandas as pd
import torch
import tqdm.auto as tqdm
import transformers
from torch.utils.data import DataLoader

from Dataset.radgenome_dataset_test import RadGenomeDataset_Test
from Model.alter import ALTER
from args.test_radgenome.defaults import DataArguments, ModelArguments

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


@dataclass
class DataCollator(object):
    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        (
            acc_nums,
            lang_xs,
            vision_xs,
            prior_images,
            prior_vision_xs,
            mask_xs,
            prior_mask_xs,
            region2areas,
            questions,
            gt_combined_reports,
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
                "region2area",
                "question",
                "gt_combined_report",
                "prior_input_ids",
                "prior_attention_mask",
                "has_prior",
            )
        )

        lang_xs = torch.stack(lang_xs, dim=0)
        prior_images = torch.stack(prior_images, dim=0)
        prior_input_ids = torch.stack(prior_input_ids, dim=0)
        prior_attention_masks = torch.stack(prior_attention_masks, dim=0)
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
                    vision_temp[area].append(vision_xs[i][area])
                    mask_temp[area].append(mask_xs[i][area])
                    flag = True
                else:
                    vision_temp[area].append(torch.zeros(vision_shape))
                    mask_temp[area].append(torch.zeros(mask_shape))

                if area in prior_vision_xs[i]:
                    prior_vision_temp[area].append(prior_vision_xs[i][area])
                    prior_mask_temp[area].append(prior_mask_xs[i][area])
                else:
                    prior_vision_temp[area].append(torch.zeros(vision_shape))
                    prior_mask_temp[area].append(torch.zeros(mask_shape))
            if not flag:
                useless_regions.append(area)

        images = torch.cat([vision["image"].unsqueeze(0) for vision in vision_xs], dim=0)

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

        batch = dict(
            acc_num=acc_nums,
            lang_x=lang_xs,
            vision_x=vision_xs,
            prior_image=prior_images,
            prior_vision_x=prior_vision_xs,
            mask_x=mask_xs,
            prior_mask_x=prior_mask_xs,
            region2area=region2areas,
            question=questions,
            gt_combined_report=gt_combined_reports,
            prior_input_ids=prior_input_ids,
            prior_attention_mask=prior_attention_masks,
            has_prior=has_prior,
        )

        # ICF: stack per-class progression labels when present.
        if all("progression" in inst for inst in instances):
            batch["progression"] = torch.stack(
                [inst["progression"] for inst in instances], dim=0
            )
        return batch


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


setup_seed(20)


def main():
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments))
    model_args, data_args = parser.parse_args_into_dataclasses()
    print(model_args.ckpt_path)

    # Shard support: --shard_id 0 --num_shards 3
    shard_id = getattr(data_args, "shard_id", 0)
    num_shards = getattr(data_args, "num_shards", 1)

    # Each shard writes to its own result file to avoid concurrent write conflicts
    if num_shards > 1:
        base, ext = os.path.splitext(data_args.result_path)
        shard_result_path = f"{base}_shard{shard_id}of{num_shards}{ext}"
    else:
        shard_result_path = data_args.result_path

    if os.path.exists(shard_result_path):
        df = pd.read_csv(shard_result_path)
        inferenced_id = df["AccNum"].tolist()
    else:
        df = pd.DataFrame(columns=["AccNum", "Question", "GT_combined_report", "Pred_combined_report"])
        df.to_csv(shard_result_path, index=False)
        inferenced_id = []

    print("Setup Data")
    test_dataset = RadGenomeDataset_Test(
        text_tokenizer=model_args.tokenizer_path,
        data_root=data_args.data_root,
        mask_folder=data_args.mask_folder,
        csv_file=data_args.report_file,
        case_file=data_args.case_file,
        reports_root=data_args.reports_root,
        history_tokenizer=data_args.history_tokenizer_path,
        cache_dir=data_args.monai_cache_dir,
        inferenced_id=inferenced_id,
        region_num=(34 if getattr(model_args, "use_mgtdt", True) else 33),
    )

    # Split dataset across shards
    if num_shards > 1:
        all_indices = list(range(len(test_dataset)))
        shard_indices = all_indices[shard_id::num_shards]
        from torch.utils.data import Subset
        test_dataset = Subset(test_dataset, shard_indices)
        print(f"Shard {shard_id}/{num_shards}: {len(shard_indices)} samples")

    test_dataloader = DataLoader(
        test_dataset,
        batch_size=1,
        num_workers=4,
        prefetch_factor=2,
        pin_memory=True,
        sampler=None,
        shuffle=False,
        collate_fn=DataCollator(),
        drop_last=False,
    )

    print("Setup Model")
    model = ALTER(
        text_tokenizer_path=model_args.tokenizer_path,
        lang_model_path=model_args.lang_encoder_path,
        pretrained_visual_encoder=model_args.pretrained_visual_encoder,
        pretrained_adapter=model_args.pretrained_adapter,
        history_text_model_path=model_args.history_text_model_path,
        history_text_trainable=model_args.history_text_trainable,
        feature_cache_dir=model_args.feature_cache_dir,
        use_mgtdt=getattr(model_args, "use_mgtdt", True),
        rta_mode=getattr(model_args, "rta_mode", "cross_attn"),
        deg_mode=getattr(model_args, "deg_mode", "explicit_token"),
        use_icf=getattr(model_args, "use_icf", True),
        icf_n_soft=getattr(model_args, "icf_n_soft", 4),
        icf_gamma_init=getattr(model_args, "icf_gamma_init", 0.0),
        use_progression=getattr(model_args, "use_progression", True),
        progression_gamma_init=getattr(model_args, "progression_gamma_init", 0.0),
        use_visual_progression=getattr(model_args, "use_visual_progression", True),
        visual_progression_gamma_init=getattr(model_args, "visual_progression_gamma_init", 0.0),
    )

    ckpt_path = model_args.ckpt_path
    if ckpt_path.endswith(".safetensors"):
        from safetensors.torch import load_file as safetensors_load
        ckpt = safetensors_load(ckpt_path, device="cpu")
    else:
        ckpt = torch.load(ckpt_path, map_location="cpu")
    load_result = model.load_state_dict(ckpt, strict=False)
    # Surface missing/unexpected keys so strict=False cannot silently drop
    # weights (icf_status_head in particular).
    missing_keys = list(getattr(load_result, "missing_keys", []) or [])
    unexpected_keys = list(getattr(load_result, "unexpected_keys", []) or [])
    print(f"[load_state_dict] missing_keys={len(missing_keys)} unexpected_keys={len(unexpected_keys)}")
    if missing_keys:
        print("[load_state_dict] missing_keys sample:", missing_keys[:20])
    if unexpected_keys:
        print("[load_state_dict] unexpected_keys sample:", unexpected_keys[:20])
    if getattr(model_args, "use_icf", False):
        # If icf_status_head appears as unexpected, the model was built without
        # ICF and those checkpoint weights would be discarded silently.
        unexpected_ebpt = [k for k in unexpected_keys if "icf_status_head" in k]
        assert not unexpected_ebpt, (
            f"use_icf=True but icf_status_head.* landed in unexpected_keys; weights silently dropped: {unexpected_ebpt[:10]}"
        )
        # Also confirm the head was actually constructed, otherwise inference
        # would never inject the status prompt.
        assert getattr(model, "icf_status_head", None) is not None, "use_icf=True but model.icf_status_head was not constructed"
    print("load ckpt")
    model = model.cuda().bfloat16()  # keep BF16 consistent with training
    print("model to cuda")
    model.eval()

    for sample in tqdm.tqdm(test_dataloader):
        acc_num = sample["acc_num"][0]
        question = sample["question"][0]
        lang_x = sample["lang_x"].cuda()
        vision_x = {area: tensor.cuda() for area, tensor in sample["vision_x"].items()}
        prior_image = sample["prior_image"].cuda()
        prior_vision_x = {area: tensor.cuda() for area, tensor in sample["prior_vision_x"].items()}
        mask_x = {area: tensor.cuda() for area, tensor in sample["mask_x"].items()}
        prior_mask_x = {area: tensor.cuda() for area, tensor in sample["prior_mask_x"].items()}
        region2area = sample["region2area"]
        gt_combined_report = sample["gt_combined_report"][0]
        prior_input_ids = sample["prior_input_ids"].cuda()
        prior_attention_mask = sample["prior_attention_mask"].cuda()
        has_prior = sample["has_prior"].cuda()

        progression = sample.get("progression")
        if progression is not None:
            progression = progression.cuda()

        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred_combined_reports = model.generate(
                lang_x,
                vision_x,
                mask_x,
                region2area,
                prior_image=prior_image,
                prior_vision_x=prior_vision_x,
                prior_mask_x=prior_mask_x,
                prior_input_ids=prior_input_ids,
                prior_attention_mask=prior_attention_mask,
                has_prior=has_prior,

                progression=progression,
            )
        pred_combined_report = pred_combined_reports[0]

        del lang_x, vision_x, prior_image, prior_vision_x, mask_x, prior_mask_x
        del prior_input_ids, prior_attention_mask, has_prior, pred_combined_reports
        torch.cuda.empty_cache()

        print("AccNum: ", acc_num)
        print("GT_report: ", gt_combined_report)
        print("Pred_report: ", pred_combined_report)

        new_data = pd.DataFrame(
            [[acc_num, question, gt_combined_report, pred_combined_report]],
            columns=["AccNum", "Question", "GT_combined_report", "Pred_combined_report"],
        )
        new_data.to_csv(shard_result_path, mode="a", header=False, index=False)


if __name__ == "__main__":
    main()
