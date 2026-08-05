import os
from functools import partial

import monai.transforms as transforms
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from monai.data import PersistentDataset
from transformers import AutoTokenizer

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


class RadGenomeDataset_Test(PersistentDataset):
    def __init__(
        self,
        text_tokenizer,
        data_root,
        mask_folder,
        csv_file,
        cache_dir,
        inferenced_id,
        reports_root,
        case_file=None,
        history_tokenizer=None,
        history_max_seq=512,
        max_region_size=10,
        max_img_size=1,
        image_num=32,
        region_num=34,
        max_seq=2048,
        voc_size=32000,

    ):
        self.inferenced_id = inferenced_id
        self.text_tokenizer = AutoTokenizer.from_pretrained(text_tokenizer, trust_remote_code=True)
        self.base_text_vocab_size = len(self.text_tokenizer)
        special_token = {
            "additional_special_tokens": ["<image>", "</image>", "<region>", "</region>"]
        }

        self.image_padding_tokens = []
        for i in range(max_img_size):
            image_padding_token = ""
            for j in range(image_num):
                image_token = "<image" + str(i * image_num + j) + ">"
                image_padding_token = image_padding_token + image_token
                special_token["additional_special_tokens"].append(image_token)
            self.image_padding_tokens.append(image_padding_token)

        self.region_padding_tokens = []
        for i in range(max_region_size):
            region_padding_tokens = ""
            for j in range(region_num):
                region_token = "<region" + str(i * region_num + j) + ">"
                region_padding_tokens = region_padding_tokens + region_token
                special_token["additional_special_tokens"].append(region_token)
            self.region_padding_tokens.append(region_padding_tokens)

        self.text_tokenizer.add_special_tokens(special_token)
        self.text_tokenizer.pad_token_id = 0
        self.text_tokenizer.bos_token_id = 1
        self.text_tokenizer.eos_token_id = 2

        history_tokenizer = history_tokenizer or text_tokenizer
        self.history_tokenizer = AutoTokenizer.from_pretrained(history_tokenizer, trust_remote_code=True)
        if self.history_tokenizer.pad_token is None:
            self.history_tokenizer.pad_token = (
                self.history_tokenizer.eos_token if self.history_tokenizer.eos_token else "[PAD]"
            )

        self.voc_size = max(voc_size, self.base_text_vocab_size)
        self.max_seq = max_seq
        self.history_max_seq = history_max_seq
        self.data_root = data_root
        self.mask_folder = mask_folder
        self.reports_root = reports_root
        self.case_file = case_file or os.path.join(data_root, "radgenome_files", "validation_case_disorders.csv")
        self.accession_to_sentences = self.load_accession_sentences(csv_file)
        self.case_disorders = pd.read_csv(self.case_file)
        self.report_df = self.load_temporal_reports()
        self.paths = []
        self.samples = self.prepare_samples()
        self.target_size = (256, 256, 64)

        def threshold(x):
            return x > -1000

        self.region_transform = transforms.Compose(
            [
                transforms.CropForeground(select_fn=threshold),
                transforms.Resize(spatial_size=self.target_size),
                transforms.ToTensor(),
            ]
        )
        self.image_transform = transforms.Compose(
            [
                transforms.CropForegroundd(keys=["img", "seg"], source_key="img", select_fn=threshold),
                transforms.Resized(keys=["img", "seg"], spatial_size=self.target_size),
                transforms.ToTensord(keys=["img", "seg"]),
            ]
        )
        self.full_image_transform = transforms.Compose(
            [
                transforms.CropForeground(select_fn=threshold),
                transforms.Resize(spatial_size=self.target_size),
                transforms.ToTensor(),
            ]
        )
        self.mask_img_to_tensor = partial(
            self.mask_nii_img_to_tensor,
            region_transform=self.region_transform,
            image_transform=self.image_transform,
        )
        super().__init__(data=self.samples, transform=None, cache_dir=cache_dir)

    def load_accession_sentences(self, csv_file):
        df = pd.read_csv(csv_file)
        df_grouped = df.groupby("Volumename")

        accession_to_sentences = {}
        for accession, group in df_grouped:
            sentences = {}
            for _, row in group.iterrows():
                if pd.isna(row["Anatomy"]):
                    continue
                sentences[row["Anatomy"]] = str(row["Sentence"])
            accession_to_sentences[accession] = sentences
        return accession_to_sentences

    def load_temporal_reports(self):
        report_file = os.path.join(self.reports_root, "validation_reports.csv")
        if not os.path.exists(report_file):
            return None
        return pd.read_csv(report_file)

    def _resolve_volume_path(self, volumename):
        parts = volumename.replace(".nii.gz", "").split("_")
        split_prefix = parts[0]
        patient_id = parts[1]
        timepoint = parts[2]

        preprocessed_dir_map = {
            "train": "train_preprocessed",
            "valid": "valid_preprocessed",
            "test": "test_preprocessed",
        }
        patient_dir = f"{split_prefix}_{patient_id}"
        study_dir = f"{split_prefix}_{patient_id}{timepoint}"
        preprocessed_dir = preprocessed_dir_map.get(split_prefix, f"{split_prefix}_preprocessed")
        return os.path.join(
            self.data_root,
            preprocessed_dir,
            patient_dir,
            study_dir,
            volumename,
        )

    def _resolve_mask_dir(self, volumename):
        volume_name = volumename.split(".")[0]
        return os.path.join(self.mask_folder, "seg_" + volume_name)

    def _lookup_report(self, volumename):
        if self.report_df is None or not volumename:
            return ""
        volume_col = "VolumeName" if "VolumeName" in self.report_df.columns else "Volumename"
        rows = self.report_df[self.report_df[volume_col] == volumename]
        if len(rows) == 0:
            return ""
        findings = str(rows["Findings_EN"].iloc[0]) if "Findings_EN" in rows.columns else ""
        impressions = str(rows["Impressions_EN"].iloc[0]) if "Impressions_EN" in rows.columns else ""
        parts = [part.strip() for part in [findings, impressions] if part and part != "nan"]
        return " ".join(parts).strip()

    def prepare_samples(self):
        patient_groups = {}
        for _, row in self.case_disorders.iterrows():
            volumename = row["Volumename"]
            parts = volumename.replace(".nii.gz", "").split("_")
            patient_id = parts[1]
            timepoint = parts[2]
            patient_groups.setdefault(patient_id, []).append(
                {
                    "volumename": volumename,
                    "timepoint": timepoint,
                }
            )

        samples = []
        for patient_id, scans in patient_groups.items():
            scans = sorted(scans, key=lambda x: int(x["timepoint"]) if x["timepoint"].isdigit() else x["timepoint"])
            for idx, current_scan in enumerate(scans):
                current_volumename = current_scan["volumename"]
                if current_volumename not in self.accession_to_sentences:
                    continue
                current_img_path = self._resolve_volume_path(current_volumename)
                if not os.path.exists(current_img_path):
                    continue

                mask_dir = self._resolve_mask_dir(current_volumename)
                if not os.path.isdir(mask_dir):
                    continue

                prior_scan = scans[idx - 1] if idx > 0 else None
                prior_volumename = ""
                has_prior = False
                if prior_scan is not None:
                    candidate_prior = prior_scan["volumename"]
                    if os.path.exists(self._resolve_volume_path(candidate_prior)):
                        prior_volumename = candidate_prior
                        has_prior = True
                if current_volumename in self.inferenced_id:
                    continue

                samples.append(
                    {
                        "patient_id": patient_id,
                        "current_volumename": current_volumename,
                        "prior_volumename": prior_volumename,
                        "has_prior": has_prior,
                    }
                )
                self.paths.append(current_img_path)

        print("Number of samples: ", len(samples))
        return samples

    def __len__(self):
        return len(self.samples)

    def mask_nii_img_to_tensor(self, img_path, mask_paths, region_transform, image_transform):
        _nib_img = nib.load(img_path, mmap=False)
        img_arr = np.array(_nib_img.dataobj, dtype=np.float32)
        del _nib_img
        img_data = torch.from_numpy(img_arr)
        del img_arr

        mask_img_tensors = {}
        masks = []
        mask_keys = []
        for key, mask_path in mask_paths.items():
            _nib_mask = nib.load(mask_path, mmap=False)
            mask_arr = np.array(_nib_mask.dataobj, dtype=np.float32)
            del _nib_mask
            mask_data = torch.from_numpy(mask_arr)
            del mask_arr
            masks.append(mask_data)
            mask_keys.append(key)

            if torch.sum(mask_data) == 0:
                continue

            mask_img = img_data * mask_data
            mask_img[mask_data == 0] = -1024
            mask_img = mask_img.unsqueeze(0)

            tensor = region_transform(mask_img)
            del mask_img
            hu_min, hu_max = -1000, 200
            tensor = torch.clamp(tensor, hu_min, hu_max)
            tensor = (((tensor + 400) / 600)).float()
            tensor = tensor.repeat(3, 1, 1, 1)
            tensor = tensor.unsqueeze(0)
            mask_img_tensors[key] = tensor

        if not mask_img_tensors:
            raise RuntimeError(f"No valid region mask tensor produced for {img_path}")

        img_data = img_data.unsqueeze(0)
        masks_data = torch.stack(masks, dim=0)
        del masks
        tensors = image_transform({"img": img_data, "seg": masks_data})
        del img_data, masks_data

        hu_min, hu_max = -1000, 200
        img_tensor = tensors["img"]
        img_tensor = torch.clamp(img_tensor, hu_min, hu_max)
        img_tensor = (((img_tensor + 400) / 600)).float()
        img_tensor = img_tensor.repeat(3, 1, 1, 1)
        img_tensor = img_tensor.unsqueeze(0)
        mask_img_tensors["image"] = img_tensor

        masks_tensor = tensors["seg"]
        mask_tensors = {}
        for i, key in enumerate(mask_keys):
            mask_tensors[key] = masks_tensor[i].unsqueeze(0)
        del tensors

        return mask_img_tensors, mask_tensors

    def nii_img_to_tensor(self, img_path):
        _nib_img = nib.load(img_path, mmap=False)
        img_arr = np.array(_nib_img.dataobj, dtype=np.float32)
        del _nib_img
        img_data = torch.from_numpy(img_arr).unsqueeze(0)
        del img_arr
        tensor = self.full_image_transform(img_data)
        del img_data
        tensor = torch.clamp(tensor, -1000, 200)
        tensor = (((tensor + 400) / 600)).float()
        tensor = tensor.repeat(3, 1, 1, 1)
        return tensor.unsqueeze(0)

    def build_region_inputs(self, volumename):
        img_file = self._resolve_volume_path(volumename)
        region_reports = {}
        mask_files = {}
        region_map = self.accession_to_sentences.get(volumename, {})
        mask_dir = self._resolve_mask_dir(volumename)
        for region in REGIONS:
            if region not in region_map:
                continue
            mask_file = os.path.join(mask_dir, region + ".nii.gz")
            if not os.path.exists(mask_file):
                continue
            region_reports[region] = region_map.get(region, "")
            mask_files[region] = mask_file

        if not mask_files:
            image_tensor = self.nii_img_to_tensor(img_file)
            mask_img_tensors, mask_tensors = {"image": image_tensor}, {}
        else:
            mask_img_tensors, mask_tensors = self.mask_img_to_tensor(img_file, mask_files)
            for key in list(region_reports.keys()):
                if key not in mask_img_tensors:
                    region_reports.pop(key)

        return region_reports, mask_img_tensors, mask_tensors

    def text_add_image_tokens(self, text):
        text = "<image>" + self.image_padding_tokens[0] + "</image>" + ". " + text
        text = "The global information is provided as the context: " + text
        return text

    def text_add_region_tokens(self, text, num_regions):
        region_text = ""
        for i in range(num_regions):
            region_text = region_text + "The region " + str(i) + " is " + "<region>" + self.region_padding_tokens[i] + "</region>. "
        text = region_text + text
        return text


    def __getitem__(self, index):
        sample = self.data[index]
        current_volumename = sample["current_volumename"]
        prior_volumename = sample["prior_volumename"]
        region_reports, mask_img_tensors, mask_tensors = self.build_region_inputs(current_volumename)

        region2area = {}
        ordered_areas = [region for region in REGIONS if region in region_reports]
        for i in range(len(ordered_areas)):
            region2area[i] = ordered_areas[i]

        instruction = (
            "Given the provided global and regional information from this CT scan, please generate a comprehensive "
            "medical report for each region. First, identify the anatomical area corresponding to each region, then "
            "provide detailed information about these anatomical structures and any abnormalities that are essential. "
            "You can refer to the global information as the context and take it as a supplement when generating each "
            "region report."
        )
        prompt = self.text_add_region_tokens(instruction, num_regions=len(region2area))
        prompt = self.text_add_image_tokens(prompt)

        combined_report = ""
        for i in range(len(region2area)):
            area = region2area[i]
            combined_report = combined_report + "The region " + str(i) + " is " + area + ": " + region_reports[area] + " "

        text_tensor = self.text_tokenizer(
            prompt,
            max_length=self.max_seq,
            truncation=True,
            return_tensors="pt",
        )
        text_input = text_tensor["input_ids"][0]
        del text_tensor

        if sample["has_prior"]:
            prior_img_path = self._resolve_volume_path(prior_volumename)
            prior_image = self.nii_img_to_tensor(prior_img_path)
            prior_report = self._lookup_report(prior_volumename)
        else:
            prior_image = torch.zeros_like(mask_img_tensors["image"])
            prior_report = ""

        prior_vision_x = {}
        prior_mask_tensors = {}

        prior_text_tensor = self.history_tokenizer(
            prior_report,
            max_length=self.history_max_seq,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        out = {
            "acc_num": current_volumename,
            "lang_x": text_input,
            "vision_x": mask_img_tensors,
            "prior_image": prior_image,
            "prior_vision_x": prior_vision_x,
            "mask_x": mask_tensors,
            "prior_mask_x": prior_mask_tensors,
            "region2area": region2area,
            "question": prompt,
            "gt_combined_report": combined_report,
            "prior_input_ids": prior_text_tensor["input_ids"][0],
            "prior_attention_mask": prior_text_tensor["attention_mask"][0],
            "has_prior": sample["has_prior"],
        }
        return out
