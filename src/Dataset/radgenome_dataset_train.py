import glob
import os
import pickle
import random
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


class RadGenomeDataset_Train(PersistentDataset):
    def __init__(
        self,
        text_tokenizer,
        data_root,
        mask_folder,
        csv_file,
        cache_dir,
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
        vit_cache_dir=None,                # NEW: if set, return 4D pre-extracted ViT features
        abnormality_label_csv=None,        # NEW: CT-RATE multi_abnormality CSV path
        use_icf=False,                    # NEW (): emit abnormality_status_text for ICF prompt injection
    ):
        self.vit_cache_dir = vit_cache_dir
        self.abnormality_label_csv = abnormality_label_csv
        self.use_icf = use_icf
        self.abnormality_labels_df = None
        self.abnormality_label_columns = None
        if abnormality_label_csv and os.path.exists(abnormality_label_csv):
            df = pd.read_csv(abnormality_label_csv)
            self.abnormality_label_columns = [c for c in df.columns if c != "VolumeName"]
            self.abnormality_labels_df = df.set_index("VolumeName")
            print(f"  loaded {len(self.abnormality_labels_df)} abnormality labels ({len(self.abnormality_label_columns)} classes)")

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
        self.case_file = case_file or os.path.join(data_root, "radgenome_files", "train_case_disorders.csv")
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
        report_file = os.path.join(self.reports_root, "train_reports.csv")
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

    def _has_region_supervision(self, volumename):
        if volumename not in self.accession_to_sentences:
            return False
        mask_dir = self._resolve_mask_dir(volumename)
        if not os.path.isdir(mask_dir):
            return False
        for region in REGIONS:
            if region not in self.accession_to_sentences[volumename]:
                continue
            if os.path.exists(os.path.join(mask_dir, region + ".nii.gz")):
                return True
        return False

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
        import hashlib
        current_file_dir = os.path.dirname(os.path.abspath(__file__))
        # The cache key includes the key path arguments so a data change cannot
        # silently reuse a stale cache.
        cache_key = hashlib.md5(f"{self.case_file}|{self.data_root}|{self.mask_folder}".encode()).hexdigest()[:8]
        cache_file = os.path.join(current_file_dir, f"train_temporal_samples_{cache_key}.pkl")
        if os.path.exists(cache_file):
            with open(cache_file, "rb") as f:
                samples = pickle.load(f)
            print("Number of samples: ", len(samples))
            return samples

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
                if not self._has_region_supervision(current_volumename):
                    continue
                current_img_path = self._resolve_volume_path(current_volumename)
                if not os.path.exists(current_img_path):
                    continue

                prior_scan = scans[idx - 1] if idx > 0 else None
                prior_volumename = ""
                has_prior = False
                if prior_scan is not None:
                    candidate_prior = prior_scan["volumename"]
                    if os.path.exists(self._resolve_volume_path(candidate_prior)):
                        prior_volumename = candidate_prior
                        has_prior = True
                samples.append(
                    {
                        "patient_id": patient_id,
                        "current_volumename": current_volumename,
                        "prior_volumename": prior_volumename,
                        "has_prior": has_prior,
                    }
                )
                self.paths.append(current_img_path)

        with open(cache_file, "wb") as file_obj:
            pickle.dump(samples, file_obj)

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
            mask_img = mask_img.clone()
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
            region_reports[region] = region_map[region]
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
        shuffled_areas = list(region_reports.keys())
        random.shuffle(shuffled_areas)
        for i in range(len(shuffled_areas)):
            region2area[i] = shuffled_areas[i]

        instruction = (
            "Given the provided global and regional information from this CT scan, please generate a comprehensive "
            "medical report for each region. First, identify the anatomical area corresponding to each region, then "
            "provide detailed information about these anatomical structures and any abnormalities that are essential. "
            "You can refer to the global information as the context and take it as a supplement when generating each "
            "region report."
        )
        # ICF: status is NO LONGER prepended to the instruction here.
        # Root-cause fix (dual-CLI confirmed): dataset-side prepend put status at a
        # different sequence position than inference, making it OOD noise. Status is
        # now injected by the model as a continuous soft-prompt (ALTER.ICFSoftPrompt)
        # at a single FIXED position shared by train forward and generate.
        # abnormality_labels are still passed through (see below) for the soft-prompt's
        # scheduled sampling.
        prompt = self.text_add_region_tokens(instruction, num_regions=len(region2area))
        prompt = self.text_add_image_tokens(prompt)

        combined_report = ""
        for i in range(len(region2area)):
            area = region2area[i]
            combined_report = combined_report + "The region " + str(i) + " is " + area + ": " + region_reports[area] + " "

        self.text_tokenizer.padding_side = "right"
        text_tensor = self.text_tokenizer(
            prompt + " " + combined_report,
            max_length=self.max_seq,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        text_input = text_tensor["input_ids"][0]
        attention_mask = text_tensor["attention_mask"][0]
        del text_tensor

        valid_length = int(torch.sum(attention_mask).item())
        if valid_length < text_input.numel():
            text_input[valid_length] = self.text_tokenizer.eos_token_id

        prompt_tensor = self.text_tokenizer(
            prompt,
            max_length=self.max_seq,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        prompt_length = int(torch.sum(prompt_tensor["attention_mask"][0]).item())
        del prompt_tensor

        label = text_input.clone()
        label[label == self.text_tokenizer.pad_token_id] = -100
        label[label >= self.voc_size] = -100
        label[:prompt_length] = -100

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

        result = {
            "lang_x": text_input,
            "vision_x": mask_img_tensors,
            "prior_image": prior_image,
            "prior_vision_x": prior_vision_x,
            "mask_x": mask_tensors,
            "prior_mask_x": prior_mask_tensors,
            "region2area": region2area,
            "attention_mask": attention_mask,
            "label": label,
            "prior_input_ids": prior_text_tensor["input_ids"][0],
            "prior_attention_mask": prior_text_tensor["attention_mask"][0],
            "has_prior": sample["has_prior"],
            "current_volumename": current_volumename,
            "prior_volumename": prior_volumename,
        }

        # NEW: swap raw CT tensors with pre-extracted ViT features (4D) when cache available.
        # The model auto-detects 4D vs 6D shape in _encode_volume_tokens.
        if self.vit_cache_dir:
            self._swap_in_cached_features(result, current_volumename, prior_volumename, sample["has_prior"])

        # NEW: attach 18-class abnormality labels for auxiliary BCE loss.
        if self.abnormality_labels_df is not None:
            result["abnormality_labels"] = self._lookup_abnormality_labels(current_volumename)
            # ICF: per-class longitudinal progression (B,18) {0..3}.
            result["progression"] = self._lookup_progression(
                current_volumename, prior_volumename, sample["has_prior"]
            )

        # attach status text for ICF teacher-forcing prompt injection.
        # Only emitted when use_icf=True and labels are present.
        if self.use_icf and self.abnormality_labels_df is not None and "abnormality_labels" in result:
            result["abnormality_status_text"] = self._build_status_text(result["abnormality_labels"])

        return result

    def _swap_in_cached_features(self, result, current_volumename, prior_volumename, has_prior):
        """Replace raw CT tensors with cached ViT outputs.

        Shape convention (mirrors how raw CT is shaped pre-collator):
          raw CT:        (1, 3, H, W, D) = 5D per-sample → collator → (B, 1, 3, H, W, D) = 6D
          pre-extracted: (1, V, D)       = 3D per-sample → collator → (B, 1, V, D)       = 4D

        ALL-OR-NOTHING: if global cache is missing, keep all raw CT (no mixed 3D/5D).
        """
        cur_stem = current_volumename.replace(".nii.gz", "")
        cur_dir = os.path.join(self.vit_cache_dir, "train", cur_stem)

        # All-or-nothing: bail out if global cache missing
        global_path = os.path.join(cur_dir, "global.pt")
        if not os.path.exists(global_path):
            return  # fall back to raw CT for entire sample

        def _load_3d(path):
            """Load cached (V, D) → return (1, V, D) FP32 tensor, or None if empty/missing.

            We load as fp32 to match the original raw CT pipeline (which uses fp32 inputs
            that HF Trainer autocasts to bf16). Storage stays bf16 on disk; only the in-memory
            copy is fp32. This avoids dtype mismatch with collator's torch.zeros fallback.
            """
            if not os.path.exists(path):
                return None
            feat = torch.load(path, map_location="cpu", weights_only=False)
            if isinstance(feat, dict) and feat.get("empty"):
                return None
            return feat.unsqueeze(0).float()  # (V, D) -> (1, V, D) fp32

        # Global current image
        f = _load_3d(os.path.join(cur_dir, "global.pt"))
        if f is not None:
            result["vision_x"]["image"] = f

        # Per-region tensors
        ZERO_3D = torch.zeros(1, 1024, 768, dtype=torch.float32)
        for region_key in [k for k in result["vision_x"] if k != "image"]:
            safe_name = region_key.replace(" ", "_")
            f = _load_3d(os.path.join(cur_dir, f"region_{safe_name}.pt"))
            if f is not None:
                result["vision_x"][region_key] = f
            else:
                # cache file marked empty or missing — preserve "absent" via zeros
                result["vision_x"][region_key] = ZERO_3D.clone()

        # Prior global — always switch to cache-shaped tensor to keep collator stack-compatible
        if has_prior and prior_volumename:
            prior_stem = prior_volumename.replace(".nii.gz", "")
            f = _load_3d(os.path.join(self.vit_cache_dir, "train", prior_stem, "global.pt"))
            if f is not None:
                result["prior_image"] = f
            else:
                result["prior_image"] = ZERO_3D.clone()
        else:
            result["prior_image"] = ZERO_3D.clone()

    def _lookup_abnormality_labels(self, volumename):
        """Return (K,) float tensor of 18 binary labels; missing → all zeros."""
        n = len(self.abnormality_label_columns)
        if volumename in self.abnormality_labels_df.index:
            row = self.abnormality_labels_df.loc[volumename, self.abnormality_label_columns]
            return torch.as_tensor(row.values.astype("float32"))
        return torch.zeros(n, dtype=torch.float32)

    def _label_row_or_none(self, volumename):
        """Return (K,) float labels if volumename is in the label table, else None."""
        if not volumename or volumename not in self.abnormality_labels_df.index:
            return None
        row = self.abnormality_labels_df.loc[volumename, self.abnormality_label_columns]
        return torch.as_tensor(row.values.astype("float32"))

    def _lookup_progression(self, current_volumename, prior_volumename, has_prior):
        """ICF: per-class 4-state longitudinal progression (K,) long {0..3}.

        States: 0 absent, 1 stable, 2 new, 3 resolved (see icf_head.PROGRESSION_STATES).
        Derived purely from the existing predicted-labels CSV (zero new annotation):
        compares prior vs current 18-class presence.

        Graceful degrade (no usable prior → static present-map cur:{0→absent,1→stable}):
          - no_prior sample, or
          - prior volume missing from the label table.
        This keeps the standalone output sensible; the model additionally masks the
        progression term to has_prior rows, so degraded values never leak in.
        """
        from Model.icf_head import derive_progression

        cur = self._lookup_abnormality_labels(current_volumename)       # (K,) {0,1}
        prior = self._label_row_or_none(prior_volumename) if has_prior else None
        if prior is None:
            # Static degrade: present → stable(1), absent → absent(0).
            return (cur > 0.5).long()
        return derive_progression(prior, cur)

    # ICF status word codebook (abbreviated, LLaMA-friendly).
    # Order MUST match abnormality_label_columns (CT-RATE 18-class).
    ICF_STATUS_CODES = (
        "material", "arterial_calc", "cardiomegaly", "pericardial",
        "coronary_calc", "hiatal_hernia", "lymph", "emphysema",
        "atelectasis", "nodule", "opacity", "fibrotic",
        "pleural", "mosaic", "peribronch", "consolidation",
        "bronchiectasis", "septal",
    )

    def _build_status_text(self, labels):
        """Convert 18-bit binary tensor → 'cardiomegaly+, opacity-, ...' string.

        Format: '[STATUS] {code}{+/-}, ... [/STATUS]'  total ~70 LLaMA tokens.
        Used as teacher-forcing prompt prefix in ICF training.
        """
        codes = self.ICF_STATUS_CODES
        if labels.numel() != len(codes):
            # Defensive: mismatch → return empty marker
            return "[STATUS] [/STATUS]"
        parts = [f"{codes[i]}{'+' if labels[i].item() > 0.5 else '-'}" for i in range(len(codes))]
        return "[STATUS] " + ", ".join(parts) + " [/STATUS]"
