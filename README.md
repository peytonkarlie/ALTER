# ALTER: Modeling Longitudinal Changes via Regional Differencing for 3D CT Report Generation


## Overview

Our framework grounds report generation for the current CT examination in the patient's prior study, turning region-level interval evidence into explicit guidance for the language model and outperforming methods that treat each scan in isolation.

<p align="center">
  <img src="./figures/framework.png" alt="ALTER Framework" width="90%"/>
</p>

The core workflow of ALTER consists of three main stages:

### 1. Global Prior Integration
We incorporate the prior CT volume and its report to establish historical context for the current examination. Cross-attention between the current and prior study-level representations produces a history-aware global representation, and a gated residual keeps this branch inactive at initialization so training starts from the single-scan behaviour.

### 2. Regional Proxy Differencing
Each current anatomical region retrieves its own historical proxy from a single shared encoding of the prior volume, rather than comparing against a globally averaged history. The current-minus-proxy difference is compressed into an explicit change token that is appended to the region's feature sequence, giving the decoder localized interval evidence for that region.

### 3. Interval Change Fusion
Interval changes are often distributed across several anatomical regions, which complicates a coherent assessment of the overall longitudinal state. We combine the predicted abnormality states of the current examination with the region-distributed differences from the previous stage and convert the joint representation into change-aware soft prompts prepended to the language model input. When no prior examination exists, the model falls back to single-scan generation.


## Project Structure

```
ALTER/
├── src/
│   ├── Model/
│   │   ├── alter.py                     # Main model
│   │   ├── my_embedding_layer.py        # Visual embedding
│   │   ├── icf_head.py                  # ICF: status head + soft-prompt modules
│   │   ├── global_to_region_proxy.py    # RPD: region-conditioned prior proxy
│   │   ├── delta_token_generator.py     # RPD: change token generator
│   │   ├── gpi.py                       # GPI: global prior integration
│   │   ├── helpers.py                   # Perceiver resampler
│   │   └── vit_3d.py                    # 3D ViT
│   ├── Dataset/
│   │   ├── radgenome_dataset_train.py
│   │   └── radgenome_dataset_test.py
│   ├── train_radgenome.py
│   └── test_radgenome.py
├── configs/
│   ├── train_radgenome/alter.sh         # Training hyperparameters
│   └── test_radgenome/alter.sh          # Inference settings
├── scripts/
│   ├── train_radgenome.sh               # Training launcher
│   └── test_radgenome.sh                # Inference launcher
├── evaluation/                          # NLG / CE / RadGraph / GREEN scripts
├── figures/framework.png
└── requirements.txt
```


## Dataset

[**RadGenome-ChestCT**](https://huggingface.co/datasets/RadGenome/RadGenome-ChestCT) is the primary benchmark. Derived from CT-RATE, it provides anatomical region masks and region-grounded descriptions, which makes it suitable for region-aware report generation and for stratifying results by prior availability. Access requires a PhysioNet data-use agreement.

[**CTRG-Chest-548K**](https://github.com/tangyuhao2016/CTRG) is an independent Chinese-language chest CT corpus used to check robustness across datasets and reporting styles. Its original reports are free-form, so they are processed into anatomy-specific descriptions to match the same regional reporting interface before training and evaluation. No matched prior examination is available under this pairing protocol, so this benchmark measures report quality without historical information.


## Usage

1. **Clone and install**
   ```bash
   git clone https://github.com/your-org/ALTER.git
   cd ALTER
   conda create -n alter python=3.9
   conda activate alter
   pip install -r requirements.txt
   ```

2. **Download pretrained backbone weights**

   - [`RadLLaMA-7b`](https://huggingface.co/StanfordAIMI/RadLLaMA-7b) — language decoder
   - [`RadFM_vit3d.pth`](https://huggingface.co/chaoyi-wu/RadFM) — 3D visual encoder
   - [`RadFM_perceiver_fc.pth`](https://huggingface.co/chaoyi-wu/RadFM) — Perceiver resampler and projection layer
   - [`RadBERT-RoBERTa-4m`](https://huggingface.co/StanfordAIMI/RadBERT-RoBERTa-4m) — prior-report text encoder

3. **Configure paths**

   Set the model weight paths and dataset paths in `configs/train_radgenome/alter.sh` and `configs/test_radgenome/alter.sh`.

4. **Train**
   ```bash
   cd scripts
   ALTER_FORCE_VIT_TRAIN=1 bash train_radgenome.sh alter
   ```

   The trailing `alter` selects `configs/train_radgenome/alter.sh`. `ALTER_FORCE_VIT_TRAIN=1` keeps the frozen ViT in `train()` mode so its features stay consistent with the cached ones.

5. **Inference**
   ```bash
   cd scripts
   bash test_radgenome.sh alter
   ```

   Set `ckpt_path` to the checkpoint you want to evaluate. Generated reports are written to the CSV given by `result_path`.

6. **Evaluate**
   ```bash
   cd evaluation
   # BLEU-4 / METEOR / ROUGE-L / CIDEr
   python eval_rltd.py            --input ../results/alter_radgenome_predictions.csv --output_dir ../results/alter_nlg
   # CE-F1
   python ce_eval_single.py       --csv ../results/alter_radgenome_predictions.csv --save_dir ../results/alter_ce
   # RadGraph F1
   python radgraph_eval_single.py --csv ../results/alter_radgenome_predictions.csv --save_dir ../results/alter_radgraph
   # GREEN
   python green_eval_single.py    --csv ../results/alter_radgenome_predictions.csv --save_dir ../results/alter_green
   ```


## License

This project is released under the Apache License 2.0. Please refer to the [LICENSE](LICENSE) file for details.


## Contact

- GitHub Issues: open an issue in this repository
- Email: [2472127@stu.neu.edu.cn](mailto:2472127@stu.neu.edu.cn)

---

*Last updated: 2026-08-05*
