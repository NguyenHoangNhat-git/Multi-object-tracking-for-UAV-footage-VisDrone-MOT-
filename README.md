# Multi-Object Tracking for UAV Footage (VisDrone-MOT)

A reproducible pipeline for detecting and tracking pedestrians and vehicles in drone video: YOLO26n fine-tuned on VisDrone, BoT-SORT with global motion compensation (GMC), evaluated with TrackEval, and exported to ONNX.

The question behind the project: **how well can a nano detector track small objects from a moving drone, and which changes help most?** The full write-up, with experiments, failure analysis and limitations, is in [`report.md`](report.md).

## Key results

Validation split (7 sequences), five classes, identical tracker settings in every run. HOTA per class:

| Setup                                  | Pedestrian |  Car |  Van | End-to-end FPS (GPU) |
| :------------------------------------- | ---------: | ---: | ---: | -------------------: |
| COCO-pretrained YOLO26n + BoT-SORT/GMC |       22.2 | 35.8 |    – |                    – |
| Fine-tuned, input 640 px               |       26.7 | 46.6 | 16.2 |                 23.5 |
| Fine-tuned, input 960 px               |       30.5 | 47.1 | 26.0 |                21.25 |

- Fine-tuning mostly improves **detection** (DetA roughly doubles for pedestrians), not association.
- **GMC** improves association: about +4 AssA and 23% fewer ID switches.
- Running the same weights at 960 px helps small classes at about 10% lower FPS. Training at 960 px improved mAP but not tracking.
- ONNX Runtime was not faster than PyTorch on the RTX 4050 laptop GPU used here (possible cause in the report, section 4g).
- Rare classes (bus: 264, truck: 1,359 validation boxes) give noisy scores, so read results per class.

Hardware: NVIDIA RTX 4050 Laptop GPU (6 GB).

## Repository structure

```
.
├── EDA.ipynb            # dataset exploration
├── util/
│   ├── convert_yolo.py     # VisDrone-MOT -> 5-class YOLO detection dataset
│   ├── run_tracking.py     # detector + tracker on every sequence
│   ├── eval_tracking.py    # TrackEval metrics per class and per sequence
│   ├── diag_counts.py      # predicted vs ground-truth box counts (sanity check)
│   └── benchmark_export.py # speed: PyTorch vs ONNX
├── report.md               # experiments and findings
├── report_imgs/
├── data/                   # original VisDrone-MOT (not in Git)
├── datasets/               # converted YOLO dataset (generated from convert_yolo.py, not in Git)
└── runs/                   # training and tracking outputs
```

## Data

Download [VisDrone-MOT](https://github.com/VisDrone/VisDrone-Dataset) (train, val, test-dev) and place it like this, with the original layout:

```
data/
├── train/{annotations,sequences}/
├── val/{annotations,sequences}/
└── test/{annotations,sequences}/
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
# 1. Install a CUDA build of PyTorch first (command from pytorch.org), then:
pip install ultralytics trackeval opencv-python pandas matplotlib scipy
# 2. Only for ONNX on GPU:
pip uninstall -y onnxruntime onnxruntime-gpu
pip install "onnxruntime-gpu[cuda,cudnn]"
```

Check both before training or benchmarking:

```bash
python -c "import torch; print(torch.cuda.is_available())"
python -c "import onnxruntime as ort; ort.preload_dlls(); print(ort.get_available_providers())"   # needs CUDAExecutionProvider
```

## Usage

Run all commands from the repository root.

```bash
# 1. Convert the data (every 5th frame, ignored regions masked, 5 classes)
python util/convert_yolo.py --src data --out datasets/visdrone5
# optional: smaller copy for faster training at higher resolution
python util/convert_yolo.py --out datasets/visdrone5_1280 --max-side 1280

# 2. Fine-tune the whole network
yolo detect train model=yolo26n.pt data=datasets/visdrone5/data.yaml imgsz=640 epochs=50 batch=16

# 3. Track every validation sequence (low thresholds, see report section 4)
python util/run_tracking.py --name ft_best_lowthr --model runs/detect/train/weights/best.pt \
  --conf 0.05 --high-thresh 0.1 --low-thresh 0.05 --new-thresh 0.1

# 4. Evaluate (HOTA, DetA, AssA, IDF1, MOTA, ID switches)
python util/eval_tracking.py --run runs/track/ft_best_lowthr
python util/diag_counts.py   --run runs/track/ft_best_lowthr

# Ablations: --gmc none, --reid, --tracker bytetrack, --imgsz 960
# COCO baseline (no fine-tuning): add --coco to step 3 and --skip-classes van to step 4

# 5. Export and compare speed
yolo export model=runs/detect/train/weights/best.pt format=onnx imgsz=960
python util/benchmark_export.py --models runs/detect/train/weights/best.pt runs/detect/train/weights/best.onnx --imgsz 960 --device 0
```

Each tracking run writes `runs/track/<name>/` with the predictions, `config.json` (settings and FPS), `results.csv` and `per_sequence.csv`.

## Evaluation protocol in brief

- Each class is evaluated separately, plus a mean over classes (only comparable between runs with the same classes).
- Predictions inside ignored regions, or on objects of classes that are not evaluated, are not counted as errors.
- The tracker is reset for every sequence, and speed includes image loading and tracking.

Details and known pitfalls are in `report.md` (sections 3c and "Problems found").

## Limitations

Single run per setting, only 7 validation sequences with little camera motion, tracker thresholds set by hand, and the test split not used. See `report.md`, section 6.

## Licenses

The detector and trackers come from [Ultralytics](https://github.com/ultralytics/ultralytics), which has its own license terms (AGPL-3.0 or a commercial license; check the current terms before reusing the code or models). The data belongs to the VisDrone authors.
