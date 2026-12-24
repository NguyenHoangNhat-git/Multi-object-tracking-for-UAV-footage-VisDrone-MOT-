# Multi-object tracking for UAV footage (VisDrone-MOT)

## 1. Goal

Build a reproducible pipeline that detects and tracks pedestrians and vehicles in drone video, and measure what improves it.

**Main question:** how well can a nano model (YOLO26n) with BoT-SORT track small objects from a moving drone, and which changes help most?

Scope: VisDrone-MOT, five classes (`pedestrian`, `car`, `van`, `truck`, `bus`), YOLO26n detector, BoT-SORT with global motion compensation (GMC). Hyperparameters were chosen on the validation split. The test split was not used in this report.

Hardware: NVIDIA RTX 4050 Laptop GPU (6 GB), batch size 1 for all speed measurements.

## Summary of results

All numbers are on the 7 validation sequences, with the same tracker settings in every run.

- **Fine-tuning mainly improves detection.** Mean HOTA over the four classes both models can predict rises from 15.9 (COCO-pretrained) to 26.2; DetA roughly doubles for pedestrians and rises from 20.8 to 34.6 for cars.
- **GMC helps association.** It adds about 2 HOTA points on average (AssA +4, ID switches -23%), consistently across detectors, but its dependence on camera motion could not be established with 7 sequences.
- **Running the same weights at 960 px instead of 640 px improves HOTA from 24.2 to 26.4**, mostly for small classes, for about 10% lower end-to-end FPS (23.5 to 21.25).
- **Training at 960 px gave a better validation mAP but not better tracking**, so the simplest recipe was the most reliable.
- **ONNX Runtime was not faster than PyTorch** on this GPU, probably because the static export pads frames to a full square input (section 4g).

## 2. Dataset and EDA findings

VisDrone-MOT, original train / val / test splits, used as released. The validation split has 7 sequences and 2,846 frames. Ground-truth boxes in validation (ignored regions excluded): 32,404 pedestrian, 31,821 car, 6,842 van, 1,359 truck and 264 bus.

What the exploration (`01_EDA.ipynb`) showed, and corresponding decisions:

| Finding                                                                                                                                | Consequence                                                                                                |
| :------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------- |
| Objects are tiny. At 640 px input, 71% of train pedestrians and 42% of cars are under 16 px.                                           | Detection is the expected bottleneck. Resolution, a P2 head and tiled inference are the first experiments. |
| Strong class imbalance (about 505k car boxes, about 10k buses in train).                                                               | Emphasize metrics per class.                                                                               |
| Annotated _ignored regions_ (crowds that were not labelled one by one) and excluded classes (`people`, `motor`, `bicycle`, ...).       | Mask them in training images; do not count predictions on them as errors in evaluation.                    |
| Around 30 objects per frame on average, up to 122 in one train sequence.                                                               | Measure speed on crowded sequences too.                                                                    |
| Camera motion differs a lot between sequences. In my rough estimate, validation sequences move much less than several train sequences. | Validation may be a weak test of GMC; compare per sequence.                                                |

Note: `pedestrian` means standing or walking people, and `people` covers other poses. They are not merged here.

## 3. Pipeline

### a) Converter

`util/convert_yolo.py` turns VisDrone-MOT train and val into a 5-class YOLO detection dataset:

- every 5th frame is kept (neighbouring frames are almost identical);
- VisDrone categories 1, 4, 5, 6, 9 become classes 0 to 4;
- ignored regions and objects of non-evaluated classes are painted grey, and pixels of labelled objects that a mask covered are restored;
- one preview image per sequence is written to check the labels visually.

Tracking evaluation uses the original, unmasked frames and all frames of each sequence.

### b) Tracking

`util/run_tracking.py` runs a YOLO model and a tracker on each sequence and writes one MOT-style file per sequence, the settings used, and end-to-end FPS (including image loading and tracking). Details that matter:

- A fresh tracker is created for every sequence, and `persist=True` is used (see "Problems found").
- BoT-SORT with GMC (`sparseOptFlow`) is the default. The GMC method, ReID, the tracker type and the tracker thresholds are command-line options, so every experiment is one command.
- Detection confidence is set low (0.05), because trackers use low-score boxes to keep tracks alive.
- Tracker thresholds used in all reported runs unless stated otherwise: `track_high_thresh=0.1`, `track_low_thresh=0.05`, `new_track_thresh=0.1` (defaults are 0.25, 0.1 and 0.25).
- Speed: **23.5 FPS** end to end (GPU, 640 px input, fine-tuned model, 7 validation sequences).

### c) Evaluation protocol (ignored regions, class mapping, stride, confidence, speed measurement)

`util/eval_tracking.py` uses TrackEval (HOTA, DetA, AssA, IDF1, MOTA, ID switches).

- Each class is evaluated separately, and the MEAN row is the average over the evaluated classes (ID switches are summed). **The mean is only comparable between runs that evaluate the same classes.**
- Predictions with more than 50% of their area inside an ignored region are dropped. Predictions that overlap (IoU above 0.5) a ground-truth object of a class that is not evaluated are dropped too.
- The COCO-pretrained baseline cannot predict `van`, so the baseline is evaluated on four classes. COCO `person` is mapped to `pedestrian`, which is only an approximation.
- `util/diag_counts.py` compares predicted and ground-truth box counts per class and sequence. It is a sanity check, not a metric.
- HOTA is roughly the geometric mean of detection quality (DetA) and association quality (AssA). Comparing the two shows whether the detector or the association is the weak part.

## 4. Experiments

### a) Baseline BoT-SORT + GMC (COCO-pretrained YOLO26n, no fine-tuning)

We ran the pretrained YOLO26n with BoT-SORT and GMC on the validation split, with COCO classes mapped to `pedestrian`, `car`, `truck` and `bus`.

First run, with the default Ultralytics tracker thresholds (`runs/track/baseline_botsort_gmc`):

| Class      | HOTA | DetA | AssA | IDF1 | MOTA | IDSW |
| :--------- | ---: | ---: | ---: | ---: | ---: | ---: |
| pedestrian | 23.2 | 15.6 | 34.6 | 25.6 | 17.0 |  105 |
| car        | 36.4 | 21.1 | 63.1 | 37.3 | 19.3 |  109 |

Truck and bus were close to zero, and van cannot be predicted. This run is kept for reference only: the fine-tuned model needed different tracker thresholds (section 4c), so the fair baseline is the one below, with identical thresholds.

Baseline with the same tracker thresholds as the fine-tuned model (`runs/track/baseline_lowthr`):

| Class                |     HOTA |    DetA |     AssA |     IDF1 |    MOTA |    IDSW |
| :------------------- | -------: | ------: | -------: | -------: | ------: | ------: |
| pedestrian           |     22.2 |    14.7 |     33.8 |     23.6 |    15.8 |     154 |
| car                  |     35.8 |    20.8 |     62.2 |     36.7 |    22.9 |      97 |
| truck                |      5.5 |     2.2 |     14.0 |      4.4 |   -16.4 |       0 |
| bus                  |      0.0 |     0.0 |      0.0 |      0.0 |     0.0 |       0 |
| **MEAN (4 classes)** | **15.9** | **9.4** | **27.5** | **16.2** | **5.6** | **251** |

Detection is the weak part: DetA is 14.7 for pedestrians and 20.8 for cars, while AssA is clearly higher. This is the expected result for a COCO-trained nano model at 640 px on tiny drone objects, and it matches the EDA. MOTA is low mainly because of missed objects, not ID switches.

### b) Fine-tune YOLO26n (whole network)

Drone images are quite different from COCO images (top-down view, tiny objects, blur, etc.).

|                   COCO                    |          VisDrone (before resizing)           |
| :---------------------------------------: | :-------------------------------------------: |
| ![COCO](report_imgs/coco2017_preview.jpg) | ![Visdrone](report_imgs/visdrone_preview.png) |

COCO has 80 classes but we only use 5 from VisDrone. Only the final classification layers start from scratch; the whole backbone, neck and head are updated:

```bash
yolo detect train model=yolo26n.pt data=datasets/visdrone5/data.yaml imgsz=640 epochs=50 batch=16
```

Training behaviour (`results.csv`): validation mAP50 peaked early (about 0.31, between epochs 5 and 11) and then declined to about 0.27 while the training loss kept falling and the validation loss stayed flat. More epochs mostly meant overfitting, so `best.pt` comes from an early epoch.

Detection results of `best.pt` on the validation images (`yolo val`):

| Class      | Instances | Precision | Recall | mAP50 | mAP50-95 |
| :--------- | --------: | --------: | -----: | ----: | -------: |
| pedestrian |     6,491 |     0.559 |  0.541 | 0.540 |    0.218 |
| car        |     6,393 |     0.608 |  0.547 | 0.538 |    0.318 |
| van        |     1,371 |     0.577 |  0.151 | 0.238 |    0.127 |
| truck      |       271 |     0.207 |  0.078 | 0.047 |    0.030 |
| bus        |        53 |     0.431 |  0.229 | 0.215 |    0.157 |
| **all**    |    14,579 |     0.476 |  0.309 | 0.316 |    0.170 |

### c) Fine-tuned model with BoT-SORT + GMC

Same tracker settings as the fair baseline (`runs/track/ft_best_lowthr`):

| Class                |     HOTA |     DetA |     AssA |     IDF1 |    MOTA |     IDSW |
| :------------------- | -------: | -------: | -------: | -------: | ------: | -------: |
| pedestrian           |     26.7 |     27.8 |     26.0 |     29.6 |    11.6 |      729 |
| car                  |     46.6 |     34.6 |     63.7 |     53.4 |    26.0 |      282 |
| van                  |     16.2 |     11.2 |     23.6 |     19.3 |     3.6 |      134 |
| truck                |     12.8 |      6.3 |     26.5 |     12.9 |   -24.6 |        1 |
| bus                  |     18.6 |     10.6 |     32.8 |     20.1 |     2.3 |        1 |
| **MEAN (5 classes)** | **24.2** | **18.1** | **34.5** | **27.1** | **3.8** | **1147** |

Comparison on the four classes both models can predict (mean over pedestrian, car, truck, bus):

| Model                    | HOTA | DetA | AssA |
| :----------------------- | ---: | ---: | ---: |
| COCO-pretrained baseline | 15.9 |  9.4 | 27.5 |
| Fine-tuned (`best.pt`)   | 26.2 | 19.8 | 37.3 |

What this shows:

- **Fine-tuning mainly improves detection.** DetA roughly doubles for pedestrians (14.7 to 27.8) and rises from 20.8 to 34.6 for cars. Van and bus become detectable at all, and truck improves from 5.5 to 12.8 HOTA.
- **Association does not improve by itself.** AssA is flat for cars and lower for pedestrians (33.8 to 26.0), and ID switches grow from 251 to 1,147. More small objects are detected, so there are more chances to switch IDs. Pedestrian MOTA also drops (15.8 to 11.6).
- **Rare classes remain weak.** Truck MOTA is -24.6, meaning many more false trucks than real ones (only 1,359 ground-truth trucks).
- Metrics should be read per class. The mean is dominated by the rare, hard classes.

### d) GMC ablation

Same detections and tracker settings, with and without global motion compensation (`--gmc none` vs `sparseOptFlow`).

| Model                  | GMC | HOTA | DetA | AssA | IDF1 | IDSW |
| :--------------------- | :-- | ---: | ---: | ---: | ---: | ---: |
| Baseline (4 classes)   | no  | 14.1 |  8.6 | 24.0 | 13.5 |  353 |
| Baseline (4 classes)   | yes | 15.9 |  9.4 | 27.5 | 16.2 |  251 |
| Fine-tuned (5 classes) | no  | 22.0 | 17.4 | 30.7 | 23.5 | 1498 |
| Fine-tuned (5 classes) | yes | 24.2 | 18.1 | 34.5 | 27.1 | 1147 |

GMC raises AssA by about 4 points on average (5 to 9 for pedestrians and cars) and reduces ID switches by about 23% for the fine-tuned model, while DetA is almost unchanged. This is the expected pattern: GMC corrects motion prediction when the camera moves and does not affect detection. The validation sequences contain little camera motion, so the benefit is probably underestimated.

Per sequence, GMC improves AssA in six of the seven validation sequences for at least one of the two main classes (up to about +19 points). The only sequence without gain is `uav0000268_05773_v`, where the detector finds few of the tiny objects. Larger gains tend to occur in sequences with more camera motion, but the relationship is weak (Spearman ρ = 0.25 between estimated motion and mean AssA gain, 7 sequences, not significant), and one low-motion sequence (`uav0000339_00001_v`) has a large gain. The motion estimate is rough (global image shift between frames, which misses rotation and zoom), so these results show a consistent benefit but do not establish how it depends on camera motion.

### e) Input resolution at inference (no retraining)

Same fine-tuned weights (`best.pt`, trained at 640 px) and tracker settings, run at 640 px and at 960 px.

| Input | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | FPS (GPU) |
| :---- | ---: | ---: | ---: | ---: | ---: | ---: | --------: |
| 640   | 24.2 | 18.1 | 34.5 | 27.1 |  3.8 | 1147 |      23.5 |
| 960   | 26.4 | 19.9 | 36.3 | 30.4 |  0.2 | 1019 |     21.25 |

The larger input mainly helps the small classes (pedestrian HOTA +3.8, van +9.8) and barely changes cars. MOTA falls, probably because more false positives are produced. Bus and truck results change by about ten points (bus -11.7, truck +8.6) but rest on 264 and 1,359 boxes, so the mean over classes is noisy and per-class values are more reliable.

### f) Training at 960 px

To test whether training at a higher resolution helps, YOLO26n was fine-tuned again at `imgsz=960` on a copy of the dataset resized to a maximum side of 1280 px (faster data loading; labels unchanged):

```bash
yolo detect train model=yolo26n.pt data=datasets/visdrone5_1280/data.yaml imgsz=960 epochs=30 patience=10 batch=8 name=ft960
```

Training stopped at epoch 15 (`patience=10`, counted from the best epoch, 5). Validation mAP50 / mAP50-95 of the best epoch was 0.355 / 0.201, against 0.316 / 0.170 for the 640 px model. Validation scores fluctuated by about ±0.02 between epochs, and the learning rate had not decayed when training stopped.

Tracking results with identical tracker settings (all models run at 960 px for the last two rows):

| Model (training px → inference px) | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | HOTA, 3 main classes\* | FPS (GPU) |
| :--------------------------------- | ---: | ---: | ---: | ---: | ---: | ---: | ---------------------: | --------: |
| Fine-tuned 640 → 640               | 24.2 | 18.1 | 34.5 | 27.1 |  3.8 | 1147 |                   29.8 |      23.5 |
| Fine-tuned 640 → 960               | 26.4 | 19.9 | 36.3 | 30.4 |  0.2 | 1019 |                   34.5 |     21.25 |
| Fine-tuned 960 → 960               | 28.1 | 20.6 | 40.2 | 30.4 | -5.2 | 1147 |                   28.5 |      21.8 |

\*Mean over pedestrian, car and van, the classes with more than 6,800 validation boxes each.

Per class (HOTA): pedestrian 23.6, car 44.8, van 17.2, truck 14.8, bus 39.9.

**Result.** A better validation mAP did not translate into better tracking. The five-class mean is highest for the 960 px model, but this comes almost entirely from the bus class (HOTA 39.9, only 264 validation boxes). On the three classes with enough data, the model trained at 960 px (28.5) is below the 640 px model run at 960 px (34.5) and also below the 640 px model run at 640 px (29.8). MOTA is the worst of the three because of many false trucks (truck MOTA -85.4).

**Possible explanations (not tested):**

1. The tracker thresholds were tuned for the first model, and the score distribution of a retrained detector differs.
2. The checkpoint (epoch 5) was chosen from a noisy validation curve, and training stopped before the learning rate decayed.
3. mAP was computed on every 5th frame of masked images, while tracking runs on all unmasked frames.
4. Only one training run per setting was done, so differences of a few HOTA points may not be reproducible.

The practical conclusion is that, within this project, running the 640 px-trained model at 960 px at inference gave the best accuracy for the extra cost, and the simplest recipe was more reliable.

### g) Deployment: ONNX export

The 640-trained detector (`best.pt`) was exported to ONNX at a fixed input size of 960 px:

```bash
yolo export model=runs/detect/train/weights/best.pt format=onnx imgsz=960
```

Detector-only speed (preprocessing + model + postprocessing, no tracker) was measured on 200 validation frames, batch size 1, FP32, on an NVIDIA RTX 4050 laptop GPU after 20 warm-up frames (`util/benchmark_export.py`):

| Runtime             | ms/frame | FPS | Preprocess | Model | Postprocess |
| :------------------ | -------: | --: | ---------: | ----: | ----------: |
| PyTorch             |      5.4 | 186 |        1.5 |   3.5 |         0.2 |
| ONNX Runtime (CUDA) |      7.3 | 138 |        1.8 |   5.0 |         0.3 |

Accuracy and end-to-end speed of the full tracking pipeline (detector + BoT-SORT with GMC, all frames of the 7 validation sequences):

| Runtime(GPU) | HOTA (5 classes) | FPS end to end |
| :----------- | ---------------: | -------------: |
| ONNX Runtime |             25.3 |          19.62 |
| PyTorch      |             26.4 |          21.25 |

On this GPU, ONNX Runtime was about 35% slower than PyTorch for the detector alone, and its HOTA was 1.1 points lower (25.3 against 26.4) although the weights are the same. 

A likely cause, not yet tested: Ultralytics pads each frame only to the nearest multiple of 32 for PyTorch models (a 1080p frame is processed as about 960 × 544), but a static ONNX export always receives a full 960 × 960 square, which is roughly 1.8 times as many pixels and a slightly different input. Exporting with `dynamic=True` would remove this difference and is the first thing to test. In the current setup ONNX therefore does not improve speed, but it makes the model portable to other runtimes and devices. Preprocessing (CPU image resizing) takes about a quarter of the PyTorch detector time.

## 5. Failure analysis

Observations from predicted versus ground-truth box counts (`util/diag_counts.py`, fine-tuned run). These are **hypotheses that still need to be checked** by watching videos and confusion matrices:

- **Vans are under-predicted** (2,129 predicted against 6,842 in ground truth). Probably many are labelled as cars.
- **Pedestrians are over-predicted** in some sequences (for example `uav0000137_00458_v`: 8,110 predicted against 3,792). Riders and people on motorbikes (excluded classes) are a likely cause.
- **`uav0000268_05773_v` is the hardest sequence** (978 frames, the slowest, 3,327 cars predicted against 8,688). It is probably high-altitude footage with tiny objects, which makes it the main case for higher resolution and tiled inference.

## 6. Limitations and next steps

Limitations:

- Tracker thresholds were set by hand and are not tuned. All results are on the validation split, which has only 7 sequences and little camera motion, so differences between settings can be noisy. The test split is not used yet.
- The baseline's COCO-to-VisDrone class mapping is approximate (`person` is not exactly `pedestrian`).
- Masking unlabelled objects in the training images introduces artificial grey patches.
- Single run per setting, no repeated seeds. Checkpoint selection on a noisy validation curve may explain part of the differences between detectors (section 4f).
- Rare classes (bus: 264 boxes, truck: 1,359) make the five-class mean unreliable; the three main classes are more informative.
- Speed was measured on one laptop GPU only, at batch size 1.
- The ONNX comparison used a static, square-padded input, which is not like-for-like with PyTorch (section 4g).

Done in this project: baseline, fine-tuning, GMC ablation, inference resolution, training at 960 px, ONNX export.

Next steps:

1. Re-export ONNX with `dynamic=True` and rerun the benchmark, to check whether the slowdown and the HOTA difference disappear.
2. Detector experiments not done: a P2 detection head and tiled inference (SAHI), each with its speed cost.
3. Tracker ablation not done: ByteTrack, BoT-SORT with ReID and the Ultralytics Tracker, compared per sequence, especially high-motion ones.
4. Retrain with a full learning-rate schedule (no early stopping, evaluate `last.pt`), and tune `new_track_thresh` on validation, then one final run on the test split.
5. Failure analysis: verify the hypotheses in section 5 on videos and confusion matrices, and try one targeted fix.
6. TensorRT export and a small demo (upload a video, get tracked output).

## Note: Problems found

1. **Tracker reset on every frame.** The first baseline gave AssA of 3% and almost 10,000 ID switches, which was implausible. Cause: for a folder of images, Ultralytics resets the tracker whenever the file path changes, so every frame started a new set of IDs. Fixed with `persist=True` and a fresh predictor for each sequence. After the fix, AssA rose to 35% for pedestrians and 63% for cars.
2. **Default tracker thresholds hid most non-pedestrian detections.** The first fine-tuned run seemed _worse_ than the baseline for cars and gave exact zeros for van, truck and bus, although `yolo val` showed reasonable AP for those classes. Comparing predicted and ground-truth counts per class and sequence showed that most vehicle detections never became tracks: BoT-SORT only starts a track from a detection with a score of at least 0.25, and the fine-tuned model's scores for vehicles are lower. Lowering the thresholds restored predictions in the right range (for example 26,047 cars against 31,821 ground-truth boxes).
3. **Unfair comparisons.** The baseline and the fine-tuned model were first compared with different tracker settings, and MEAN rows over different sets of classes. Both were fixed by rerunning the baseline with identical settings and comparing means over the same four classes.
4. **A conclusion drawn too early.** "Fine-tuning made cars worse" was wrong; the pipeline was the cause. Counting per-class predictions before changing the model avoided hours of unnecessary training.
5. **Training silently ran on the CPU.** The first fine-tuning run (50 epochs) took about 19 hours, roughly 22 minutes per epoch, and `nvidia-smi` showed 0% GPU use: PyTorch had been installed without CUDA support. The results of that run are valid, but every speed number from that period was a CPU number. After installing a CUDA build of PyTorch, an epoch took about 2 minutes.
6. **ONNX Runtime silently ran on the CPU.** The CPU build was installed automatically, and Ultralytics reported "CUDA requested" even though the session used `CPUExecutionProvider`. Fixed by uninstalling both ONNX Runtime packages, installing `onnxruntime-gpu` and checking `get_providers()` before benchmarking.