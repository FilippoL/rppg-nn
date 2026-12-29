# rppg-nnet: An end to end system for remote Heart Rate detection through spatial-temporal maps.

The project in this repository has been finalised during my final MSc thesis in Artificial Intelligence at Utrecht University, in collaboration with [Teoresi](https://www.teoresigroup.com/).

Status: finished thesis code, not maintained.

## Stack

Python with TensorFlow 2.5, OpenCV and dlib; PyTorch and Weights & Biases are also listed. Exact versions are in `requirements.txt`.

## Layout

| Path | Content |
|---|---|
| `FaceManager/` | face detection, landmarks, pose estimation and stabilisation, with pretrained face models |
| `MapCreator/` | builds the spatial-temporal maps |
| `DatasetGenerators/` | dataset preparation |
| `train.py`, `test.py` | training and evaluation |
| `real_time_evaluate.py` | heart rate from a camera feed |
| `variance_weights/` | precomputed variance weights |

The training data is not included, and `train.py` contains local Windows paths that need editing.

## Download

Clone or download this repository

```bash
git clone git@github.com:FilippoL/rppg-nn.git
```

## Usage

Download the model weights from [here](https://drive.google.com/file/d/1ahb1ULjQ2onkdW_cBcEDCGM_cXW3hzxu/view?usp=sharing).

After having set the right path to the model you should be able to run the real_time_evaluate.py script:

```bash
pip install -r requirements.txt
python real_time_evaluate.py
```

These commands have not been re-verified recently.

## Licence

[GPL-3.0](LICENSE)
