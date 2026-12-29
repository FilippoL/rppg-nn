# rppg-nnet: An end to end system for remote Heart Rate detection through spatial-temporal maps.

The project in this repository has been finalised during my final MSc thesis in Artificial Intelligence at Utrecht University, in collaboration with [Teoresi](https://www.teoresigroup.com/).

It estimates heart rate without contact, from video of a face: the face is detected and stabilised, turned into spatial-temporal maps, and a neural network predicts the heart rate from them.

Status: finished thesis code (2021 to early 2022), not maintained.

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

## Usage

Download the model weights from [here](https://drive.google.com/file/d/1ahb1ULjQ2onkdW_cBcEDCGM_cXW3hzxu/view?usp=sharing).

Set the model path in `real_time_evaluate.py`, then run it (it uses the default camera):

```bash
pip install -r requirements.txt
python real_time_evaluate.py
```

These commands have not been re-verified recently.

## Licence

[GPL-3.0](LICENSE)
