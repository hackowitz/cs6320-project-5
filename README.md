# CS 6320 Project 5: Scene Recognition with Deep Learning

Classify images from the 15-scene dataset four ways: a small convolutional network
trained from scratch, the same network with data augmentation and dropout, a fine-tuned
AlexNet, and finally without looking at the pixels at all, using only a list of the
objects a frozen detector found in each image.

Some of the material in this project has not been covered in lecture. The notebook is
written to be the reference; read it rather than skimming it.

## Setup

1. Install [Miniconda](https://docs.conda.io/en/latest/miniconda.html) if you do not have
   conda.
2. Create the environment, substituting your OS (`linux`, `mac`, or `win`). On Windows,
   run this from the "Anaconda Prompt"; on macOS and Linux a terminal is fine:
   `conda env create -f proj5_env_<OS>.yml`
3. Activate it: `conda activate proj5`
4. Install the project package from this folder: `pip install -e .`
   If you hit import errors later, run this again; if that does not help, delete the
   environment and recreate it.
5. Unzip the separately distributed 15-scene dataset into this folder so that
   `data/train/` and `data/test/` exist. Start the notebook: `jupyter notebook ./proj5_code/proj5.ipynb`
6. Check your work with the `verify(...)` calls in the notebook, or run the whole suite
   from this folder: `pytest proj5_unit_tests`
7. Build your submission: `python zip_submission.py --uid <your_uid>`, then upload the
   zip to Gradescope.

## What you implement

| File | What goes in it | Points |
| --- | --- | --- |
| `proj5_code/stats_helper.py` | `compute_mean_and_std()` | 4 |
| `proj5_code/image_loader.py` | the `ImageLoader` dataset | 6 |
| `proj5_code/data_transforms.py` | `get_fundamental_transforms()` | 3 |
| `proj5_code/simple_net.py` | `SimpleNet` | 5 |
| `proj5_code/dl_utils.py` | `predict_labels()`, `compute_loss()` | 3 |
| `proj5_code/data_transforms.py` | `get_data_augmentation_transforms()` | 9 |
| `proj5_code/simple_net_dropout.py` | `SimpleNetDropout` | 9 |
| `proj5_code/my_alexnet.py` | `MyAlexNet` | 17 |
| `proj5_code/object_evidence.py` | `iou()`, `merge_duplicates()`, `detections_to_feature()` | 13 |

The four runs are worth 17 points between them. The first three have accuracy thresholds
of 50%, 55% and 85%; the fourth has no threshold, because what it scores is the point of
the question rather than something to tune. The six written questions are worth 14.
`proj5_code/optimizer.py`, `proj5_code/runner.py` and the
lower half of `proj5_code/object_evidence.py` are provided: read them, but you do not need
to change them.

## Runtime

Everything runs on a laptop CPU. On two cores, expect roughly 6 minutes for the Part 1
training run, 8 for Part 2, 9 for Part 3 and 4 for Part 4, plus the extra runs that Q1 asks for. A GPU cuts Part 3 to a couple of minutes and does little for Part 4.
Develop with a small `num_epochs` and leave the full runs until your code passes the unit
tests.

Part 4's cost is almost entirely a single pass of the detector over all 4485 images, at
roughly 50 ms each. The
result is cached to `model_checkpoints/detections.npz`, so you pay for it once; re-running
the cell reloads the cache. There is a `LIMIT_PER_CLASS` switch in that cell for checking
your pipeline on a small subset first.

## Downloads

Part 3 downloads about 240 MB of pretrained AlexNet weights the first time it runs, and
caches them afterwards, so be online for that cell.

Part 4 downloads nothing. Its detector weights (`yolo11n.pt`, about 5 MB) ship inside this
folder, so the project works offline and will still work years from now when the download
URLs have moved. Do not delete that file.

## Notes

- `zip_submission.py` packages `proj5_code/`, which contains both your code and your run
  notebook. Save the notebook with all of its outputs visible before you zip. The dataset,
  the detector weights and the detection cache are not submitted.
- Use relative paths only. Absolute paths will break on the grader's machine.
- Please do not install extra packages: the graders run this exact environment.
