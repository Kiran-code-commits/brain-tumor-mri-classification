# Brain tumor MRI classification: MobileNetV2 vs ResNet50

Four-class classification (glioma, meningioma, pituitary tumor, no tumor) with frozen ImageNet backbones and a new classification head, in TensorFlow/Keras.

By Kiran Fatima. This began as a two-person course project with Syeda Arooj Fatima. The revised code, experiments and report are mine.

## Results on the test set (1,600 images, 400 per class)

| Model | Total parameters | Accuracy | Macro F1 |
|---|---|---|---|
| MobileNetV2 | 2.26 M | 84.7% | 0.843 |
| ResNet50 | 23.6 M | 86.9% | 0.866 |

| F1 per class | MobileNetV2 | ResNet50 |
|---|---|---|
| Glioma | 0.786 | 0.799 |
| Meningioma | 0.742 | 0.790 |
| No tumor | 0.935 | 0.938 |
| Pituitary | 0.910 | 0.935 |

ResNet50 is slightly more accurate, while MobileNetV2 is about ten times smaller. For both models the most common error is glioma predicted as meningioma. These are results from a single run.

## Method

- Data: 4,480 training, 1,120 validation and 1,600 test images. The test set is used only for final evaluation.
- Each backbone uses its own `preprocess_input`.
- Augmentation: horizontal flip, zoom 0.2, rotation 10 degrees.
- Head: global average pooling, dropout 0.2, softmax. Adam, class weights, up to 30 epochs with early stopping and learning rate reduction.

## Limitations

- Validation accuracy (about 90%) is higher than test accuracy.
- Grad-CAM maps for MobileNetV2 are diffuse and often highlight areas away from the tumor, so they do not show that the model has learned to locate tumors.
- This is coursework, not a diagnostic tool.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook brain_tumor_classification.ipynb
```

A GPU is recommended. The notebook downloads the [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) through `kagglehub`. The dataset can be updated on Kaggle, so image counts and results may change.
