# tensorflow-100-days-15-tfhub-pretrained-demo

This repository demonstrates how to load a pretrained convolutional neural network model from TensorFlow Hub to perform image inference on a real-world input image. It is Project 15 of a 100-day TensorFlow coding challenge.

## Description
Deep learning models are expensive and time-consuming to train from scratch. Pretrained models (transfer learning) allow developers to reuse feature extractors trained on massive datasets (such as ImageNet) to make predictions or adapt models to new classification domains.

In this project:
1. **Pretrained Model Loading**: Loads a standard MobileNetV2 classification network from `tfhub.dev` using `hub.KerasLayer`.
2. **Dynamic Asset Loading**: Downloads a high-quality classification sample (Giant Panda) from Wikimedia Commons and caches it locally, along with the corresponding 1001-class ImageNet labels mapping.
3. **Inference Execution**: Preprocesses the image (resizing to $224 \times 224$ and scaling pixels to `[0.0, 1.0]`), feeds it to the classifier model, and applies the `Softmax` function to obtain prediction probabilities.
4. **Classification Sorter**: Maps the output logits to the top 5 predicted categories.

## How to Run
1. Ensure dependencies are installed:
   ```bash
   pip install tensorflow tensorflow-hub matplotlib numpy
   ```
2. Run the classification script:
   ```bash
   python main.py
   ```

## Results and Visualizations
Running the script outputs `hub_demo_results.png` which shows:
- **Left Panel**: The classified image (Giant Panda) labeled with the top prediction and confidence percentage.
- **Right Panel**: A horizontal bar chart presenting the top 5 predicted ImageNet categories and their corresponding model probabilities.

The model correctly classifies the test image as `giant panda` with extremely high confidence (~91%+).

![Classification Results](hub_demo_results.png)

## Tags
`tensorflow2` `tensorflow-hub` `pretrained-models` `mobilenet-v2` `inference` `computer-vision` `keras` `100-days-of-code` `python`
