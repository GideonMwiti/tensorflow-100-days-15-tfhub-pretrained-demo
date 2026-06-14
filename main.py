import os
# Suppress TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
import tf_keras as keras
import matplotlib.pyplot as plt

def main():
    print("====================================================")
    print("Project 15: TensorFlow Hub Pretrained Model Demo")
    print("Goal: Use a pretrained TF Hub model to classify an image")
    print("====================================================\n")

    # 1. Download sample image (Grace Hopper)
    print("Downloading sample image...")
    image_url = "https://storage.googleapis.com/download.tensorflow.org/example_images/grace_hopper.jpg"
    try:
        # Use tf_keras utils to download
        image_path = keras.utils.get_file("grace_hopper.jpg", image_url)
        print(f"Sample image cached at: {image_path}")
    except Exception as e:
        print(f"Failed to download image, using fallback. Error: {e}")
        # Fallback to local creation of a dummy red box
        script_dir = os.path.dirname(os.path.abspath(__file__))
        image_path = os.path.join(script_dir, "fallback_image.jpg")
        img = np.zeros((300, 300, 3), dtype=np.uint8)
        img[50:250, 50:250, 0] = 255  # Red box
        encoded = tf.io.encode_jpeg(img)
        tf.io.write_file(image_path, encoded)
        print(f"Generated fallback dummy image at: {image_path}")

    # 2. Download ImageNet labels list
    print("Downloading ImageNet labels...")
    labels_url = "https://storage.googleapis.com/download.tensorflow.org/data/ImageNetLabels.txt"
    labels_path = keras.utils.get_file("ImageNetLabels.txt", labels_url)
    with open(labels_path, 'r') as f:
        # First label in the list is 'background' (class 0 for 1001-class models)
        imagenet_labels = np.array(f.read().splitlines())
    print(f"Loaded {len(imagenet_labels)} ImageNet classes.\n")

    # 3. Load the preprocessed image
    print("Preprocessing image for MobileNetV2...")
    img_raw = tf.io.read_file(image_path)
    img_tensor = tf.image.decode_jpeg(img_raw, channels=3)
    img_resized = tf.image.resize(img_tensor, [224, 224])
    # Normalize pixel values to [0, 1] range
    img_normalized = img_resized / 255.0
    # Add batch dimension
    img_batch = tf.expand_dims(img_normalized, axis=0)

    # 4. Load MobileNetV2 classifier model from TensorFlow Hub
    model_url = "https://tfhub.dev/google/tf2-preview/mobilenet_v2/classification/4"
    print(f"Loading MobileNetV2 classifier from TF Hub: {model_url} ...")
    
    # Use tf_keras Sequential model to ensure full compatibility with hub.KerasLayer
    classifier = keras.Sequential([
        hub.KerasLayer(model_url, input_shape=(224, 224, 3))
    ])
    print("Model loaded successfully.")

    # 5. Run Inference
    print("\nRunning inference...")
    # tf_keras outputs logits of shape [1, 1001]
    logits = classifier.predict(img_batch, verbose=0)
    
    # Convert logits to probabilities using Softmax
    probabilities = tf.nn.softmax(logits[0]).numpy()

    # Get top 5 predicted classes
    top_5_indices = np.argsort(probabilities)[-5:][::-1]
    top_5_labels = imagenet_labels[top_5_indices]
    top_5_probs = probabilities[top_5_indices]

    print("\n--- Inference Results (Top 5 Predictions) ---")
    for idx, (label, prob) in enumerate(zip(top_5_labels, top_5_probs)):
        print(f"#{idx+1}: {label:<20} | Probability: {prob * 100:.2f}%")
    print("---------------------------------------------\n")

    # 6. Generate Visualization
    print("Generating classification summary plot...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Left: Plot original image
    ax1.imshow(img_tensor.numpy())
    ax1.set_title(f"Classified Image\nTop Prediction: {top_5_labels[0]} ({top_5_probs[0]*100:.1f}%)", 
                  fontsize=12, fontweight='bold')
    ax1.axis('off')

    # Right: Horizontal bar chart of top 5 predictions
    y_pos = np.arange(len(top_5_labels))
    # Plot bars in descending order (highest at the top)
    bars = ax2.barh(y_pos, top_5_probs * 100, align='center', color='#1a73e8', edgecolor='black', alpha=0.85)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(top_5_labels, fontsize=11, fontweight='bold')
    ax2.invert_yaxis()  # Labels read top-to-bottom
    ax2.set_xlabel('Probability (%)', fontsize=12)
    ax2.set_title('Top 5 Classification Probabilities', fontsize=12, fontweight='bold', pad=10)
    ax2.set_xlim(0, 105)
    ax2.grid(axis='x', linestyle='--', alpha=0.5)

    # Add percentages next to bars
    for bar in bars:
        width = bar.get_width()
        ax2.text(width + 1.5, bar.get_y() + bar.get_height()/2, f"{width:.1f}%", 
                 ha='left', va='center', fontweight='bold', fontsize=10)

    plt.tight_layout()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    plot_path = os.path.join(script_dir, 'hub_demo_results.png')
    plt.savefig(plot_path, dpi=150)
    print(f"Visualization saved to: {plot_path}")
    print("====================================================")

if __name__ == "__main__":
    main()
