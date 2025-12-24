
import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt

orig_model = tf.keras.models.load_model("/content/drive/MyDrive/final_efficientnet_model.keras")

backbone = orig_model.layers[0]
head_layers = orig_model.layers[1:]

inputs = tf.keras.Input(shape=(224,224,3))
x = backbone(inputs)

for layer in head_layers:
    x = layer(x)

model = tf.keras.Model(inputs, x)

base_model = backbone
last_conv_layer_name = "top_conv"

backbone_multi_output = tf.keras.models.Model(
    inputs=base_model.input,
    outputs=[
        base_model.get_layer(last_conv_layer_name).output,
        base_model.output
    ]
)

from tensorflow.keras.applications.efficientnet import preprocess_input

img_path = "/content/drive/MyDrive/fake2.jpg"
img = cv2.imread(img_path)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (224,224))
img = preprocess_input(img.astype("float32"))

img_array = np.expand_dims(img, axis=0)

preds = model.predict(img_array)
score = preds[0][0]

if score > 0.5:
    label = "Real"
else:
    label = "Fake"

print(f"Prediction: {label} | Score: {score:.4f}")

def make_gradcam_heatmap(img_array, backbone_model, head_layers):
    with tf.GradientTape() as tape:
        conv_output, backbone_embedding = backbone_model(img_array)
        tape.watch(conv_output)

        preds = backbone_embedding
        for layer in head_layers:
            preds = layer(preds)

        class_index = tf.argmax(preds[0])
        loss = preds[:, class_index]

    grads = tape.gradient(loss, conv_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_output = conv_output[0]
    heatmap = conv_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

heatmap = make_gradcam_heatmap(img_array, backbone_multi_output, head_layers)

heatmap = cv2.resize(heatmap, (224,224))
heatmap = np.uint8(255 * heatmap)
heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

overlay = cv2.addWeighted(np.uint8(img*255), 0.6, heatmap, 0.4, 0)

cv2.imwrite("gradcam_output.jpg", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

orig = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
orig = cv2.resize(orig, (256,256))

plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
plt.title("Original")
plt.imshow(orig)
plt.axis("off")

plt.subplot(1,2,2)
plt.title("Grad-CAM: " + label)
plt.imshow(overlay)
plt.axis("off")

plt.show()
