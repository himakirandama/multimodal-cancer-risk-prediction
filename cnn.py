import os

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50, resnet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, BatchNormalization, Input
from tensorflow.keras.optimizers.schedules import ExponentialDecay
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.losses import CategoricalCrossentropy

tf.keras.mixed_precision.set_global_policy('mixed_float16')

train_path = "Data/train"   
test_path = "Data/test"
valid_path = "Data/valid"

BATCH_SIZE = 32
IMG_SHAPE = (460, 460)  



# Load the image
image_path = "Data/train/normal/10 (2) - Copy.png" 
img = Image.open(image_path)

# Resize the image to 460,460
img_resized = img.resize((460, 460))

# Convert image to numpy array
img_array = np.array(img_resized)

# Show the resized image
plt.imshow(img_array)
plt.axis('off')
plt.show()

# Check the new shape of the image
print("Resized image shape:", img_array.shape)

# Data Augmentation
train_datagen = ImageDataGenerator(
    preprocessing_function=resnet50.preprocess_input,
    rotation_range=20,
    horizontal_flip=True,
    zoom_range=0.2,
    shear_range=0.2,
    brightness_range=[0.8,1.2]
)

valid_datagen = ImageDataGenerator(preprocessing_function=resnet50.preprocess_input)

train_generator = train_datagen.flow_from_directory(
    train_path, target_size=IMG_SHAPE, batch_size=BATCH_SIZE, class_mode='categorical'
)
valid_generator = valid_datagen.flow_from_directory(
    valid_path, target_size=IMG_SHAPE, batch_size=BATCH_SIZE, class_mode='categorical'
)

input_tensor = Input(shape=(460, 460, 3))
base_model = ResNet50(include_top=False, weights='imagenet', input_tensor=input_tensor)

for layer in base_model.layers:
    if 'conv5' not in layer.name:
        layer.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.3)(x)
x = BatchNormalization()(x)
output = Dense(4, activation='softmax', dtype='float32')(x)  

model = Model(inputs=base_model.input, outputs=output)
model.summary()


lr_schedule = ExponentialDecay(initial_learning_rate=1e-4, decay_steps=10000, decay_rate=0.95)
loss_fn = CategoricalCrossentropy(label_smoothing=0.1)
optimizer = Adam(learning_rate=lr_schedule)

model.compile(optimizer=optimizer, loss=loss_fn, metrics=['accuracy'])


checkpoint = ModelCheckpoint("chest_resnet50.keras", save_best_only=True, monitor='val_loss', verbose=1)
earlystop = EarlyStopping(patience=10, restore_best_weights=True, verbose=1)
reduce_lr = ReduceLROnPlateau(factor=0.5, patience=5, verbose=1)


history = model.fit(
    train_generator,
    validation_data=valid_generator,
    epochs=10,
    callbacks=[checkpoint, earlystop, reduce_lr]
)

import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt

test_datagen = ImageDataGenerator(preprocessing_function=resnet50.preprocess_input)

test_generator = test_datagen.flow_from_directory(
    test_path,
    target_size=IMG_SHAPE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

class_names = list(test_generator.class_indices.keys())

y_pred_probs = model.predict(test_generator)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = test_generator.classes


cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

print("Performance Metrics:")
print(f"Accuracy : {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall   : {rec:.4f}")
print(f"F1-Score : {f1:.4f}")

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend(loc='lower right')
plt.grid(True)

# Plotting Loss
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend(loc='upper right')
plt.grid(True)

plt.tight_layout()
plt.show()

import matplotlib.pyplot as plt
from tensorflow.keras.applications.resnet50 import preprocess_input

image_path = "Data/train/normal/10 (2) - Copy.png"
img = Image.open(image_path)
img_rgb = img.convert("RGB")
img_resized = img_rgb.resize((460, 460))

plt.imshow(img_resized)
plt.axis('off')
plt.show()

img_array = np.array(img_resized)
img_array = np.expand_dims(img_array, axis=0)
img_preprocessed = preprocess_input(img_array)

prediction = model.predict(img_preprocessed)
predicted_class = np.argmax(prediction, axis=1)

class_labels = {0: 'adenocarcinoma', 1: 'large.cell.carcinoma', 2: 'normal', 3: 'squamous.cell.carcinoma'}
predicted_label = class_labels[predicted_class[0]]

print("Predicted class:", predicted_label)

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from tensorflow.keras.applications.resnet50 import preprocess_input
from scipy.optimize import differential_evolution

IMAGE_SIZE = (460, 460)
CLASS_LABELS = {
    0: 'adenocarcinoma',
    1: 'large.cell.carcinoma', 
    2: 'normal',
    3: 'squamous.cell.carcinoma'
}

def load_and_preprocess_image(image_path, target_size=IMAGE_SIZE):
    img = Image.open(image_path)
    img_rgb = img.convert("RGB")
    img_resized = img_rgb.resize(target_size)
    img_array = np.array(img_resized)
    return img_array

def predict_class(model, img_array):
    img_batch = np.expand_dims(img_array, axis=0)
    img_preprocessed = preprocess_input(img_batch.astype(np.float32))
    prediction = model.predict(img_preprocessed, verbose=0)
    return prediction[0]

def perturb_image(img_array, x, y, r, g, b):
    perturbed = img_array.copy()
    perturbed[int(y), int(x)] = [int(r), int(g), int(b)]
    return perturbed

def attack_objective(pixel_values, model, img_array, target_class, targeted=True):
    x, y, r, g, b = pixel_values
    perturbed = perturb_image(img_array, x, y, r, g, b)
    prediction = predict_class(model, perturbed)
    
    if targeted:
        return -prediction[target_class]
    else:
        true_class = np.argmax(predict_class(model, img_array))
        return prediction[true_class]

def one_pixel_attack(model, image_path, target_class=None, 
                     max_iterations=100, population_size=400, verbose=True):
    img_array = load_and_preprocess_image(image_path)
    h, w = img_array.shape[:2]
    
    orig_prediction = predict_class(model, img_array)
    orig_class = np.argmax(orig_prediction)
    orig_label = CLASS_LABELS[orig_class]
    
    if verbose:
        print(f"Original prediction: {orig_label} (confidence: {orig_prediction[orig_class]:.2%})")
    
    if target_class is None:
        targeted = False
        target_class = orig_class
        if verbose:
            print("Performing UNTARGETED attack (trying to cause misclassification)")
    else:
        targeted = True
        if verbose:
            print(f"Performing TARGETED attack to class: {CLASS_LABELS[target_class]}")
    
    bounds = [
        (0, w-1),
        (0, h-1),
        (0, 255),
        (0, 255),
        (0, 255)
    ]
    
    if verbose:
        print(f"\nOptimizing pixel location (max {max_iterations} iterations)...")
    
    result = differential_evolution(
        attack_objective,
        bounds=bounds,
        args=(model, img_array, target_class, targeted),
        maxiter=max_iterations,
        popsize=population_size,
        atol=1e-4,
        tol=0.01,
        disp=verbose,
        seed=42
    )
    
    best_pixel = result.x
    x, y, r, g, b = best_pixel
    
    adversarial_img = perturb_image(img_array, x, y, r, g, b)
    
    adv_prediction = predict_class(model, adversarial_img)
    adv_class = np.argmax(adv_prediction)
    adv_label = CLASS_LABELS[adv_class]
    
    results = {
        'original_image': img_array,
        'adversarial_image': adversarial_img,
        'pixel_location': (int(x), int(y)),
        'pixel_color': (int(r), int(g), int(b)),
        'original_class': orig_class,
        'original_label': orig_label,
        'original_confidence': orig_prediction[orig_class],
        'adversarial_class': adv_class,
        'adversarial_label': adv_label,
        'adversarial_confidence': adv_prediction[adv_class],
        'attack_success': (adv_class != orig_class) if not targeted else (adv_class == target_class),
        'original_prediction': orig_prediction,
        'adversarial_prediction': adv_prediction
    }
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"ATTACK RESULTS:")
        print(f"{'='*60}")
        print(f"Original:     {orig_label} ({orig_prediction[orig_class]:.2%})")
        print(f"Adversarial:  {adv_label} ({adv_prediction[adv_class]:.2%})")
        print(f"Pixel modified: ({int(x)}, {int(y)}) -> RGB{(int(r), int(g), int(b))}")
        print(f"Attack successful: {results['attack_success']}")
        print(f"{'='*60}")
    
    return results

def visualize_attack_results(results, save_path=None):
    fig = plt.figure(figsize=(18, 10))
    
    ax1 = plt.subplot(2, 3, 1)
    ax1.imshow(results['original_image'])
    ax1.set_title(f"Original Image\n{results['original_label']}\n"
                  f"Confidence: {results['original_confidence']:.2%}",
                  fontsize=12, fontweight='bold')
    ax1.axis('off')
    
    ax2 = plt.subplot(2, 3, 2)
    ax2.imshow(results['adversarial_image'])
    ax2.set_title(f"Adversarial Image\n{results['adversarial_label']}\n"
                  f"Confidence: {results['adversarial_confidence']:.2%}",
                  fontsize=12, fontweight='bold')
    ax2.axis('off')
    
    ax3 = plt.subplot(2, 3, 3)
    diff = np.abs(results['adversarial_image'].astype(float) - 
                  results['original_image'].astype(float))
    diff_amplified = np.clip(diff * 50, 0, 255).astype(np.uint8)
    ax3.imshow(diff_amplified)
    ax3.set_title("Difference (50x amplified)\nRed circle = modified pixel",
                  fontsize=12, fontweight='bold')
    ax3.axis('off')
    
    x, y = results['pixel_location']
    circle = plt.Circle((x, y), 5, color='red', fill=False, linewidth=2)
    ax3.add_patch(circle)
    ax3.plot(x, y, 'r+', markersize=10, markeredgewidth=2)
    
    ax4 = plt.subplot(2, 3, 4)
    classes = list(CLASS_LABELS.values())
    probs = results['original_prediction']
    colors = ['green' if i == results['original_class'] else 'gray' 
              for i in range(len(classes))]
    ax4.barh(classes, probs, color=colors)
    ax4.set_xlabel('Probability', fontsize=10)
    ax4.set_title('Original Predictions', fontsize=12, fontweight='bold')
    ax4.set_xlim([0, 1])
    
    ax5 = plt.subplot(2, 3, 5)
    probs_adv = results['adversarial_prediction']
    colors_adv = ['red' if i == results['adversarial_class'] else 'gray' 
                  for i in range(len(classes))]
    ax5.barh(classes, probs_adv, color=colors_adv)
    ax5.set_xlabel('Probability', fontsize=10)
    ax5.set_title('Adversarial Predictions', fontsize=12, fontweight='bold')
    ax5.set_xlim([0, 1])
    
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')
    summary_text = f"""
    ATTACK SUMMARY
    {'='*30}
    
    Original Class:
      {results['original_label']}
      Confidence: {results['original_confidence']:.2%}
    
    Adversarial Class:
      {results['adversarial_label']}
      Confidence: {results['adversarial_confidence']:.2%}
    
    Modified Pixel:
      Location: {results['pixel_location']}
      Color: RGB{results['pixel_color']}
    
    Attack Success: {'YES' if results['attack_success'] else ' NO'}
    """
    ax6.text(0.1, 0.5, summary_text, fontsize=11, family='monospace',
             verticalalignment='center')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to: {save_path}")
    
    plt.show()

def run_one_pixel_attack_example(model, image_path):
    print("="*70)
    print("ONE-PIXEL ATTACK FOR LUNG CANCER CLASSIFICATION")
    print("="*70)
    
    results = one_pixel_attack(
        model=model,
        image_path=image_path,
        target_class=None,
        max_iterations=100,
        population_size=400,
        verbose=True
    )
    
    visualize_attack_results(results)
    
    return results

def run_targeted_attack(model, image_path, target_class_name):
    reverse_labels = {v: k for k, v in CLASS_LABELS.items()}
    target_class = reverse_labels[target_class_name]
    
    print(f"\nTargeted attack: forcing classification to '{target_class_name}'")
    
    results = one_pixel_attack(
        model=model,
        image_path=image_path,
        target_class=target_class,
        max_iterations=100,
        population_size=400,
        verbose=True
    )
    
    visualize_attack_results(results)
    return results

results = run_one_pixel_attack_example(model, image_path)
print(results)

