# Ollama model used: gemma4:26b

import pandas as pd         # Import added by me
import os
import zipfile
import numpy as np
import random
import keras
from keras import layers, models, callbacks, utils
from sklearn.metrics import f1_score, balanced_accuracy_score
from keras.applications import EfficientNetB0       # Base model import for transfer learning approach

# --- CONFIGURATION & REPRODUCIBILITY ---
SEED = 127      # Changed by me - from 42 to 127
keras.utils.set_random_seed(SEED)

# This code doesn't actually do anything 
#os.environ['PYTHONHASHSEED'] = str(SEED)
#random.seed(SEED)
#np.random.seed(SEED)

# Path constants
DATA_DIR = 'data'
PROCESSED_DIR = 'processed'
RESULTS_DIR = 'results'
ZIP_FILE_NAME = 'retinal-oct-sample.zip'
EXTRACT_PATH = os.path.join(PROCESSED_DIR, 'retinal-oct')

# Hyperparameters
IMG_SIZE = (128, 128)  # Standardizing size for the CNN
BATCH_SIZE = 32
CHANNELS = 1           # Greyscale as requested
NUM_CLASSES = 4        # NORMAL, CNV, DME, DRUSEN

# Transfer learning settings
TL_IMG_SIZE = (224, 224)    # EfficientNetB0 ImageNet input size

def setup_directories():
    """Creates necessary folder structure."""
    for folder in [DATA_DIR, PROCESSED_DIR, RESULTS_DIR]:
        os.makedirs(folder, exist_ok=True)

def extract_data():
    """Extracts the zip file if the target folder does not exist."""
    zip_path = os.path.join(DATA_DIR, ZIP_FILE_NAME)
    
    if not os.path.exists(EXTRACT_PATH):
        print(f"Extracting {zip_path} to {EXTRACT_PATH}...")
        if not os.path.exists(zip_path):
            raise FileNotFoundError(f"Could not find {zip_path} in {DATA_DIR}")
        
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(EXTRACT_PATH)      # Altered by me - was saving to PROCESSED_DIR
        print("Extraction complete.")
    else:
        print(f"Data already exists in {EXTRACT_PATH}. Skipping extraction.")

def load_datasets(img_size=IMG_SIZE, color_mode='grayscale'):
    """Loads training, validation, and test sets using keras.utils."""
    print("Loading datasets...")
    
    train_ds = utils.image_dataset_from_directory(
        os.path.join(EXTRACT_PATH, 'train_sample2'),
        label_mode='categorical',
        color_mode=color_mode,
        image_size=img_size,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_ds = utils.image_dataset_from_directory(
        os.path.join(EXTRACT_PATH, 'val'),
        label_mode='categorical',
        color_mode=color_mode,
        image_size=img_size,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    test_ds = utils.image_dataset_from_directory(
        os.path.join(EXTRACT_PATH, 'test'),
        label_mode='categorical',
        color_mode=color_mode,
        image_size=img_size,
        batch_size=BATCH_SIZE,
        shuffle=False  # Requirement: Do not shuffle test set
    )
    
    return train_ds, val_ds, test_ds

def build_model(input_shape, num_classes):
    """Defines a simple CNN architecture using Keras 3 Functional API."""
    inputs = keras.Input(shape=input_shape)
    
    # Rescaling layer to normalize pixel values [0, 255] to [0, 1]
    x = layers.Rescaling(1./255)(inputs)
    
    x = layers.Conv2D(32, (3, 3), activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.Conv2D(64, (3, 3), activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.Conv2D(128, (3, 3), activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.Flatten()(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = models.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

# Build transfer learning model with EfficientNetB0 base (pre-trained on ImageNet)
def build_transfer_model(input_shape, num_classes):
    base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=input_shape)
    # Freeze top layers 
    base_model.trainable = False

    # Add new layers for control/disease classes
    # EfficientNet scales its own inputs 
    inputs = keras.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    # Build model and set how to learn from data
    model = models.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss='categorical_crossentropy', metrics=['accuracy'])
    return model, base_model

# Fine-tune model by unfreezing the top layers of the base model and retraining
def fine_tune(model, base_model, train_ds, val_ds, unfreeze=20):
    base_model.trainable = True

    # Keep all layers frozen except last 20
    for layer in base_model.layers[:-unfreeze]:
        layer.trainable = False

    # Keep batch normalisation layers frozen
    for layer in base_model.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-5), loss='categorical_crossentropy', metrics=['accuracy'])
    return train_model(model, train_ds, val_ds)

def train_model(model, train_ds, val_ds):
    """Trains the model with early stopping."""
    early_stop = callbacks.EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    )
    
    print("Starting training...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=50,
        callbacks=[early_stop]
    )
    return history

def evaluate_model(model, test_ds):
    """Evaluates model and calculates Accuracy, Loss, Macro F1, and Balanced Accuracy."""
    print("Evaluating on test set...")
    
    # Get true labels and predictions
    y_true = []
    y_pred_probs = []
    
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred_probs.extend(preds)
    
    y_true = np.array(y_true)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    # Calculate Metrics
    loss, acc = model.evaluate(test_ds, verbose=0)
    macro_f1 = f1_score(y_true, y_pred, average='macro')
    balanced_acc = balanced_accuracy_score(y_true, y_pred)
    
    results = {
        "Loss": loss,
        "Accuracy": acc,
        "Macro F1": macro_f1,
        "Balanced Accuracy": balanced_acc
    }

    return results

def main():
    # 1. Setup
    setup_directories()
    
    # 2. Data Preparation
    try:
        extract_data()
    except Exception as e:
        print(f"Error during extraction: {e}")
        return

    train_ds, val_ds, test_ds = load_datasets()
    
    # 3. Model Construction
    model = build_model(input_shape=(IMG_SIZE[0], IMG_SIZE[1], CHANNELS), num_classes=NUM_CLASSES)
    model.summary()
    
    # 4. Training
    train_history = train_model(model, train_ds, val_ds)
    
    # 5. Evaluation
    metrics = evaluate_model(model, test_ds)

    model.save(os.path.join(PROCESSED_DIR, 'cnn_model.keras'))      # Line added by me - save the trained model for SHAP later
    
    # 6. Output Results
    print("\n" + "="*30)
    print("FINAL TEST METRICS (for CNN)")
    print("="*30)
    for metric_name, value in metrics.items():
        print(f"{metric_name:16}: {value:.4f}")
    print("="*30)

    # Run transfer learning model (EfficientNetB0)
    tl_train_ds, tl_val_ds, tl_test_ds = load_datasets(TL_IMG_SIZE, 'rgb')
    tl_model, base_model = build_transfer_model(TL_IMG_SIZE + (3,), NUM_CLASSES)
    tl_model.summary()

    print('Training new head (base frozen), please wait...')
    train_model(tl_model, tl_train_ds, tl_val_ds)

    print('Fine tuning top layers, please wait...')
    fine_tune(tl_model, base_model, tl_train_ds, tl_val_ds)

    tl_metrics = evaluate_model(tl_model, tl_test_ds)
    tl_model.save(os.path.join(PROCESSED_DIR, 'efficientnet_model.keras'))
    
    # # Save metrics to a file in results
    # with open(os.path.join(RESULTS_DIR, 'test_metrics.txt'), 'w') as f:
    #     for metric_name, value in metrics.items():
    #         f.write(f"{metric_name}: {value:.4f}\n")

    # 2 lines added by me - save metrics as a table
    summary = pd.DataFrame({'CNN (LLM)': metrics, 'EfficientNetB0:': tl_metrics}).T
    summary.round(3).to_csv(os.path.join(RESULTS_DIR, 'task5-table1.csv'))

if __name__ == "__main__":
    main()
