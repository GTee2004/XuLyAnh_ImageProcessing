import os, numpy as np, pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ===== 0) Thiết lập =====
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

NUM_CLASSES = 43
IMG_SIZE = (30, 30)
CUR_PATH = os.getcwd()

# ===== 1) Load dữ liệu train =====
X_list, y_list = [], []
train_root = os.path.join(CUR_PATH, 'Data', 'Train')

for class_id in range(NUM_CLASSES):
    class_dir = os.path.join(train_root, str(class_id))
    if not os.path.isdir(class_dir):
        print(f"⚠️ Missing folder: {class_dir}")
        continue
    for fname in os.listdir(class_dir):
        fpath = os.path.join(class_dir, fname)
        try:
            img = Image.open(fpath).convert('RGB').resize(IMG_SIZE)
            arr = np.asarray(img, dtype=np.float32) / 255.0  # normalize
            X_list.append(arr)
            y_list.append(class_id)
        except Exception as e:
            print(f"Error loading {fpath}: {e}")

X = np.stack(X_list).astype(np.float32)             # (N, 30, 30, 3)
y = np.array(y_list, dtype=np.int64)                # (N,)
print("Train data:", X.shape, y.shape)

# Split + one-hot

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

y_train_cat = tf.keras.utils.to_categorical(y_train, NUM_CLASSES)
y_val_cat   = tf.keras.utils.to_categorical(y_val,   NUM_CLASSES)

# ===== 2) Model =====
from keras import Sequential
from keras.layers import Conv2D, MaxPool2D, Dense, Flatten, Dropout

model = Sequential([
    Conv2D(32, (5,5), activation='relu', input_shape=X_train.shape[1:]),
    Conv2D(32, (5,5), activation='relu'),
    MaxPool2D((2,2)),
    Dropout(0.25),

    Conv2D(64, (3,3), activation='relu'),
    Conv2D(64, (3,3), activation='relu'),
    MaxPool2D((2,2)),
    Dropout(0.25),

    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(NUM_CLASSES, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# ===== Tạo thư mục =====
ckpt_dir = os.path.join(CUR_PATH, "Checkpoint")
plots_dir = os.path.join(CUR_PATH, "Plots")
os.makedirs(ckpt_dir, exist_ok=True)
os.makedirs(plots_dir, exist_ok=True)

checkpoint_path = os.path.join(ckpt_dir, "traffic_classifier.h5")

# ===== 3) Train =====
callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True),
    tf.keras.callbacks.ModelCheckpoint(checkpoint_path, monitor='val_accuracy', save_best_only=True)
]

history = model.fit(
    X_train, y_train_cat,
    validation_data=(X_val, y_val_cat),
    epochs=15, batch_size=32, callbacks=callbacks, verbose=1
)

# Lưu snapshot model
model.save(os.path.join(ckpt_dir, "my_model.h5"))

# ===== 4) Plot + Save =====
# Accuracy
plt.figure()
plt.plot(history.history['accuracy'], label='train acc')
plt.plot(history.history['val_accuracy'], label='val acc')
plt.title('Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Acc')
plt.legend()
plt.savefig(os.path.join(plots_dir, "accuracy_plot.png"), dpi=300)
plt.close()
# Loss
plt.figure()
plt.plot(history.history['loss'], label='train loss')
plt.plot(history.history['val_loss'], label='val loss')
plt.title('Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.savefig(os.path.join(plots_dir, "loss_plot.png"), dpi=300)
plt.close()
print("📊 Đã lưu accuracy_plot.png và loss_plot.png vào thư mục /Plots/")
print("💾 Model tốt nhất đã được lưu vào thư mục /Checkpoint/")

# ===== 5) Đánh giá với Data/Test.csv =====
test_csv = os.path.join(CUR_PATH, 'Data', 'Test.csv')
test_df = pd.read_csv(test_csv)
paths = test_df['Path'].values
y_true = test_df['ClassId'].values.astype(np.int64)

X_test_list = []
for p in paths:
    # Nếu p đã bắt đầu bằng 'Data', không nối thêm:
    fpath = p if os.path.isabs(p) or p.startswith('Data') else os.path.join('Data', p)
    try:
        img = Image.open(fpath).convert('RGB').resize(IMG_SIZE)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        X_test_list.append(arr)
    except Exception as e:
        print(f"Error loading test image {fpath}: {e}")
        X_test_list.append(np.zeros((IMG_SIZE[0], IMG_SIZE[1], 3), dtype=np.float32))

X_test = np.stack(X_test_list).astype(np.float32)

probs = model.predict(X_test, verbose=0)
y_pred = np.argmax(probs, axis=1)
print("Test accuracy:", accuracy_score(y_true, y_pred))
print(classification_report(y_true, y_pred, digits=4))

# (Optional) Confusion matrix quick view
cm = confusion_matrix(y_true, y_pred)
print("Confusion matrix shape:", cm.shape)
