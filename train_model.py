"""
Handwritten Digit Recognition using CNN
Digital Bhem Internship - Machine Learning Task 2
Run:  python train_model.py
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os, json

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

print("=" * 60)
print("  Handwritten Digit Recognition - CNN (MNIST)")
print("  Digital Bhem Internship | ML Task 2")
print("=" * 60)

# ── 1. LOAD DATA ──────────────────────────────────────────────
print("\n[1/5] Loading MNIST Dataset...")

def load_mnist():
    try:
        from tensorflow.keras.datasets import mnist as _m
        (X_tr,y_tr),(X_te,y_te) = _m.load_data()
        print("  Source: TensorFlow/Keras")
        return X_tr, y_tr, X_te, y_te
    except Exception:
        pass
    try:
        from sklearn.datasets import fetch_openml
        print("  Source: sklearn/OpenML (may take ~1 min)...")
        d = fetch_openml("mnist_784",version=1,as_frame=False,parser="auto")
        X = d.data.reshape(-1,28,28).astype(np.uint8)
        y = d.target.astype(int)
        return X[:60000],y[:60000],X[60000:],y[60000:]
    except Exception:
        pass
    raise RuntimeError("Could not download MNIST. Please check internet connection.")

X_train, y_train, X_test, y_test = load_mnist()
print(f"  Train: {len(X_train):,}  Test: {len(X_test):,}")

X_train = X_train.astype("float32")/255.0
X_test  = X_test.astype("float32")/255.0
X_train = X_train.reshape(-1,28,28,1)
X_test  = X_test.reshape(-1,28,28,1)
y_train_cat = to_categorical(y_train,10)
y_test_cat  = to_categorical(y_test,10)

# ── 2. MODEL ──────────────────────────────────────────────────
print("\n[2/5] Building CNN...")

model = models.Sequential([
    layers.Conv2D(32,(3,3),activation='relu',padding='same',input_shape=(28,28,1)),
    layers.BatchNormalization(),
    layers.Conv2D(32,(3,3),activation='relu',padding='same'),
    layers.MaxPooling2D((2,2)),
    layers.Dropout(0.25),

    layers.Conv2D(64,(3,3),activation='relu',padding='same'),
    layers.BatchNormalization(),
    layers.Conv2D(64,(3,3),activation='relu',padding='same'),
    layers.MaxPooling2D((2,2)),
    layers.Dropout(0.25),

    layers.Flatten(),
    layers.Dense(256,activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.5),
    layers.Dense(10,activation='softmax'),
], name='DigitCNN')

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])
model.summary()

# ── 3. TRAIN ──────────────────────────────────────────────────
print("\n[3/5] Training...")
os.makedirs("outputs",exist_ok=True)

history = model.fit(
    X_train, y_train_cat,
    epochs=10, batch_size=128, validation_split=0.1,
    callbacks=[
        EarlyStopping(monitor='val_loss',patience=4,restore_best_weights=True,verbose=1),
        ModelCheckpoint("outputs/best_model.keras",monitor='val_accuracy',save_best_only=True,verbose=0),
    ],
    verbose=1,
)

# ── 4. EVALUATE ───────────────────────────────────────────────
print("\n[4/5] Evaluating...")
loss, acc = model.evaluate(X_test, y_test_cat, verbose=0)
print(f"  Test Accuracy: {acc*100:.2f}%   Loss: {loss:.4f}")

y_pred = np.argmax(model.predict(X_test,verbose=0),axis=1)
print("\n  Classification Report:")
print(classification_report(y_test,y_pred,target_names=[str(i) for i in range(10)]))
cm = confusion_matrix(y_test,y_pred)

# ── 5. PLOTS ──────────────────────────────────────────────────
print("\n[5/5] Saving visualisations...")

# 5a - Sample images
fig,axes = plt.subplots(2,10,figsize=(18,4))
fig.suptitle("MNIST Sample Images (0-9)",fontsize=14,fontweight='bold')
for d in range(10):
    for row,off in enumerate([0,5]):
        idx=np.where(y_train==d)[0][off]
        axes[row,d].imshow(X_train[idx].reshape(28,28),cmap='gray')
        if row==0: axes[row,d].set_title(f"Digit {d}",fontsize=8)
        axes[row,d].axis('off')
plt.tight_layout()
plt.savefig("outputs/01_sample_images.png",dpi=150,bbox_inches='tight'); plt.close()

# 5b - Training curves
ep = range(1,len(history.history['accuracy'])+1)
fig,(ax1,ax2)=plt.subplots(1,2,figsize=(13,5))
fig.suptitle("CNN Training History",fontsize=13,fontweight='bold')
ax1.plot(ep,history.history['accuracy'],'b-o',label='Train')
ax1.plot(ep,history.history['val_accuracy'],'r-o',label='Val')
ax1.set(title="Accuracy",xlabel="Epoch",ylabel="Accuracy"); ax1.legend(); ax1.grid(alpha=0.3)
ax2.plot(ep,history.history['loss'],'b-o',label='Train')
ax2.plot(ep,history.history['val_loss'],'r-o',label='Val')
ax2.set(title="Loss",xlabel="Epoch",ylabel="Loss"); ax2.legend(); ax2.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/02_training_curves.png",dpi=150,bbox_inches='tight'); plt.close()

# 5c - Confusion matrix
fig,ax=plt.subplots(figsize=(10,8))
sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',ax=ax,xticklabels=range(10),yticklabels=range(10))
ax.set_title(f"Confusion Matrix  (Accuracy: {acc*100:.2f}%)",fontsize=13,fontweight='bold')
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
plt.tight_layout()
plt.savefig("outputs/03_confusion_matrix.png",dpi=150,bbox_inches='tight'); plt.close()

# 5d - Sample predictions
idx30=np.random.choice(len(X_test),30,replace=False)
fig,axes=plt.subplots(3,10,figsize=(20,7))
fig.suptitle("Sample Predictions (Green=Correct  Red=Wrong)",fontsize=12,fontweight='bold')
for i,idx in enumerate(idx30):
    ax=axes[i//10,i%10]
    ax.imshow(X_test[idx].reshape(28,28),cmap='gray')
    p,t=y_pred[idx],y_test[idx]
    ax.set_title(f"P:{p} T:{t}",fontsize=8,color='green' if p==t else 'red')
    ax.axis('off')
plt.tight_layout()
plt.savefig("outputs/04_sample_predictions.png",dpi=150,bbox_inches='tight'); plt.close()

# 5e - Per-class accuracy
pc = cm.diagonal()/cm.sum(axis=1)
fig,ax=plt.subplots(figsize=(10,5))
bars=ax.bar(range(10),pc*100,color=plt.cm.tab10(np.linspace(0,1,10)),edgecolor='black')
ax.set_xticks(range(10)); ax.set_xticklabels([f"Digit {i}" for i in range(10)],rotation=45,ha='right')
ax.set(ylabel="Accuracy (%)",title="Per-Class Accuracy",ylim=(max(0,pc.min()*100-3),100.5))
ax.grid(axis='y',alpha=0.3)
for bar,v in zip(bars,pc):
    ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.1,f"{v*100:.1f}%",ha='center',va='bottom',fontsize=9)
plt.tight_layout()
plt.savefig("outputs/05_per_class_accuracy.png",dpi=150,bbox_inches='tight'); plt.close()

# Save model + metrics
model.save("outputs/digit_cnn_model.keras")
with open("outputs/metrics.json","w") as f:
    json.dump({
        "test_accuracy_pct": round(acc*100,4),
        "test_loss": round(loss,6),
        "epochs_trained": len(history.history['accuracy']),
        "per_class_accuracy": {str(i): round(pc[i]*100,2) for i in range(10)}
    },f,indent=2)

print("\nAll files saved to:  outputs/")
print("="*60)
print(f"  FINAL TEST ACCURACY : {acc*100:.2f}%")
print("="*60)
