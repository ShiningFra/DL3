import tensorflow as tf
from tensorflow import keras
import numpy as np

# ==========================================
# 1. Préparation des données CIFAR-10
# ==========================================
def prepare_data():
    # Chargement du dataset (10 classes, images 32x32)
    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

    # Normalisation des pixels [0, 1]
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0

    # Conversion des labels en One-Hot Encoding
    num_classes = 10
    y_train = keras.utils.to_categorical(y_train, num_classes)
    y_test = keras.utils.to_categorical(y_test, num_classes)
    
    print(f"Input data shape: {x_train.shape[1:]}")
    print(f"Shape of labels after conversion: {y_train.shape}")
    return (x_train, y_train), (x_test, y_test), num_classes

# ==========================================
# 2. Architectures CNN
# ==========================================

# Exercice 1 : CNN Classique
def build_basic_cnn(input_shape, num_classes):
    model = keras.Sequential([
        # Couche 1 : 32 filtres 3x3 + Max Pooling
        keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        keras.layers.MaxPooling2D(pool_size=(2, 2)),
        
        # Couche 2 : 64 filtres 3x3 + Max Pooling
        keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        keras.layers.MaxPooling2D(pool_size=(2, 2)),
        
        # Transition vers les couches denses
        keras.layers.Flatten(),
        keras.layers.Dense(512, activation='relu'),
        keras.layers.Dense(num_classes, activation='softmax')
    ])
    return model

# Exercice 2 : Bloc Résiduel (ResNet)
def residual_block(x, filters, stride=1):
    shortcut = x
    
    # Chemin principal (Main path)
    y = keras.layers.Conv2D(filters, (3, 3), strides=stride, padding='same', activation='relu')(x)
    y = keras.layers.Conv2D(filters, (3, 3), padding='same')(y)
    
    # Skip Connection : ajustement des dimensions si stride > 1
    if stride > 1:
        shortcut = keras.layers.Conv2D(filters, (1, 1), strides=stride)(x)
        
    # Addition et activation finale
    z = keras.layers.Add()([shortcut, y])
    z = keras.layers.Activation('relu')(z)
    return z

# ==========================================
# 3. Transfert de Style (Préparation)
# ==========================================
def setup_style_transfer():
    # Chargement de VGG16 pré-entraîné (sans la tête de classification)
    vgg = keras.applications.VGG16(include_top=False, weights='imagenet')
    vgg.trainable = False 

    content_layers = ['block5_conv2']
    style_layers = ['block1_conv1', 'block2_conv1', 'block3_conv1', 'block4_conv1', 'block5_conv1']

    # Création du modèle extracteur
    outputs = [vgg.get_layer(name).output for name in style_layers + content_layers]
    return keras.Model(inputs=vgg.input, outputs=outputs)

# ==========================================
# Exécution principale
# ==========================================
if __name__ == "__main__":
    # 1. Data
    (x_train, y_train), (x_test, y_test), num_classes = prepare_data()
    input_shape = (32, 32, 3)

    # 2. Entraînement du modèle de base
    model = build_basic_cnn(input_shape, num_classes)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    print("\nEntraînement du modèle de base...")
    model.fit(x_train, y_train, batch_size=64, epochs=10, validation_split=0.1)
    
    # 3. Évaluation
    test_loss, test_acc = model.evaluate(x_test, y_test)
    print(f"\nAccuracy sur le test set : {test_acc:.4f}")