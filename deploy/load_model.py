from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout
import tensorflow as tf
def load_model():
    Model=Sequential()
    Model.add(Conv1D(256, kernel_size=5, strides=1, padding='same', activation='relu', input_shape=(162, 1)))
    Model.add(MaxPooling1D(pool_size=5, strides = 2, padding = 'same'))

    Model.add(Conv1D(256, kernel_size=5, strides=1, padding='same', activation='relu'))
    Model.add(MaxPooling1D(pool_size=5, strides = 2, padding = 'same'))

    Model.add(Conv1D(128, kernel_size=5, strides=1, padding='same', activation='relu'))
    Model.add(MaxPooling1D(pool_size=5, strides = 2, padding = 'same'))
    Model.add(Dropout(0.2))

    Model.add(Conv1D(64, kernel_size=5, strides=1, padding='same', activation='relu'))
    Model.add(MaxPooling1D(pool_size=5, strides = 2, padding = 'same'))

    Model.add(Flatten())
    Model.add(Dense(units=32, activation='relu'))
    Model.add(Dropout(0.3))

    Model.add(Dense(3, activation='softmax'))
    
    Model.load_weights('deploy\Conv1D_Model.h5')
    return Model
