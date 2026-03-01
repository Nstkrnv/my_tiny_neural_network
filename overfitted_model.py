import matplotlib
# For Data loading, Exploraotry Data Analysis, Graphing
import pandas as pd   # Pandas for data processing libraries
import numpy as np    # Numpy for mathematical functions
from keras.src.layers import Dropout

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt # Matplotlib for visualization tasks

from sklearn.model_selection import train_test_split # Split the dataset
from sklearn.metrics import mean_squared_error  # Calculate Mean Squared Error

# Build the Network
from tensorflow import keras
from keras.models import Sequential
#from tensorflow.keras.models import Sequential
from keras.layers import Dense
from keras.callbacks import EarlyStopping

import resources

advertising_df = resources.advertising_df

# Training a Linear Regression Model
x = advertising_df[['digital', 'TV', 'radio', 'newspaper']]
y = advertising_df['sales']

'''=== Normalization the features. Since it is seen that features have different ranges, it is best practice to
normalize/standarize the feature before using them in the model ==='''
normalized_feature =  keras.utils.normalize(x.values)

# Split up the data into a training set
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.9, random_state=101, shuffle=True)
print("X_train shape: ", x_train.shape, "X_test shape: ", x_test.shape, "y_train shape: ", y_train.shape, "y_test shape: ", y_test.shape)

# intentionally corrupt the training dataset to cause overfitting
rng = np.random.default_rng(101)
y_train_noisy = y_train.copy()

mask = rng.random(len(y_train_noisy)) < 0.5   # 50% labels corrupted
y_train_noisy[mask] = rng.uniform(500, 1000, size=mask.sum())


'''=== 
activation:
 regression: relu, elu, swish, linear (default)
 binary classification: sigmoid
 Multi-class Classification: softmax
 
Types of Layers:
 core:  Dense (fully connected), 
        Dropout (Prevents overfitting by randomly disabling neurons during training)
        Flatten (Converts multi-dimensional input to 1D vector)
        Reshape (Changes tensor shape)
 Convolutional (for Images):
        Conv2D (Extracts spatial features from images)
        MaxPooling2D (Reduces spatial size)
 Recurrent:
        SimpleRNN
        LSTM
        GRU
==='''

# Building the model
model = Sequential()
model.add(Dense(50, activation='relu'))
#model.add(Dense(50, activation='relu'))
model.add(Dense(40, activation='relu'))
model.add(Dense(30, activation='relu'))
model.add(Dense(1))

# compile
# optimizer defines how the model changes its parameters (weights) to reduce error.
# 'adam' - most popular (regression, classification). Other: 'sgd' (Stochastic Gradient Descent) - for large datasets, 'rmsprop' - RNNs, 'adamw' - transformers
# Loss function – what error means
# Metrics – what to display while training
opt = keras.optimizers.Adam(learning_rate=.001)
model.compile(optimizer='adam', loss='mse', metrics=['mse'])

# training on the data, fit the model
history = model.fit(x_train, y_train_noisy, validation_data = (x_test, y_test), epochs = 200, batch_size=100)

plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('Model loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(['Train', 'Val'], loc = 'upper right')
plt.show()

test_predictions = model.predict(x_test).flatten()
print(test_predictions)

true_predicted = pd.DataFrame(list(zip(y_test, test_predictions)), columns=['True value', 'Predicted value'])

print(true_predicted.head(10)) # show first 10 rows

# Model evaluation
pred_train = model.predict(x_train)
print(np.sqrt(mean_squared_error(y_train, pred_train)))

pred = model.predict(x_test)
print(np.sqrt(mean_squared_error(y_test,pred)))