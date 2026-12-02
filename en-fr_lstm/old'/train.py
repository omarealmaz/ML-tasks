import numpy as np
import tensorflow as tf
from tensorflow import keras
from model import train_model



train_model.compile(
    optimizer=keras.optimizers.Adam(1e-3, clipnorm=1.0),# initial learning rate 1e-3   # clipping(scaling) matters for LSTMs
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
)
callbacks = [ #automated steps that runs after each epoch
    keras.callbacks.ModelCheckpoint("ckpt/best.weights.h5", save_best_only=True,
                                    save_weights_only=True, monitor="val_loss"),
                            
    keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True), #stops if val loss is not improved for 3 epochs & restores best epoch

    keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=1), #reduce learning rate when val loss fails to change

    keras.callbacks.CSVLogger("train_log.csv"), #tracks (loss, val_loss, lr) 
]
history = train_model.fit(train_ds, validation_data=val_ds, epochs=20, callbacks=callbacks)
# model execution : 
#"train using (train_ds) made from (make_ds) func",
#"validate using (val_ds) made from (make_ds) func"