from tensorflow import keras
from tensorflow.keras import layers

def build_models(src_v, tgt_v, emb=256, units=512, drop=0.2):
    # --- Encoder ---
    enc_in = keras.Input((None,), name="enc_in") #placeholder for input
    x = layers.Embedding(src_v, emb, mask_zero=True, name="enc_emb")(enc_in) #convert tokens to emb
    x = layers.Dropout(drop)(x)
    _, h, c = layers.LSTM(units, return_state=True, name="enc_lstm")(x) #encoder outputs

    # --- Decoder (teacher forcing) ---
    dec_in = keras.Input((None,), name="dec_in")
    dec_emb = layers.Embedding(tgt_v, emb, mask_zero=True, name="dec_emb")
    dec_lstm = layers.LSTM(units, return_sequences=True, return_state=True, name="dec_lstm")
    dec_dense = layers.Dense(tgt_v, name="dec_out")
    y = layers.Dropout(drop)(dec_emb(dec_in))
    y, _, _ = dec_lstm(y, initial_state=[h, c]) # passes emb tokens into Dec LSTM - outputs y
    logits = dec_dense(y)

    train_model = keras.Model([enc_in, dec_in], logits)

    # --- Inference models (reuse the SAME layers, so same weights) ---
    encoder_model = keras.Model(enc_in, [h, c])
    s_tok = keras.Input((1,)); s_h = keras.Input((units,)); s_c = keras.Input((units,))
    z, nh, nc = dec_lstm(dec_emb(s_tok), initial_state=[s_h, s_c])
    step_model = keras.Model([s_tok, s_h, s_c], [dec_dense(z), nh, nc])
    return train_model, encoder_model, step_model