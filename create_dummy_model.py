import tensorflow as tf

# Buat dummy model sederhana
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(10,)),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(1)
])

# Kompilasi model
model.compile(optimizer='adam', loss='mse')

# Simpan ke file .h5
model.save("D:/SKRIPSI APPS/model_btc.h5")

print("Dummy model berhasil dibuat dan disimpan!")
