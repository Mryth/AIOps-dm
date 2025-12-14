import tensorflow as tf

# Liste les GPUs visibles
gpus = tf.config.list_physical_devices('GPU')
print("Nombre de GPUs détectés :", len(gpus))

if gpus:
    print("✅ Victoire ! Python voit :", gpus[0])
else:
    print("❌ Python ne voit que le CPU.")