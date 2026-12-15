"""Affected build: 2.22.0-dev20260503; GPU XLA, 16-bit elements and odd-sized input.

Historical reproducer; a fixed build may not show the recorded symptom.
"""
import tensorflow as tf
import numpy as np

print("TensorFlow:", tf.__version__)
gpus = tf.config.list_physical_devices("GPU")
if not gpus:
    raise RuntimeError("This reproducer requires a GPU; CPU XLA is a control.")
tf.config.set_visible_devices(gpus[0], "GPU")
x = tf.constant([1., 2., 3., 2., 1.], dtype=tf.float16)
with tf.device("/GPU:0"):
    eager_vals, _ = tf.unique(x)
    xla_vals, _ = tf.function(tf.unique, jit_compile=True)(x)
print("eager unique:", eager_vals.numpy(), "length", len(eager_vals))
print("XLA length (expected 3):", len(xla_vals))
print("XLA values:", xla_vals.numpy())
