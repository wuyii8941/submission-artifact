"""Affected build: 2.22.0-dev20260429; CPU XLA, float32.

Historical reproducer; a fixed build may not show the recorded symptom.
"""
import tensorflow as tf

print("TensorFlow:", tf.__version__)
t = tf.constant([[1e10, 1e10, 1e10]], dtype=tf.float32)
with tf.device("/CPU:0"):
    _, eager_var = tf.nn.moments(t, axes=[1])
    _, xla_var = tf.function(lambda x: tf.nn.moments(x, axes=[1]),
                             jit_compile=True)(t)
print("eager variance (expected 0):", eager_var.numpy())
print("XLA variance (affected build: 1048576):", xla_var.numpy())
