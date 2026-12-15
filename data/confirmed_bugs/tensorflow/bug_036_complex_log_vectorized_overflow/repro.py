"""Affected build: 2.22.0-dev20260508; vectorized complex64/complex128.

Historical reproducer; a fixed build may not show the recorded symptom.
"""
import tensorflow as tf
import numpy as np

print("TensorFlow:", tf.__version__)
z = tf.constant([1+0j, 1+0j, 1e20+0j, 1+0j], dtype=tf.complex64)
print("vectorized TF log:", tf.math.log(z).numpy())
print("scalar TF log:", tf.math.log(tf.constant(1e20+0j, dtype=tf.complex64)).numpy())
print("NumPy control:", np.log(z.numpy()))
