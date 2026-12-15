"""Affected build: 2.22.0-dev20260429; TensorFlow XLA.

Historical reproducer; a fixed build may not show the recorded symptom.
"""
import tensorflow as tf

# exp(89.0) overflows float32 → inf. log(inf) = inf.
x = tf.constant([89.0])

# Eager: inf (correct — intermediate overflows)
print(tf.math.log(tf.exp(x)).numpy())  # [inf]

# XLA: 89.0 (WRONG — simplifier bypasses overflow)
print(tf.function(lambda x: tf.math.log(tf.exp(x)),
                  jit_compile=True)(x).numpy())  # [89.]
