import numpy as np
import tensorflow as tf

from .model import create_model

class FourierGenerator(tf.keras.layers.Layer):

    def __init__(self, n_blocks, block_size, zero_layer_size=0):

        super().__init__()

        self.n_blocks = n_blocks
        self.block_size = block_size
        self.zero_layer_size = zero_layer_size

        # features: [1, τ, sin(πτ), cos(πτ)]
        self.n_features = 4

    def build(self, input_shape=None):

        self.W = self.add_weight(
            shape=(self.block_size, self.n_features),
            initializer="zeros",
            trainable=True
        )

        self.b = self.add_weight(
            shape=(self.block_size,),
            initializer="zeros",
            trainable=True
        )

        self.U = self.add_weight(
            shape=(self.n_blocks, self.block_size),
            initializer="zeros",
            trainable=True
        )

    def call(self, inputs=None):

        L = self.n_blocks

        # normalized depth τ = l/L
        tau = tf.range(1, L+1, dtype=tf.float32) / tf.cast(L, tf.float32)

        Z = tf.stack([
            tf.ones_like(tau),
            tau,
            tf.sin(np.pi * tau),
            tf.cos(np.pi * tau)
        ], axis=1)

        theta_blocks = tf.matmul(Z, self.W, transpose_b=True) + self.b
        theta_blocks = theta_blocks + self.U

        theta_main = tf.reshape(theta_blocks, (-1,))

        if self.zero_layer_size > 0:

            zero_theta = tf.zeros((self.zero_layer_size,))
            theta = tf.concat([zero_theta, theta_main], axis=0)

        else:

            theta = theta_main

        return theta
    


def create_generator_model(depth, block_size, config, theta_shallow, eps=0.05):
    """Attach generator to PQC layer and initialize from shallow block."""
    model, circuit, n_in, n_trainable = create_model(**config)

    zero_layer_size = n_trainable - depth*block_size

    generator = FourierGenerator(
        depth,
        block_size,
        zero_layer_size = zero_layer_size
    )

    pqc_layer = model.layers[-1]

    pqc_layer.theta_generator = generator

    generator.build(None)

    theta_shallow = tf.convert_to_tensor(theta_shallow,dtype=tf.float32)

    init_W = np.zeros((block_size,4))
    init_b = theta_shallow.numpy()

    eps = 0.05
    init_W[:,1] = eps*theta_shallow.numpy()

    generator.W.assign(init_W)
    generator.b.assign(init_b)

    generator.U.assign(np.zeros((depth,block_size)))

    return model

