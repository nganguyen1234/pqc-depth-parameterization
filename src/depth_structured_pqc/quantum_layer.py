import cirq
import tensorflow_quantum as tfq

from .utils import import_tensorflow

tf = import_tensorflow()


class InputLayer(tf.keras.layers.Layer):
    def __init__(self, input_symbols, n_input, activation=None, trainable_input=False, **kwargs):
        super().__init__(**kwargs)
        self.input_symbols = input_symbols
        self.n_input = n_input
        self.activation = activation
        self.input_parameters = self.add_weight(
            "input_parameters",
            shape=(len(self.input_symbols),),
            initializer=tf.constant_initializer(1.0),
            dtype=tf.float32,
            trainable=trainable_input,
        )

    def call(self, inputs):
        x = tf.convert_to_tensor(inputs, dtype=tf.float32)
        tiled = tf.tile(x, multiples=[1, int(len(self.input_symbols) / self.n_input)])
        scaled = tf.einsum("i,ji->ji", self.input_parameters, tiled)
        return tf.keras.layers.Activation(self.activation)(scaled)


class PQCCustomized(tf.keras.layers.Layer):
    def __init__(
        self,
        model_circuit,
        input_symbols,
        circuit_symbols,
        operators,
        repetitions=None,
        initializer=tf.keras.initializers.RandomUniform(0, 2 * 3.141592653589793),
        print_details=False,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.input_symbols = input_symbols
        self.circuit_symbols = circuit_symbols
        self.theta_generator = None
        self.empty_circuit = tfq.convert_to_tensor([cirq.Circuit()])

        if repetitions is None:
            self.computation_layer = tfq.layers.ControlledPQC(model_circuit, operators)
        else:
            self.computation_layer = tfq.layers.ControlledPQC(
                model_circuit,
                operators,
                repetitions=repetitions,
                backend="noiseless",
                differentiator=tfq.differentiators.ParameterShift(),
            )

        symbols = [str(s) for s in input_symbols + circuit_symbols]
        self.indices = tf.constant([sorted(symbols).index(a) for a in symbols])

        if print_details:
            print("Sorted symbols:", sorted(symbols))

        self.circuit_parameters = self.add_weight(
            "circuit_parameters",
            shape=(len(self.circuit_symbols),),
            initializer=initializer,
            dtype=tf.float32,
            trainable=True,
        )

    def call(self, inputs):
        batch_dim = tf.gather(tf.shape(inputs), 0)
        tiled_circuits = tf.repeat(self.empty_circuit, repeats=batch_dim)

        if self.theta_generator is not None:
            theta = self.theta_generator(None)
        else:
            theta = self.circuit_parameters

        tiled_theta = tf.tile([theta], multiples=[batch_dim, 1])
        all_params = tf.concat([inputs, tiled_theta], axis=1)
        joined = tf.gather(all_params, self.indices, axis=1)

        return self.computation_layer([tiled_circuits, joined])

