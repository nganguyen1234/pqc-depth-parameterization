import cirq
import tensorflow as tf

from .quantum_layer import InputLayer, PQCCustomized
from .quantum_circuit import create_pqc_circuit, create_measurement


def create_model(
    arch=(3, 5),
    zero_layer=True,
    trainable_input=False,
    data_reupload=True,
    activation=None,
    entanglement_layers=2,
    entanglement_gate="CRX",
    entanglement_type="linear",
    input_gates=None,
    unitary_gates=None,
    n_states=1,
    repetitions=None,
    print_details=False,
):
    if input_gates is None:
        input_gates = [cirq.rx]
    if unitary_gates is None:
        unitary_gates = [cirq.ry, cirq.rz]

    input_symbols, trainable_symbols, circuit = create_pqc_circuit(
        num_qubits=arch[0],
        layers=arch[1],
        data_reupload=data_reupload,
        trainable_input=trainable_input,
        zero_layer=zero_layer,
        entanglement_layers=entanglement_layers,
        entanglement_gate=entanglement_gate,
        entanglement_type=entanglement_type,
        input_gates=input_gates,
        unitary_gates=unitary_gates,
    )

    measurement = create_measurement(num_qubits=arch[0])

    input_layer = InputLayer(
        input_symbols=input_symbols,
        n_input=n_states,
        trainable_input=trainable_input,
        activation=activation,
        name="specific_input",
    )
    circuit_layer = PQCCustomized(
        model_circuit=circuit,
        input_symbols=input_symbols,
        circuit_symbols=trainable_symbols,
        operators=measurement,
        repetitions=repetitions,
        print_details=print_details,
        name="pqc_circuit",
    )

    input_shape = tf.keras.layers.Input(shape=(n_states,), dtype=tf.float32)
    model = tf.keras.Sequential([input_shape, input_layer, circuit_layer])

    return model, circuit, len(input_symbols), len(trainable_symbols)


def compile_model(model, optimizer="adam", loss="mse"):
    model.compile(optimizer=optimizer, loss=loss)
    return model

