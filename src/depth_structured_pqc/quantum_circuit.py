import cirq
import sympy
import numpy as np


def _to_tuple(a):
    try:
        return tuple(_to_tuple(i) for i in a)
    except TypeError:
        return a


def _flatten_tuple(nested):
    out = ()
    for item in nested:
        if isinstance(item, tuple):
            out += _flatten_tuple(item)
        else:
            out += (item,)
    return out


def _new_param(symbol_name, qubit, position, layer=None):
    if layer is not None:
        return sympy.symbols(f"{symbol_name}_{qubit}_{layer}_{position}")
    return sympy.symbols(f"{symbol_name}_{qubit}_{position}")


def create_measurement(num_qubits=1, measurement_position=-1):
    qubits = cirq.GridQubit.rect(1, num_qubits)
    return [cirq.Z(qubits[measurement_position])]


def create_input(qubit, q_idx, symbol_name, layer, input_gates):
    circuit = cirq.Circuit()
    symbols = []
    for i, gate in enumerate(input_gates):
        p = _new_param(symbol_name, q_idx, i, layer)
        symbols.append(p)
        circuit += gate(p).on(qubit)
    return circuit, _to_tuple(symbols)


def create_unitary(qubit, q_idx, layer, rot_counter, unitary_gates):
    circuit = cirq.Circuit()
    symbols = []
    for i, gate in enumerate(unitary_gates):
        p = _new_param("train", q_idx, rot_counter + i, layer)
        symbols.append(p)
        circuit += gate(p).on(qubit)
    return circuit, _to_tuple(symbols)


def _create_entanglement(num_qubits, layer, ent_layer, entanglement_gate, entanglement_type):
    circuit = cirq.Circuit()
    qubits = cirq.GridQubit.rect(1, num_qubits)
    params = ()

    if num_qubits == 1:
        return circuit, params

    qubit_range = range(num_qubits) if "cyclic" in entanglement_type else range(num_qubits - 1)
    for i in qubit_range:
        control = i
        target = (i + 1) % num_qubits

        if entanglement_gate == "CZ":
            circuit += cirq.CZ(qubits[control], qubits[target])
        elif entanglement_gate == "CNOT":
            circuit += cirq.CNOT(qubits[control], qubits[target])
        elif entanglement_gate == "CRX":
            p = _new_param("train_ent", target, ent_layer, layer)
            op = cirq.rx(p).on(qubits[target]).controlled_by(qubits[control])
            circuit += op
            params += (p,)
        elif entanglement_gate == "CAN":
            # Lightweight CAN approximation with XX/YY/ZZ trainable exponents.
            for k, gate_cls in enumerate([cirq.XXPowGate, cirq.YYPowGate, cirq.ZZPowGate]):
                p = _new_param("train_can", target, 3 * ent_layer + k, layer)
                circuit += gate_cls(exponent=p * 2 / np.pi, global_shift=-0.5).on(
                    qubits[target], qubits[control]
                )
                params += (p,)
        else:
            raise ValueError(f"Unsupported entanglement_gate: {entanglement_gate}")

    return circuit, params


def _create_parameterized_layer(
    num_qubits,
    layer,
    entanglement_layers,
    entanglement_gate,
    entanglement_type,
    unitary_gates,
):
    circuit = cirq.Circuit()
    qubits = cirq.GridQubit.rect(1, num_qubits)
    symbols = ()

    for e_l in range(entanglement_layers):
        for q_i, q in enumerate(qubits):
            c_u, s_u = create_unitary(q, q_i, layer, e_l * len(unitary_gates), unitary_gates)
            circuit += c_u
            symbols += s_u

        c_e, s_e = _create_entanglement(
            num_qubits, layer, e_l, entanglement_gate=entanglement_gate, entanglement_type=entanglement_type
        )
        circuit += c_e
        symbols += s_e

    return circuit, _flatten_tuple(symbols)


def create_pqc_circuit(
    num_qubits,
    layers,
    data_reupload=True,
    trainable_input=False,
    zero_layer=True,
    entanglement_layers=1,
    entanglement_gate="CRX",
    entanglement_type="linear",
    input_gates=None,
    unitary_gates=None,
):
    if input_gates is None:
        input_gates = [cirq.rx]
    if unitary_gates is None:
        unitary_gates = [cirq.ry, cirq.rz]

    circuit = cirq.Circuit()
    qubits = cirq.GridQubit.rect(1, num_qubits)
    input_name = "in_train" if trainable_input else "in"
    input_symbols = ()
    trainable_symbols = ()

    for l in range(layers + 1):
        if l == 0 and zero_layer:
            c0, s0 = _create_parameterized_layer(
                num_qubits,
                layer=l,
                entanglement_layers=entanglement_layers,
                entanglement_gate=entanglement_gate,
                entanglement_type=entanglement_type,
                unitary_gates=unitary_gates,
            )
            circuit += c0
            trainable_symbols += s0
        elif l > 0:
            if l == 1 or data_reupload:
                for q_i, q in enumerate(qubits):
                    cin, sin = create_input(q, q_i, input_name, l, input_gates)
                    circuit += cin
                    input_symbols += sin

            cl, sl = _create_parameterized_layer(
                num_qubits,
                layer=l,
                entanglement_layers=entanglement_layers,
                entanglement_gate=entanglement_gate,
                entanglement_type=entanglement_type,
                unitary_gates=unitary_gates,
            )
            circuit += cl
            trainable_symbols += sl

    return _flatten_tuple(input_symbols), _flatten_tuple(trainable_symbols), circuit

