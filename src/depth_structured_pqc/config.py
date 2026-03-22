import cirq


ANSATZ = ["WSW"]

FUNC_CONFIGS = [
    dict(degree=4, load_coefficients="c_50_a"),
    dict(degree=6, load_coefficients="c_50_a"),
    dict(degree=8, load_coefficients="c_50_a"),
    dict(degree=6, load_coefficients="c_100_a"),
]


QUANTUM_CONFIG_SHALLOW = dict(
    arch=[4, 1],
    zero_layer=True,
    trainable_input=False,
    data_reupload=True,
    activation=None,
    entanglement_layers=1,
    entanglement_gate="CRX",
    entanglement_type="linear",
    input_gates=[cirq.rx],
    unitary_gates=[cirq.ry, cirq.rz],
    repetitions=None,
)

QUANTUM_CONFIG_DEEP = dict(
    arch=[4, 5],
    zero_layer=True,
    trainable_input=False,
    data_reupload=True,
    activation=None,
    entanglement_layers=2,
    entanglement_gate="CRX",
    entanglement_type="linear",
    input_gates=[cirq.rx],
    unitary_gates=[cirq.ry, cirq.rz],
    repetitions=None,
)


def build_ansatz_list(base_deep_config):
    return [
        ("WSW_linear_CRX", dict(base_deep_config)),
        (
            "WSW_CAN_strong",
            {**base_deep_config, "entanglement_gate": "CAN"},
        ),
        (
            "WSW_linear_CZ",
            {**base_deep_config, "entanglement_gate": "CZ"},
        ),
    ]

