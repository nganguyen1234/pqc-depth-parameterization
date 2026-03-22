import numpy as np
import pandas as pd
import tensorflow as tf
import os
from joblib import Parallel, delayed

from .model import create_model, compile_model
from .generator import create_generator_model


def epochs_to_threshold(loss_history, threshold):
    for epoch, loss in enumerate(loss_history, start=1):
        if loss <= threshold:
            return epoch
    return np.nan


def compute_success_rate(losses, threshold):
    successes = [1 if l <= threshold else 0 for l in losses]
    return float(np.mean(successes))


def extract_theta(model):
    return model.layers[-1].get_weights()[0].copy()



def apply_near_zero_init(model, scale=0.01):

    pqc_layer = model.layers[-1]
    weights = pqc_layer.get_weights()

    theta = weights[0]

    theta = np.random.normal(0, scale, size=theta.shape)

    pqc_layer.set_weights([theta])

    return model


def get_deep_block_slices(model, shallow_block_size, n_blocks):
    pqc_layer = model.layers[-1]
    theta = pqc_layer.get_weights()[0]
    total_params = len(theta)
    zero_layer_size = total_params - shallow_block_size * n_blocks
    if zero_layer_size < 0:
        raise ValueError(
            f"Inconsistent sizes: total={total_params}, shallow_block={shallow_block_size}, n_blocks={n_blocks}"
        )
    slices = []
    for i in range(n_blocks):
        start = zero_layer_size + i * shallow_block_size
        end = start + shallow_block_size
        slices.append(slice(start, end))
    return slices


def inject_first_block(model, shallow_block, noise_scale=0.05):
    pqc_layer = model.layers[-1]
    weights = pqc_layer.get_weights()
    theta = weights[0].copy()
    n_blocks = theta.shape[0] // len(shallow_block)
    shallow_block_size = len(shallow_block)
    slices = get_deep_block_slices(model, shallow_block_size, n_blocks)
    first_slice = slices[0]
    noise = np.random.normal(0, noise_scale, size=shallow_block.shape)
    theta[first_slice] = shallow_block + noise
    weights[0] = theta
    pqc_layer.set_weights(weights)
    return model


def extract_shallow_block(model):

    pqc_layer = model.layers[-1]
    theta = pqc_layer.get_weights()[0]

    return theta.copy()

def train_shallow_blocks(shallow_config, x_train, y_train, x_test, y_test, k=10, epochs=200):

    all_blocks = []
    final_losses = []
    for i in range(k):

        print("Training shallow model", i+1)

        model, _, _, _ = create_model(**shallow_config)
        model = compile_model(model)

        history = model.fit(
            x_train,
            y_train,
            validation_data=(x_test,y_test),
            epochs=epochs,
            verbose=0
        )

        block = extract_shallow_block(model)

        all_blocks.append(block)
        final_losses.append(history.history["val_loss"][-1])

    return all_blocks, final_losses


def load_best_blocks(blocks, losses, k=10):

    idx = np.argsort(losses)[:k]

    return [blocks[i] for i in idx]


class GradientNormCallback(tf.keras.callbacks.Callback):

    def __init__(self, x_sample, y_sample):
        super().__init__()
        self.x_sample = tf.convert_to_tensor(x_sample, dtype=tf.float32)
        self.y_sample = tf.convert_to_tensor(y_sample, dtype=tf.float32)

        self.grad_norms = []
        self.val_losses = []

    def on_epoch_end(self, epoch, logs=None):

        with tf.GradientTape() as tape:

            preds = self.model(self.x_sample, training=True)

            loss = tf.reduce_mean(
                tf.square(self.y_sample - preds)
            )

        grads = tape.gradient(loss, self.model.trainable_variables)

        norms = []

        for g in grads:
            if g is not None:
                norms.append(tf.norm(g))

        grad_norm = tf.reduce_mean(norms).numpy()

        self.grad_norms.append(grad_norm)

        if logs and "val_loss" in logs:
            self.val_losses.append(logs["val_loss"])


def initialize_from_previous(model, prev_blocks, block_size, reuse_mode="average", noise_scale=0.05):
    pqc_layer = model.layers[-1]
    weights = pqc_layer.get_weights()
    theta = weights[0].copy()
    n_blocks = len(prev_blocks) + 1
    block_slices = get_deep_block_slices(model, block_size, n_blocks)

    for i in range(len(prev_blocks)):
        theta[block_slices[i]] = prev_blocks[i]

    template = np.mean(prev_blocks, axis=0) if reuse_mode == "average" else prev_blocks[-1]
    noise = np.random.normal(0, noise_scale, size=template.shape)
    theta[block_slices[-1]] = template + noise

    weights[0] = theta
    pqc_layer.set_weights(weights)
    return model


class BlockFreezeCallback(tf.keras.callbacks.Callback):
    def __init__(self, frozen_blocks):
        super().__init__()
        self.frozen_blocks = frozen_blocks

    def on_train_batch_end(self, batch, logs=None):
        pqc_layer = self.model.layers[-1]
        weights = pqc_layer.get_weights()
        theta = weights[0]
        for s, val in self.frozen_blocks:
            theta[s] = val
        pqc_layer.set_weights([theta])


def progressive_layerwise_training(
    config,
    depth,
    block_size,
    shallow_full_theta,
    x_train,
    y_train,
    x_test,
    y_test,
    epochs_new=10,
    epochs_joint=30,
):
    prev_blocks = []
    full_val_loss = []

    for d in range(1, depth + 1):
        local_config = dict(config)
        local_config["arch"] = [config["arch"][0], d]
        model, _, _, _ = create_model(**local_config)
        model = compile_model(model)

        if d == 1:
            pqc_layer = model.layers[-1]
            weights = pqc_layer.get_weights()
            if len(weights[0]) == len(shallow_full_theta):
                weights[0] = shallow_full_theta.copy()
            else:
                # Fallback if shapes differ unexpectedly.
                block_only = shallow_full_theta[-block_size:]
                slices = get_deep_block_slices(model, block_size, 1)
                theta = weights[0].copy()
                theta[slices[0]] = block_only
                weights[0] = theta
            pqc_layer.set_weights(weights)
            history = model.fit(
                x_train, y_train, validation_data=(x_test, y_test), epochs=epochs_joint, verbose=0
            )
            full_val_loss.extend(history.history["val_loss"])
        else:
            model = initialize_from_previous(model, prev_blocks, block_size)
            block_slices = get_deep_block_slices(model, block_size, d)
            frozen = [(block_slices[i], prev_blocks[i]) for i in range(len(prev_blocks))]

            history_new = model.fit(
                x_train,
                y_train,
                validation_data=(x_test, y_test),
                epochs=epochs_new,
                verbose=0,
                callbacks=[BlockFreezeCallback(frozen)],
            )
            full_val_loss.extend(history_new.history["val_loss"])

            history_joint = model.fit(
                x_train, y_train, validation_data=(x_test, y_test), epochs=epochs_joint, verbose=0
            )
            full_val_loss.extend(history_joint.history["val_loss"])

        theta_now = extract_theta(model)
        slices_now = get_deep_block_slices(model, block_size, d)
        prev_blocks = [theta_now[s].copy() for s in slices_now]

    return full_val_loss


def run_one_block(block, config, depth, block_size,
                  x_train, y_train, x_test, y_test, epochs,
                  thresholds=[0.05, 0.01]):

    results = {}

    # ---------------------------
    # RANDOM
    # ---------------------------

    model, _, _, _ = create_model(**config)
    model = compile_model(model)

    history = model.fit(
        x_train, y_train,
        validation_data=(x_test, y_test),
        epochs=epochs,
        verbose=0
    )

    val_loss = history.history["val_loss"]

    results["Random_loss"] = val_loss[-1]
    results["Random_tta"] = {
        thr: epochs_to_threshold(val_loss, thr) for thr in thresholds
    }

    # ---------------------------
    # NEAR ZERO
    # ---------------------------

    model, _, _, _ = create_model(**config)
    model = compile_model(model)
    model = apply_near_zero_init(model)

    history = model.fit(
        x_train, y_train,
        validation_data=(x_test, y_test),
        epochs=epochs,
        verbose=0
    )

    val_loss = history.history["val_loss"]

    results["NearZero_loss"] = val_loss[-1]
    results["NearZero_tta"] = {
        thr: epochs_to_threshold(val_loss, thr) for thr in thresholds
    }

    # ---------------------------
    # REUSE FIRST BLOCK
    # ---------------------------

    model, _, _, _ = create_model(**config)
    model = compile_model(model)

    model = inject_first_block(model, block)

    history = model.fit(
        x_train, y_train,
        validation_data=(x_test, y_test),
        epochs=epochs,
        verbose=0
    )

    val_loss = history.history["val_loss"]

    results["Reuse_loss"] = val_loss[-1]
    results["Reuse_tta"] = {
        thr: epochs_to_threshold(val_loss, thr) for thr in thresholds
    }

    # ---------------------------
    # GENERATOR
    # ---------------------------

    model = create_generator_model(
        depth, block_size, config, block
    )

    model = compile_model(model)

    history = model.fit(
        x_train, y_train,
        validation_data=(x_test, y_test),
        epochs=epochs,
        verbose=0
    )

    val_loss = history.history["val_loss"]

    results["Generator_loss"] = val_loss[-1]
    results["Generator_tta"] = {
        thr: epochs_to_threshold(val_loss, thr) for thr in thresholds
    }

    return results

def run_depth_sweep(shallow_config, deep_config, x_train, y_train, x_test, y_test, depths, epochs=200,k_shallow=10,k_best=5, thresholds=(0.05, 0.01),track_history=False, include_layerwise=False):

    blocks, losses = train_shallow_blocks(
        shallow_config,x_train, y_train, x_test, y_test
    )

    best_blocks = load_best_blocks(blocks, losses)

    block_size = len(best_blocks[0])

    thresholds = [0.05, 0.01]

    results = {}

    for depth in depths:

        print("\nDepth", depth)

        config = dict(deep_config)
        config["arch"] = [4, depth]

        parallel_results = Parallel(
            n_jobs=min(len(best_blocks), os.cpu_count())
        )(
            delayed(run_one_block)(
                block, config, depth, block_size,
                x_train, y_train, x_test, y_test,
                epochs, thresholds
            )
            for block in best_blocks
        )

        methods = ["Random", "NearZero", "Reuse", "Generator"]

        losses = {m: [] for m in methods}
        tta = {thr: {m: [] for m in methods} for thr in thresholds}

        for res in parallel_results:

            for m in methods:

                losses[m].append(res[f"{m}_loss"])

                for thr in thresholds:
                    tta[thr][m].append(res[f"{m}_tta"][thr])

        results[depth] = {}

        for m in methods:

            results[depth][f"{m}_MSE_mean"] = np.mean(losses[m])
            results[depth][f"{m}_MSE_std"] = np.std(losses[m])

            results[depth][f"{m}_success"] = compute_success_rate(
                losses[m], thresholds[0]
            )

            for thr in thresholds:

                arr = np.array(tta[thr][m], dtype=float)

                results[depth][f"{m}_tta_{thr}"] = np.nanmean(arr)

    return pd.DataFrame(results).T


def run_all_ansatz(
    ansatz_list,
    shallow_config,
    func_data,
    depths,
    epochs=200,
    thresholds=(0.05,),
    track_history=False,
    include_layerwise=True,
):
    x_train, y_train, x_test, y_test = func_data
    results_all = {}
    histories_all = {}
    for name, deep_cfg in ansatz_list:
        print(f"\n========== Ansatz {name} ==========")
        df = run_depth_sweep(
            shallow_config=shallow_config,
            deep_config=deep_cfg,
            x_train=x_train,
            y_train=y_train,
            x_test=x_test,
            y_test=y_test,
            depths=depths,
            epochs=epochs,
            thresholds=thresholds,
            track_history=track_history,
            include_layerwise=include_layerwise,
        )
        results_all[name] = df
    return results_all

