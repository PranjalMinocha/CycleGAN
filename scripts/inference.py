"""Restore the saved Keras graph without compiling or importing training code."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
import tensorflow as tf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

class InstanceNormalization(tf.keras.layers.Layer):
    def __init__(self, axis=-1, epsilon=1e-3, center=True, scale=True, **kwargs):
        super().__init__(**kwargs)
        self.axis, self.epsilon, self.center, self.scale = axis, epsilon, center, scale
    def build(self, shape):
        if self.axis != -1 or len(shape) != 4:
            raise ValueError('Only the checkpoint NHWC feature-map normalization is supported.')
        if self.scale: self.gamma = self.add_weight(name='gamma', shape=(shape[-1],), initializer='ones')
        if self.center: self.beta = self.add_weight(name='beta', shape=(shape[-1],), initializer='zeros')
    def call(self, x):
        # Preserve the original std + epsilon, not sqrt(variance + epsilon).
        mean = tf.reduce_mean(x, axis=(1, 2), keepdims=True)
        std = tf.math.reduce_std(x, axis=(1, 2), keepdims=True)
        result = (x - mean) / (std + self.epsilon)
        if self.scale: result = result * self.gamma
        if self.center: result = result + self.beta
        return result

def checkpoint(direction):
    name = f'g_model_{direction}_002250.h5'
    original = ROOT / 'Generator Models' / name
    pointer = original.read_bytes()[:200]
    if pointer.startswith(b'version https://git-lfs.github.com/spec/v1'):
        lines = pointer.decode().splitlines()
        expected = lines[1].split(':')[1]
        size = int(lines[2].split()[1])
        candidates = [ROOT / '.git/inspection-checkpoints' / name, ROOT / '.artifacts/checkpoints' / name]
        path = next((p for p in candidates if p.exists()), None)
        if path is None: raise FileNotFoundError(f'Retrieve the original Git LFS object for {name}; see README.')
    else:
        path = original
        # IDs from the committed LFS objects, retained when Git materializes the files.
        expected = {'AtoB': 'e1470ae4ae8f41628089b1d82625aceac9bbed42ca4c06d79946091e4ec6f133', 'BtoA': '0dfd8198ff79746704687cd058323597d7b94bb0c0e5bd458160c6b8007fdc4e'}[direction]
        size = {'AtoB': 141316360, 'BtoA': 141316304}[direction]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected or path.stat().st_size != size: raise ValueError('Checkpoint hash/size mismatch')
    return path, digest

def restore(direction):
    path, digest = checkpoint(direction)
    nodes, objects = {}, {}
    with h5py.File(path, 'r') as f:
        config = json.loads(f.attrs['model_config'])['config']
        for layer in config['layers']:
            c, kind = layer['config'], layer['class_name']
            name = c['name']
            if kind == 'InputLayer':
                nodes[name] = tf.keras.Input(shape=tuple(c['batch_input_shape'][1:]), name=name)
                continue
            inbound = [nodes[n[0]] for n in layer['inbound_nodes'][0]]
            if kind in ('Conv2D', 'Conv2DTranspose'):
                fields = ['filters', 'kernel_size', 'strides', 'padding', 'data_format', 'dilation_rate', 'activation', 'use_bias']
                obj = getattr(tf.keras.layers, kind)(name=name, **{k:c[k] for k in fields if k in c})
            elif kind == 'InstanceNormalization':
                obj = InstanceNormalization(name=name, **{k:c[k] for k in ['axis','epsilon','center','scale']})
            elif kind == 'Activation': obj = tf.keras.layers.Activation(c['activation'], name=name)
            elif kind == 'Concatenate': obj = tf.keras.layers.Concatenate(axis=c['axis'], name=name)
            else: raise ValueError(f'Unsupported saved layer: {kind}')
            nodes[name] = obj(inbound if kind == 'Concatenate' else inbound[0])
            group = f['model_weights'][name]
            values = [np.asarray(group[w]) for w in group.attrs.get('weight_names', [])]
            if values: obj.set_weights(values)
            if len(obj.weights) != len(values): raise ValueError(f'Unrestored weights: {name}')
            objects[name] = obj
        model = tf.keras.Model(nodes[config['input_layers'][0][0]], nodes[config['output_layers'][0][0]])
    return model, {'checkpoint': path.name, 'sha256': digest, 'parameters': model.count_params(), 'layers':len(model.layers), 'originalKerasVersion':'2.8.0'}

def preprocess(path):
    # keras load_img default interpolation was nearest; preserve it explicitly.
    with Image.open(path) as im:
        pixels = np.asarray(im.convert('RGB').resize((256,256), Image.Resampling.NEAREST), dtype=np.float32)
    return (pixels - 127.5) / 127.5

def rgb8(tensor):
    return np.rint(np.clip((np.asarray(tensor) + 1) * 127.5, 0, 255)).astype(np.uint8)
