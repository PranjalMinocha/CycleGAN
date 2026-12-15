# Inference and result methodology

The HDF5 checkpoint model configurations, rather than the tutorial's architecture name, determine the inference graph. Both files were created with Keras 2.8.0. `scripts/inference.py` restores their Functional graph using TensorFlow 2.20.0 / current Keras, reads every saved tensor by its original layer name, checks all weight counts/shapes, and fails on unknown layer types. The training modules are not imported and the model is not compiled or retrained.

Each generator has 73 layers and 35,276,553 trainable parameters: 22 Conv2D, two Conv2DTranspose, 24 InstanceNormalization, nine Concatenate, 15 Activation, and one input. The blocks concatenate rather than add their inputs. Spatial padding, strides, channel order, convolution biases, and tanh output follow the saved configuration.

Normalization reduces spatial axes separately for each image and channel, then computes `(x - mean) / (standard_deviation + 0.001)`, followed by the saved gamma and beta. Moving epsilon under the square root would change the model. Tests compare this operation against independent NumPy arithmetic, including learned affine parameters and constant inputs. This is not a claim of bitwise parity against an executed Keras 2.8 environment; that legacy environment was not installed.

Inputs are converted to three-channel RGB, resized from 181×217 to 256×256 using nearest-neighbor interpolation (the original `load_img` default), and scaled with `(pixel - 127.5) / 127.5`. Eight source images per domain are selected at evenly spaced positions in numerical filename order. The full source pool contains 43 T1 and 46 T2 slices. They come from folders used by the notebook for training; selection does not establish held-out status or paired ground truth.

The forward output in float32 is fed directly into the reverse generator. No clipping, PNG quantization, resizing, or display conversion intervenes in the cycle. For display only, values are mapped from [-1,1] to [0,255], clipped and rounded to uint8. Output images are exported as RGB even though the inputs are grayscale.

For cycle error, `delta = (reconstruction - input) / 2` maps differences to the [0,1] intensity scale. MAE is `mean(abs(delta))` across all channels and pixels. RMSE is `sqrt(mean(delta**2))`. The error image averages absolute error across channels, then maps values linearly from black at 0 through red at 0.5 to yellow at 1. It is not individually contrast-normalized. PNG images are rounded display artifacts; metrics are calculated from unquantized tensors.

The gallery and output checksums validate published artifacts. They do not measure translation accuracy, anatomical preservation, generalization, or medical usefulness. No paired target or held-out evaluation is claimed.

The source images were already committed in the project. No new patient images or uploads are used. Source-data provenance beyond those repository files is not established here.
