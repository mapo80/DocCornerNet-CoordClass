"""
DocCornerNetV3: Document Corner Detection with SimCC (TensorFlow/Keras).

Architecture:
- Backbone: MobileNetV3Small/Large (alpha width multiplier, optional minimalistic variant)
- Neck: Mini-FPN merging C2 (56x56), C3 (28x28), C4 (14x14)
- Head: SimCC - direct 1D coordinate classification (MMPose style)
- Output: 4 corner coordinates + document presence score

SimCC (Simple Coordinate Classification) - MMPose style:
- Predicts X and Y coordinates as 1D classification problems
- Features are processed through FC layers to produce logits directly
- NO 2D heatmap intermediate - direct 1D prediction
- Soft-argmax decodes logits to continuous coordinates
- More efficient than 2D heatmaps, maintains sub-pixel precision

Target: <1M parameters, IoU >= 0.99 at 224x224
"""

import tensorflow as tf
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.utils import register_keras_serializable


@register_keras_serializable(package="doccorner")
class AxisMean(layers.Layer):
    def __init__(self, axis: int, impl: str = "mean", **kwargs):
        super().__init__(**kwargs)
        self.axis = int(axis)
        self.impl = str(impl).lower().strip()
        self._h = None
        self._w = None
        self._c = None
        self._filter_full = None
        self._filter_2 = None
        self._filter_rem = None
        self._filters_strided = None
        self._strides_strided = None
        self._steps = 0
        self._rem = 1

    def build(self, input_shape):
        if len(input_shape) != 4:
            raise ValueError(f"AxisMean expects rank-4 NHWC input, got shape={input_shape}")
        h, w, c = input_shape[1], input_shape[2], input_shape[3]
        if h is None or w is None or c is None:
            raise ValueError("AxisMean requires static H/W/C for TFLite/XNNPACK-friendly export.")
        self._h = int(h)
        self._w = int(w)
        self._c = int(c)

        impl = self.impl
        if impl == "mean":
            super().build(input_shape)
            return

        if self.axis not in (1, 2):
            raise ValueError(f"AxisMean supports only axis=1 or axis=2, got axis={self.axis}")

        if impl == "avgpool":
            super().build(input_shape)
            return

        if impl == "dwconv_full":
            if self.axis == 1:
                k = np.ones((self._h, 1, self._c, 1), dtype=np.float32) / float(self._h)
            else:
                k = np.ones((1, self._w, self._c, 1), dtype=np.float32) / float(self._w)
            self._filter_full = tf.constant(k, dtype=tf.float32, name=f"{self.name}_dwfilter_full")
            super().build(input_shape)
            return

        if impl == "dwconv_strided":
            length = self._h if self.axis == 1 else self._w
            filters = []
            strides = []
            factors = (8, 4, 2)
            while length > 1:
                k = None
                for f in factors:
                    if length % f == 0:
                        k = f
                        break
                if k is None:
                    k = int(length)
                if self.axis == 1:
                    kk = np.ones((k, 1, self._c, 1), dtype=np.float32) / float(k)
                    filters.append(tf.constant(kk, dtype=tf.float32, name=f"{self.name}_dwfilter_k{k}"))
                    strides.append([1, k, 1, 1])
                else:
                    kk = np.ones((1, k, self._c, 1), dtype=np.float32) / float(k)
                    filters.append(tf.constant(kk, dtype=tf.float32, name=f"{self.name}_dwfilter_k{k}"))
                    strides.append([1, 1, k, 1])
                length //= k
            self._filters_strided = filters
            self._strides_strided = strides
            super().build(input_shape)
            return

        if impl == "dwconv_pyramid":
            length = self._h if self.axis == 1 else self._w
            steps = 0
            while length > 1 and (length % 2 == 0):
                steps += 1
                length //= 2
            self._steps = int(steps)
            self._rem = int(length)

            if self.axis == 1:
                k2 = np.ones((2, 1, self._c, 1), dtype=np.float32) * 0.5
                self._filter_2 = tf.constant(k2, dtype=tf.float32, name=f"{self.name}_dwfilter2")
                if self._rem > 1:
                    krem = np.ones((self._rem, 1, self._c, 1), dtype=np.float32) / float(self._rem)
                    self._filter_rem = tf.constant(krem, dtype=tf.float32, name=f"{self.name}_dwfilter_rem")
            else:
                k2 = np.ones((1, 2, self._c, 1), dtype=np.float32) * 0.5
                self._filter_2 = tf.constant(k2, dtype=tf.float32, name=f"{self.name}_dwfilter2")
                if self._rem > 1:
                    krem = np.ones((1, self._rem, self._c, 1), dtype=np.float32) / float(self._rem)
                    self._filter_rem = tf.constant(krem, dtype=tf.float32, name=f"{self.name}_dwfilter_rem")
            super().build(input_shape)
            return

        raise ValueError(f"Unsupported AxisMean impl='{self.impl}'")
        super().build(input_shape)

    def call(self, inputs):
        if self.impl == "mean":
            return tf.reduce_mean(inputs, axis=self.axis)

        if self._h is None or self._w is None or self._c is None:
            raise RuntimeError("AxisMean is not built.")

        if self.impl == "avgpool":
            if self.axis == 1:
                x = tf.nn.avg_pool2d(inputs, ksize=(self._h, 1), strides=(1, 1), padding="VALID")
                return tf.reshape(x, [-1, self._w, self._c])
            x = tf.nn.avg_pool2d(inputs, ksize=(1, self._w), strides=(1, 1), padding="VALID")
            return tf.reshape(x, [-1, self._h, self._c])

        if self.impl == "dwconv_full":
            if self._filter_full is None:
                raise RuntimeError("AxisMean dwconv_full filter missing.")
            x = tf.nn.depthwise_conv2d(inputs, self._filter_full, strides=[1, 1, 1, 1], padding="VALID")
            if self.axis == 1:
                return tf.reshape(x, [-1, self._w, self._c])
            return tf.reshape(x, [-1, self._h, self._c])

        if self.impl == "dwconv_strided":
            if self._filters_strided is None or self._strides_strided is None:
                raise RuntimeError("AxisMean dwconv_strided filters missing.")
            x = inputs
            for f, s in zip(self._filters_strided, self._strides_strided):
                x = tf.nn.depthwise_conv2d(x, f, strides=s, padding="VALID")
            if self.axis == 1:
                return tf.reshape(x, [-1, self._w, self._c])
            return tf.reshape(x, [-1, self._h, self._c])

        if self.impl == "dwconv_pyramid":
            if self._filter_2 is None:
                raise RuntimeError("AxisMean dwconv_pyramid filter2 missing.")
            x = inputs
            if self.axis == 1:
                for _ in range(self._steps):
                    x = tf.nn.depthwise_conv2d(x, self._filter_2, strides=[1, 2, 1, 1], padding="VALID")
                if self._rem > 1:
                    if self._filter_rem is None:
                        raise RuntimeError("AxisMean dwconv_pyramid filter_rem missing.")
                    x = tf.nn.depthwise_conv2d(x, self._filter_rem, strides=[1, 1, 1, 1], padding="VALID")
                return tf.reshape(x, [-1, self._w, self._c])

            for _ in range(self._steps):
                x = tf.nn.depthwise_conv2d(x, self._filter_2, strides=[1, 1, 2, 1], padding="VALID")
            if self._rem > 1:
                if self._filter_rem is None:
                    raise RuntimeError("AxisMean dwconv_pyramid filter_rem missing.")
                x = tf.nn.depthwise_conv2d(x, self._filter_rem, strides=[1, 1, 1, 1], padding="VALID")
            return tf.reshape(x, [-1, self._h, self._c])

        raise ValueError(f"Unsupported AxisMean impl='{self.impl}'")

    def get_config(self):
        config = super().get_config()
        config.update({"axis": self.axis, "impl": self.impl})
        return config


@register_keras_serializable(package="doccorner")
class Resize1D(layers.Layer):
    def __init__(self, target_length: int, method: str = "bilinear", **kwargs):
        super().__init__(**kwargs)
        self.target_length = int(target_length)
        self.method = str(method)

    def call(self, inputs):
        # inputs: [B, L, C] -> [B, target_length, C]
        channels = inputs.shape[-1]
        if channels is None:
            raise ValueError("Resize1D requires a known channel dimension for TFLite/XNNPACK-friendly export.")
        length = inputs.shape[1]
        if length is None:
            raise ValueError("Resize1D requires a known length dimension for TFLite/XNNPACK-friendly export.")
        # Avoid EXPAND_DIMS: reshape to 4D for RESIZE_BILINEAR.
        x = tf.reshape(inputs, [-1, int(length), 1, int(channels)])  # [B, L, 1, C]
        x = tf.image.resize(x, size=(self.target_length, 1), method=self.method)
        # Avoid STRIDED_SLICE (often not delegated): reshape away the singleton width dimension.
        return tf.reshape(x, [-1, self.target_length, int(channels)])

    def get_config(self):
        config = super().get_config()
        config.update({"target_length": self.target_length, "method": self.method})
        return config


@register_keras_serializable(package="doccorner")
class Broadcast1D(layers.Layer):
    def __init__(self, target_length: int, **kwargs):
        super().__init__(**kwargs)
        self.target_length = int(target_length)
        self._channels = None
        self._ones = None

    def build(self, input_shape):
        channels = input_shape[-1]
        if channels is None:
            raise ValueError("Broadcast1D requires a known channel dimension for TFLite/XNNPACK-friendly export.")
        self._channels = int(channels)
        # Constant ones used to broadcast from [B,1,C] -> [B,target_length,C] via MUL broadcasting.
        self._ones = tf.constant(
            np.ones((1, self.target_length, 1), dtype=np.float32),
            dtype=tf.float32,
            name=f"{self.name}_ones",
        )
        super().build(input_shape)

    def call(self, inputs):
        # inputs: [B, C] -> [B, target_length, C]
        if self._channels is None or self._ones is None:
            raise RuntimeError("Broadcast1D is not built.")
        x = tf.reshape(inputs, [-1, 1, self._channels])
        # Cast ones to input dtype for mixed precision compatibility
        ones = tf.cast(self._ones, inputs.dtype)
        # Broadcast along the length dimension without TILE.
        return x * ones

    def get_config(self):
        config = super().get_config()
        config.update({"target_length": self.target_length})
        return config


@register_keras_serializable(package="doccorner")
class Conv1DAsConv2D(layers.Layer):
    """
    XNNPACK-friendly Conv1D equivalent implemented as:
      [B,L,C] -> RESHAPE -> [B,1,L,C] -> CONV_2D -> RESHAPE -> [B,L,F]

    This avoids EXPAND_DIMS/SQUEEZE patterns that prevent full delegation for int8 graphs.
    """

    def __init__(
        self,
        filters: int,
        kernel_size: int,
        strides: int = 1,
        padding: str = "same",
        use_bias: bool = True,
        kernel_initializer="glorot_uniform",
        bias_initializer="zeros",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.filters = int(filters)
        self.kernel_size = int(kernel_size)
        self.strides = int(strides)
        self.padding = str(padding).lower().strip()
        self.use_bias = bool(use_bias)
        self.kernel_initializer = keras.initializers.get(kernel_initializer)
        self.bias_initializer = keras.initializers.get(bias_initializer)

        self._length = None
        self._in_ch = None
        self._out_len = None
        self.kernel = None
        self.bias = None

    def build(self, input_shape):
        if len(input_shape) != 3:
            raise ValueError(f"Conv1DAsConv2D expects rank-3 input [B,L,C], got shape={input_shape}")
        length = input_shape[1]
        in_ch = input_shape[2]
        if length is None or in_ch is None:
            raise ValueError("Conv1DAsConv2D requires static L/C for TFLite/XNNPACK-friendly export.")
        if self.padding not in {"same", "valid"}:
            raise ValueError(f"Unsupported padding='{self.padding}'")
        if self.strides < 1:
            raise ValueError("strides must be >= 1")

        self._length = int(length)
        self._in_ch = int(in_ch)

        if self.padding == "same":
            self._out_len = int(np.ceil(self._length / self.strides))
        else:
            self._out_len = max(0, int(np.floor((self._length - self.kernel_size) / self.strides) + 1))

        self.kernel = self.add_weight(
            name="kernel",
            shape=(self.kernel_size, self._in_ch, self.filters),
            initializer=self.kernel_initializer,
            trainable=True,
        )
        if self.use_bias:
            self.bias = self.add_weight(
                name="bias",
                shape=(self.filters,),
                initializer=self.bias_initializer,
                trainable=True,
            )
        super().build(input_shape)

    def call(self, inputs):
        if self._length is None or self._in_ch is None or self._out_len is None or self.kernel is None:
            raise RuntimeError("Conv1DAsConv2D is not built.")

        x = tf.reshape(inputs, [-1, 1, self._length, self._in_ch])
        k = tf.reshape(self.kernel, [1, self.kernel_size, self._in_ch, self.filters])
        y = tf.nn.conv2d(
            x,
            k,
            strides=[1, 1, self.strides, 1],
            padding=self.padding.upper(),
        )
        if self.use_bias and self.bias is not None:
            y = tf.nn.bias_add(y, self.bias)
        return tf.reshape(y, [-1, self._out_len, self.filters])

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "filters": self.filters,
                "kernel_size": self.kernel_size,
                "strides": self.strides,
                "padding": self.padding,
                "use_bias": self.use_bias,
                "kernel_initializer": keras.initializers.serialize(self.kernel_initializer),
                "bias_initializer": keras.initializers.serialize(self.bias_initializer),
            }
        )
        return config


@register_keras_serializable(package="doccorner")
class GlobalAveragePool2DAsAvgPool(layers.Layer):
    """GlobalAveragePooling2D replacement with multiple implementations."""

    def __init__(self, impl: str = "mean", **kwargs):
        super().__init__(**kwargs)
        self.impl = str(impl).lower().strip()
        self._h = None
        self._w = None
        self._c = None
        self._filter_full = None
        self._filters_strided = None
        self._strides_strided = None
        self._filter_2x2 = None
        self._filter_2x1 = None
        self._filter_1x2 = None
        self._filter_final = None
        self._plan = None

    def build(self, input_shape):
        if len(input_shape) != 4:
            raise ValueError(f"GlobalAveragePool2DAsAvgPool expects rank-4 NHWC input, got shape={input_shape}")
        h, w, c = input_shape[1], input_shape[2], input_shape[3]
        if h is None or w is None or c is None:
            raise ValueError("GlobalAveragePool2DAsAvgPool requires static H/W/C for TFLite/XNNPACK-friendly export.")
        self._h = int(h)
        self._w = int(w)
        self._c = int(c)

        impl = self.impl
        if impl == "mean":
            super().build(input_shape)
            return

        if impl == "avgpool":
            super().build(input_shape)
            return

        if impl == "dwconv_full":
            k = np.ones((self._h, self._w, self._c, 1), dtype=np.float32) / float(self._h * self._w)
            self._filter_full = tf.constant(k, dtype=tf.float32, name=f"{self.name}_dwfilter_full")
            super().build(input_shape)
            return

        if impl == "dwconv_strided":
            hh = int(self._h)
            ww = int(self._w)
            filters = []
            strides = []
            factors = (8, 4, 2)
            while hh > 1 or ww > 1:
                if hh <= 1:
                    kh = 1
                else:
                    kh = None
                    for f in factors:
                        if hh % f == 0:
                            kh = f
                            break
                    if kh is None:
                        kh = int(hh)
                if ww <= 1:
                    kw = 1
                else:
                    kw = None
                    for f in factors:
                        if ww % f == 0:
                            kw = f
                            break
                if kw is None:
                    kw = int(ww)

                k = np.ones((kh, kw, self._c, 1), dtype=np.float32) / float(kh * kw)
                filters.append(tf.constant(k, dtype=tf.float32, name=f"{self.name}_dwfilter_{kh}x{kw}"))
                strides.append([1, kh, kw, 1])
                hh //= kh
                ww //= kw

            self._filters_strided = filters
            self._strides_strided = strides
            super().build(input_shape)
            return

        if impl == "dwconv_pyramid":
            self._filter_2x2 = tf.constant(
                np.ones((2, 2, self._c, 1), dtype=np.float32) * 0.25,
                dtype=tf.float32,
                name=f"{self.name}_dwfilter2x2",
            )
            self._filter_2x1 = tf.constant(
                np.ones((2, 1, self._c, 1), dtype=np.float32) * 0.5,
                dtype=tf.float32,
                name=f"{self.name}_dwfilter2x1",
            )
            self._filter_1x2 = tf.constant(
                np.ones((1, 2, self._c, 1), dtype=np.float32) * 0.5,
                dtype=tf.float32,
                name=f"{self.name}_dwfilter1x2",
            )

            plan = []
            hh = self._h
            ww = self._w
            while (hh > 1) or (ww > 1):
                if (hh > 1) and (ww > 1) and (hh % 2 == 0) and (ww % 2 == 0):
                    plan.append(("2x2", 2, 2))
                    hh //= 2
                    ww //= 2
                    continue
                if (hh > 1) and (hh % 2 == 0):
                    plan.append(("2x1", 2, 1))
                    hh //= 2
                    continue
                if (ww > 1) and (ww % 2 == 0):
                    plan.append(("1x2", 1, 2))
                    ww //= 2
                    continue
                break

            if hh > 1 or ww > 1:
                plan.append(("final", hh, ww))
                k = np.ones((hh, ww, self._c, 1), dtype=np.float32) / float(hh * ww)
                self._filter_final = tf.constant(k, dtype=tf.float32, name=f"{self.name}_dwfilter_final")
                hh = 1
                ww = 1

            if hh != 1 or ww != 1:
                raise RuntimeError(f"GlobalAveragePool2DAsAvgPool reduction plan did not reach 1x1: got {hh}x{ww}")

            self._plan = plan
            super().build(input_shape)
            return

        raise ValueError(f"Unsupported GlobalAveragePool2DAsAvgPool impl='{self.impl}'")
        super().build(input_shape)

    def call(self, inputs):
        if self._h is None or self._w is None or self._c is None:
            raise RuntimeError("GlobalAveragePool2DAsAvgPool is not built.")
        if self.impl == "mean":
            return tf.reduce_mean(inputs, axis=(1, 2))

        if self.impl == "avgpool":
            x = tf.nn.avg_pool2d(inputs, ksize=(self._h, self._w), strides=(1, 1), padding="VALID")
            return tf.reshape(x, [-1, self._c])

        if self.impl == "dwconv_full":
            if self._filter_full is None:
                raise RuntimeError("GlobalAveragePool2DAsAvgPool dwconv_full filter missing.")
            x = tf.nn.depthwise_conv2d(inputs, self._filter_full, strides=[1, 1, 1, 1], padding="VALID")
            return tf.reshape(x, [-1, self._c])

        if self.impl == "dwconv_strided":
            if self._filters_strided is None or self._strides_strided is None:
                raise RuntimeError("GlobalAveragePool2DAsAvgPool dwconv_strided filters missing.")
            x = inputs
            for f, s in zip(self._filters_strided, self._strides_strided):
                x = tf.nn.depthwise_conv2d(x, f, strides=s, padding="VALID")
            return tf.reshape(x, [-1, self._c])

        if self.impl == "dwconv_pyramid":
            if self._plan is None:
                raise RuntimeError("GlobalAveragePool2DAsAvgPool dwconv_pyramid plan missing.")
            if self._filter_2x2 is None or self._filter_2x1 is None or self._filter_1x2 is None:
                raise RuntimeError("GlobalAveragePool2DAsAvgPool dwconv_pyramid filters missing.")

            x = inputs
            for kind, _kh, _kw in self._plan:
                if kind == "2x2":
                    x = tf.nn.depthwise_conv2d(x, self._filter_2x2, strides=[1, 2, 2, 1], padding="VALID")
                elif kind == "2x1":
                    x = tf.nn.depthwise_conv2d(x, self._filter_2x1, strides=[1, 2, 1, 1], padding="VALID")
                elif kind == "1x2":
                    x = tf.nn.depthwise_conv2d(x, self._filter_1x2, strides=[1, 1, 2, 1], padding="VALID")
                elif kind == "final":
                    if self._filter_final is None:
                        raise RuntimeError("GlobalAveragePool2DAsAvgPool dwconv_pyramid final filter missing.")
                    x = tf.nn.depthwise_conv2d(x, self._filter_final, strides=[1, 1, 1, 1], padding="VALID")
                else:
                    raise RuntimeError(f"Unexpected reduction kind='{kind}'")
            return tf.reshape(x, [-1, self._c])

        raise ValueError(f"Unsupported GlobalAveragePool2DAsAvgPool impl='{self.impl}'")

    def get_config(self):
        config = super().get_config()
        config.update({"impl": self.impl})
        return config


@register_keras_serializable(package="doccorner")
class GlobalMaxPool2DAsMaxPool(layers.Layer):
    """Global max pooling as one max pooling whose window is the whole map: [B, H, W, C] -> [B, C].

    TFLite gets a MAX_POOL_2D, which XNNPACK runs in int8 inside the partition of the model; the same operation in
    training and in the export (no REDUCE_MAX).
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._h = None
        self._w = None
        self._c = None

    def build(self, input_shape):
        if len(input_shape) != 4:
            raise ValueError(f"GlobalMaxPool2DAsMaxPool expects rank-4 NHWC input, got shape={input_shape}")
        h, w, c = input_shape[1], input_shape[2], input_shape[3]
        if h is None or w is None or c is None:
            raise ValueError("GlobalMaxPool2DAsMaxPool requires static H/W/C for TFLite/XNNPACK-friendly export.")
        self._h = int(h)
        self._w = int(w)
        self._c = int(c)
        super().build(input_shape)

    def call(self, inputs):
        x = tf.nn.max_pool2d(inputs, ksize=(self._h, self._w), strides=(1, 1), padding="VALID")
        return tf.reshape(x, [-1, self._c])


@register_keras_serializable(package="doccorner")
class StopGradient(layers.Layer):
    """The input as it is, with no gradient back through it. Nothing in TFLite (the converter drops it)."""

    def call(self, inputs):
        return tf.stop_gradient(inputs)


@register_keras_serializable(package="doccorner")
class ScoreMaskSum(layers.Layer):
    """
    score_pool 'avg_mask' as the export builds it (score_mask_impl 'fc'): [score of C5, max of the mask] -> one dense
    product with the kernel [1, w_m], w_m its only weight ("kernel", [1, 1]: the path of score_mask_gain). The same value
    as Add(score, Dense(max)); in int8 the two inputs share the scale of one CONCATENATION and the sum is one
    FULLY_CONNECTED, where an ADD leaves the XNNPACK partition whenever w_m x max is small next to the score (XNNPACK
    wants every input scale of an ADD at least 1/1024 of the output scale: a w_m under about 0.003).
    """

    def build(self, input_shape):
        self.kernel = self.add_weight(name="kernel", shape=(1, 1), initializer="zeros")
        super().build(input_shape)

    def call(self, inputs):
        score, peak = inputs
        x = tf.concat([score, peak], axis=-1)                                   # [B, 2]
        kernel = tf.concat([tf.ones((1, 1), x.dtype), tf.cast(self.kernel, x.dtype)], axis=0)
        return tf.matmul(x, kernel)


def score_mask_gain(model):
    """w_m of score_pool 'avg_mask' (the kernel of score_mask_gain) as a float; None for a model without it."""
    try:
        layer = model.get_layer("score_mask_gain")
    except ValueError:
        return None
    return float(np.asarray(layer.kernel.numpy()).reshape(-1)[0])


@register_keras_serializable(package="doccorner")
class NearestUpsample2x(layers.Layer):
    """2x nearest-neighbor upsampling using only RESHAPE+MUL broadcasting (XNNPACK-friendly)."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._h = None
        self._w = None
        self._c = None
        self._ones_w = None
        self._ones_h = None

    def build(self, input_shape):
        h, w, c = input_shape[1], input_shape[2], input_shape[3]
        if h is None or w is None or c is None:
            raise ValueError("NearestUpsample2x requires static H/W/C for TFLite/XNNPACK-friendly export.")
        self._h = int(h)
        self._w = int(w)
        self._c = int(c)

        self._ones_w = tf.constant(
            np.ones((1, 1, 1, 2, 1), dtype=np.float32),
            dtype=tf.float32,
            name=f"{self.name}_ones_w",
        )
        self._ones_h = tf.constant(
            np.ones((1, 1, 2, 1, 1), dtype=np.float32),
            dtype=tf.float32,
            name=f"{self.name}_ones_h",
        )
        super().build(input_shape)

    def call(self, inputs):
        if self._h is None or self._w is None or self._c is None or self._ones_w is None or self._ones_h is None:
            raise RuntimeError("NearestUpsample2x is not built.")

        # Cast ones to input dtype for mixed precision compatibility
        ones_w = tf.cast(self._ones_w, inputs.dtype)
        ones_h = tf.cast(self._ones_h, inputs.dtype)

        # Repeat along width: [B,H,W,C] -> [B,H,W,2,C] -> [B,H,2W,C]
        x = tf.reshape(inputs, [-1, self._h, self._w, 1, self._c])
        x = x * ones_w
        x = tf.reshape(x, [-1, self._h, self._w * 2, self._c])

        # Repeat along height: [B,H,2W,C] -> [B,H,2,2W,C] -> [B,2H,2W,C]
        x = tf.reshape(x, [-1, self._h, 1, self._w * 2, self._c])
        x = x * ones_h
        return tf.reshape(x, [-1, self._h * 2, self._w * 2, self._c])

    def get_config(self):
        return super().get_config()


@register_keras_serializable(package="doccorner")
class SimCCDecode(layers.Layer):
    """Decode SimCC logits to normalized coordinates using soft-argmax."""

    def __init__(self, num_bins: int, tau: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.num_bins = int(num_bins)
        self.tau = float(tau)
        self._centers_col = None

    def build(self, input_shape):
        # Constant bin centers in [0,1], used for expectation via matmul (avoids SUM/TILE).
        centers = np.linspace(0.0, 1.0, self.num_bins, dtype=np.float32).reshape(self.num_bins, 1)
        self._centers_col = tf.constant(centers, dtype=tf.float32, name=f"{self.name}_centers")
        super().build(input_shape)

    def call(self, inputs):
        if self._centers_col is None:
            raise RuntimeError("SimCCDecode is not built.")

        sx, sy = inputs  # [B, 4, num_bins]

        sx = tf.cast(sx, tf.float32)
        sy = tf.cast(sy, tf.float32)

        px = tf.nn.softmax(sx / self.tau, axis=-1)
        py = tf.nn.softmax(sy / self.tau, axis=-1)

        # Compute expected value with a constant matmul:
        #   [B*4, num_bins] @ [num_bins, 1] -> [B*4, 1] -> [B, 4]
        px2 = tf.reshape(px, [-1, self.num_bins])
        py2 = tf.reshape(py, [-1, self.num_bins])
        x = tf.reshape(tf.matmul(px2, self._centers_col), [-1, 4])
        y = tf.reshape(tf.matmul(py2, self._centers_col), [-1, 4])

        # Interleave without STRIDED_SLICE / PACK:
        # [B,4] -> [B,4,1] concat -> [B,4,2] reshape -> [B,8] (x0,y0,x1,y1,...)
        xy = tf.concat([tf.reshape(x, [-1, 4, 1]), tf.reshape(y, [-1, 4, 1])], axis=-1)
        coords = tf.reshape(xy, [-1, 8])
        return tf.clip_by_value(coords, 0.0, 1.0)

    def get_config(self):
        config = super().get_config()
        config.update({"num_bins": self.num_bins, "tau": self.tau})
        return config


@register_keras_serializable(package="doccorner")
class CornerGAU(layers.Layer):
    """
    Geometric Attention Unit for corner coordinate refinement.

    Operates AFTER soft-argmax decoding on coordinates [B, 4, 2].
    Models geometric correlations between the 4 corners using self-attention,
    then predicts delta corrections to refine the coordinates.

    Architecture:
        coords [B, 4, 2] (from soft-argmax)
            ↓
        Self-attention 4×4 (tiny! only 16 weights)
            ↓
        Output: delta [B, 4, 2] (dx, dy corrections)
            ↓
        coords_refined = coords + delta

    ~706 params total (with hidden_dim=64). XNNPACK-friendly (uses only Dense, matmul, softmax).
    """

    def __init__(self, hidden_dim: int = 32, **kwargs):
        super().__init__(**kwargs)
        self.hidden_dim = int(hidden_dim)
        self._scale = 1.0 / np.sqrt(float(self.hidden_dim))

        # Q, K, V projections: [B, 4, 2] -> [B, 4, hidden_dim]
        # IMPORTANT: Create sublayers in __init__ so Keras tracks them properly for saving
        self.q_proj = layers.Dense(self.hidden_dim, use_bias=True, name="q_proj")
        self.k_proj = layers.Dense(self.hidden_dim, use_bias=True, name="k_proj")
        self.v_proj = layers.Dense(self.hidden_dim, use_bias=True, name="v_proj")

        # Output projection: [B, 4, hidden_dim] -> [B, 4, 2] (delta x, delta y)
        # Initialize near zero for stable training start
        self.out_proj = layers.Dense(
            2,
            use_bias=True,
            kernel_initializer=keras.initializers.RandomNormal(stddev=0.01),
            bias_initializer=keras.initializers.Zeros(),
            name="out_proj"
        )

    def build(self, input_shape):
        # Input: coords [B, 4, 2]
        if len(input_shape) != 3:
            raise ValueError(f"CornerGAU expects rank-3 input [B, 4, 2], got shape={input_shape}")
        super().build(input_shape)

    def call(self, coords):
        # coords: [B, 4, 2] - corner coordinates (x, y) normalized [0, 1]

        # Self-attention over 4 corners
        Q = self.q_proj(coords)  # [B, 4, hidden_dim]
        K = self.k_proj(coords)  # [B, 4, hidden_dim]
        V = self.v_proj(coords)  # [B, 4, hidden_dim]

        # Attention: [B, 4, hidden_dim] @ [B, hidden_dim, 4] -> [B, 4, 4]
        attn_scores = tf.matmul(Q, K, transpose_b=True) * self._scale
        attn_weights = tf.nn.softmax(attn_scores, axis=-1)  # [B, 4, 4]

        # [B, 4, 4] @ [B, 4, hidden_dim] -> [B, 4, hidden_dim]
        attn_out = tf.matmul(attn_weights, V)

        # Project to delta corrections
        delta = self.out_proj(attn_out)  # [B, 4, 2]

        # Apply correction with residual
        coords_refined = coords + delta

        # Clip to valid range [0, 1]
        coords_refined = tf.clip_by_value(coords_refined, 0.0, 1.0)

        return coords_refined

    def get_config(self):
        config = super().get_config()
        config.update({"hidden_dim": self.hidden_dim})
        return config


STEM_NOISE_LAYER = "expanded_conv_depthwise_relu"   # the output of the first depthwise node of MobileNetV2: where the int8 conversion loses its accuracy
STEM_NOISE_MAX = 0.2


@register_keras_serializable(package="doccorner")
class StemNoiseReLU6(layers.ReLU):
    """
    --stem_noise: a ReLU6 that, in TRAINING only, adds zero-mean Gaussian noise of standard deviation stem_noise to its output and clips back to
    [0, 6], so that the network learns not to amplify an error on this tensor (the rounding of the first depthwise node of the int8 model). With
    training=False or None it is the ReLU6 it replaces, the same layer name and no variable: the weights files, the inference model and the exports
    (which build the model without the option) are those of a model without it. The noise is drawn in the layer's dtype (float16 under mixed
    precision) with tf.random.normal: a new draw per call, also when XLA compiles the step.
    """

    def __init__(self, max_value=6.0, stem_noise=0.0, **kwargs):
        super().__init__(max_value=max_value, **kwargs)
        self.stem_noise = float(stem_noise)

    def call(self, inputs, training=None):
        x = super().call(inputs)
        if not training:
            return x
        noise = tf.random.normal(tf.shape(x), stddev=self.stem_noise, dtype=x.dtype)
        return tf.clip_by_value(x + noise, 0.0, self.max_value)

    def get_config(self):
        return {**super().get_config(), "stem_noise": self.stem_noise}


def _check_stem_noise(stem_noise, backbone_key):
    if not 0.0 <= stem_noise <= STEM_NOISE_MAX:          # also False for nan
        raise ValueError(f"stem_noise {stem_noise}: 0 (off) or a standard deviation in (0, {STEM_NOISE_MAX}]")
    if stem_noise > 0 and backbone_key not in {"mobilenetv2", "mobilenet_v2", "mnetv2"}:
        raise ValueError(f"stem_noise acts on {STEM_NOISE_LAYER}, the first depthwise node of MobileNetV2: it needs backbone mobilenetv2")


def _get_feature_layers(backbone, img_size: int):
    """
    Extract multi-scale feature layers from a conv backbone.

    Returns outputs at different scales:
    - C2: img/4, C3: img/8, C4: img/16, C5: img/32
    """
    c2 = c3 = c4 = c5 = None
    c2_hw = img_size // 4
    c3_hw = img_size // 8
    c4_hw = img_size // 16
    c5_hw = img_size // 32

    # For CSPNeXt wrapped models, use the internal layer list
    layers_to_search = getattr(backbone, '_cspnext_layers', None) or backbone.layers

    for layer in layers_to_search:
        out = layer.output
        if not hasattr(out, 'shape') or len(out.shape) != 4:
            continue

        _, h, w, c = out.shape
        if h == 1 and w == 1:
            continue
        if h is None or w is None:
            continue
        if h != w:
            continue

        if h == c2_hw and w == c2_hw:
            c2 = out
        elif h == c3_hw and w == c3_hw:
            c3 = out
        elif h == c4_hw and w == c4_hw:
            c4 = out
        elif h == c5_hw and w == c5_hw:
            c5 = out

    if c2 is None or c3 is None or c4 is None or c5 is None:
        raise ValueError("Could not find all feature scales in backbone")

    return c2, c3, c4, c5


def _build_backbone(
    inp,
    backbone: str,
    alpha: float,
    backbone_weights,
    backbone_minimalistic: bool,
    backbone_include_preprocessing: bool,
    backbone_nonfused_hardswish: bool = False,
    stem_noise: float = 0.0,
) -> keras.Model:
    backbone_key = backbone.strip().lower().replace("-", "_")
    _check_stem_noise(stem_noise, backbone_key)

    if backbone_key in {"mobilenetv3_small", "mobilenet_v3_small", "mnetv3_small"}:
        if bool(backbone_nonfused_hardswish):
            # Workaround for XNNPACK: quantized TFLite HARD_SWISH is not delegated.
            # Build MobileNetV3 with an equivalent hard-swish implementation that
            # avoids lowering to the HARD_SWISH builtin op.
            import keras.src.applications.mobilenet_v3 as _mv3

            orig_hard_swish = _mv3.hard_swish

            def _hard_swish_no_fuse(x):
                # hard-swish: x * relu6(x + 3) / 6
                # Use a slightly inexact scale to prevent fusing to TFLite HARD_SWISH.
                return x * _mv3.layers.ReLU(6.0)(x + 3.0) * 0.1666667

            _mv3.hard_swish = _hard_swish_no_fuse
            try:
                return keras.applications.MobileNetV3Small(
                    input_tensor=inp,
                    include_top=False,
                    weights=backbone_weights,
                    alpha=alpha,
                    minimalistic=backbone_minimalistic,
                    include_preprocessing=backbone_include_preprocessing,
                )
            finally:
                _mv3.hard_swish = orig_hard_swish

        return keras.applications.MobileNetV3Small(
            input_tensor=inp,
            include_top=False,
            weights=backbone_weights,
            alpha=alpha,
            minimalistic=backbone_minimalistic,
            include_preprocessing=backbone_include_preprocessing,
        )

    if backbone_key in {"mobilenetv3_large", "mobilenet_v3_large", "mnetv3_large"}:
        if bool(backbone_nonfused_hardswish):
            import keras.src.applications.mobilenet_v3 as _mv3

            orig_hard_swish = _mv3.hard_swish

            def _hard_swish_no_fuse(x):
                return x * _mv3.layers.ReLU(6.0)(x + 3.0) * 0.1666667

            _mv3.hard_swish = _hard_swish_no_fuse
            try:
                return keras.applications.MobileNetV3Large(
                    input_tensor=inp,
                    include_top=False,
                    weights=backbone_weights,
                    alpha=alpha,
                    minimalistic=backbone_minimalistic,
                    include_preprocessing=backbone_include_preprocessing,
                )
            finally:
                _mv3.hard_swish = orig_hard_swish

        return keras.applications.MobileNetV3Large(
            input_tensor=inp,
            include_top=False,
            weights=backbone_weights,
            alpha=alpha,
            minimalistic=backbone_minimalistic,
            include_preprocessing=backbone_include_preprocessing,
        )

    if backbone_key in {"mobilenetv2", "mobilenet_v2", "mnetv2"}:
        if backbone_minimalistic:
            raise ValueError("backbone_minimalistic is only supported for MobileNetV3.")
        if backbone_include_preprocessing:
            x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="backbone_preprocess")(inp)
            input_tensor = x
        else:
            input_tensor = inp
        if stem_noise > 0:
            # The block builder of Keras calls layers.ReLU(6.0, name=...): in that module alone, for the duration of the build, the ReLU6 of the
            # first depthwise node is the noisy one (same name, no weight, same graph); every other layer is the Keras one.
            import keras.src.applications.mobilenet_v2 as _mv2

            keras_layers = _mv2.layers

            class _Layers:
                def __getattr__(self, name):
                    return getattr(keras_layers, name)

                @staticmethod
                def ReLU(*args, **kwargs):
                    if kwargs.get("name") == STEM_NOISE_LAYER:
                        return StemNoiseReLU6(*args, stem_noise=stem_noise, **kwargs)
                    return keras_layers.ReLU(*args, **kwargs)

            _mv2.layers = _Layers()
            try:
                return keras.applications.MobileNetV2(
                    input_tensor=input_tensor, include_top=False, weights=backbone_weights, alpha=alpha)
            finally:
                _mv2.layers = keras_layers
        return keras.applications.MobileNetV2(
            input_tensor=input_tensor,
            include_top=False,
            weights=backbone_weights,
            alpha=alpha,
        )

    if backbone_key in {"cspnext", "cspnext_tiny", "cspnexttiny"}:
        # CSPNeXt-Tiny from keras_cv_attention_models
        # NOTE: Requires keras-cv-attention-models package
        # NOTE: NOT compatible with Keras 3.x - use tf-keras with TF_USE_LEGACY_KERAS=1
        try:
            from keras_cv_attention_models import cspnext
        except ImportError:
            raise ImportError(
                "CSPNeXt backbone requires keras-cv-attention-models. "
                "Install with: pip install keras-cv-attention-models\n"
                "For TF >= 2.16: pip install tf-keras && export TF_USE_LEGACY_KERAS=1"
            )

        # Get input shape from inp tensor
        input_shape = inp.shape[1:3]
        if input_shape[0] is None:
            img_h = img_w = 320
        else:
            img_h, img_w = int(input_shape[0]), int(input_shape[1])

        # Build CSPNeXt-Tiny backbone
        # pretrained options: "imagenet", "coco", None
        pretrained = "imagenet" if backbone_weights == "imagenet" else backbone_weights
        cspnext_model = cspnext.CSPNeXtTiny(
            input_shape=(img_h, img_w, 3),
            pretrained=pretrained,
            num_classes=0,
        )

        # CSPNeXt creates its own input - we need to mark this for the caller
        # The model returned here uses CSPNeXt's input tensor, not the passed `inp`
        # Set a marker so build_doccorner_simcc_v3 can handle this case
        cspnext_model._uses_own_input = True
        cspnext_model._cspnext_layers = cspnext_model.layers

        return cspnext_model

    raise ValueError(
        f"Unsupported backbone='{backbone}'. "
        "Use one of: mobilenetv2, mobilenetv3_small, mobilenetv3_large, cspnext."
    )


def _separable_conv_block(x, filters, name):
    """Depthwise separable conv block: SepConv -> BN -> Swish"""
    x = layers.SeparableConv2D(
        filters, 3, padding="same", use_bias=False, name=f"{name}_sepconv"
    )(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    x = layers.Activation("swish", name=f"{name}_swish")(x)
    return x


def build_doccorner_simcc_v3(
    alpha: float = 0.75,
    fpn_ch: int = 48,
    simcc_ch: int = 128,
    img_size: int = 224,
    num_bins: int = 224,
    tau: float = 1.0,
    score_init_bias: float = 1.75,
    backbone_weights="imagenet",
    backbone: str = "mobilenetv3_small",
    backbone_minimalistic: bool = False,
    backbone_include_preprocessing: bool = False,
    backbone_nonfused_hardswish: bool = False,
    conv1d_as_conv2d: bool = False,
    axis_mean_impl: str = "mean",
    global_pool_impl: str = "mean",
    score_pool_impl=None,
    simcc_output_layout: str = "corners_first",
    use_gau: bool = False,
    gau_hidden_dim: int = 64,
    fc_expansion_dim: int = 0,
    score_from: str = "c5",
    score_ch: int = 0,
    score_depth: int = 1,
    score_pool: str = "avg",
    aux_mask: bool = False,
    score_mask_impl: str = "add",
    stem_noise: float = 0.0,
):
    """
    Build DocCornerNetV3 model with correct SimCC (MMPose style).

    SimCC predicts X and Y coordinates directly as 1D classification:
    - Features → FC → simcc_x [B, 4, num_bins]
    - Features → FC → simcc_y [B, 4, num_bins]
    - Soft-argmax → coords [B, 8]

    Args:
        backbone: Backbone architecture ('mobilenetv3_small' or 'mobilenetv3_large')
        alpha: Backbone width multiplier (alpha)
        backbone_minimalistic: Use MobileNetV3 minimalistic variant
        backbone_include_preprocessing: Use built-in backbone preprocessing layers
        backbone_weights: Backbone initialization weights ('imagenet' or None)
        fpn_ch: FPN intermediate channels
        simcc_ch: SimCC head hidden channels
        img_size: Input image size (default 224)
        num_bins: Number of bins for coordinate classification
        tau: Temperature for softmax in coordinate decode
        score_init_bias: Initial bias for score head
        axis_mean_impl: Axis reduction impl ('mean', 'avgpool', 'dwconv_full', 'dwconv_strided', 'dwconv_pyramid')
        global_pool_impl: Global pooling impl ('mean', 'avgpool', 'dwconv_full', 'dwconv_strided', 'dwconv_pyramid')
        score_pool_impl: Pooling impl override for score_gap (defaults to global_pool_impl)
        simcc_output_layout: SimCC tensor layout ('corners_first' => [B,4,num_bins], 'bins_first' => [B,num_bins,4])
        use_gau: Enable Gated Attention Unit for corner relationship modeling (RTMPose-inspired)
        gau_hidden_dim: Hidden dimension for GAU self-attention (default 64)
        fc_expansion_dim: FC expansion dimension before classification (0=disabled, 256=RTMPose default)
        score_depth: Blocks of the presence output before its pooling, with score_from 'c4' and score_ch > 0: 1 the block
            score_sepconv (stride 2, score_ch channels) + score_bn + score_relu; 2 a second one after it, score_sepconv2 +
            score_bn2 + score_relu2 (stride 1, score_ch channels, the same layers).
        score_pool: What the presence output reads of C5. 'avg': its mean. 'avgmax': its mean and its max.
            'avgmax_fine': those and the max of C4 (stride 16) after a 1x1 convolution to 32 channels. 'avg_mask':
            Dense(1) on the mean of C5 (as avg) + w_m x the max of mask_logit read through stop_gradient, w_m the
            kernel of score_mask_gain (1 weight, no bias, initialized at zero); needs aux_mask. Only with
            score_from 'c5' and score_ch 0 unless 'avg'.
        aux_mask: Training only (train_fast.py --aux_mask): one output more, "mask_logit" [B, img_size/8, img_size/8, 1],
            a 1x1 convolution with bias (aux_mask_conv) on the output of fpn_p3_refine, the logit of the document
            covering each cell. The inference model (create_inference_model) leaves it out, unless score_pool
            'avg_mask' reads it: then the branch stays, but the map is not an output.
        score_mask_impl: How score_pool 'avg_mask' adds w_m x max to the score of C5, the same value either way: 'add'
            (training: Dense score_mask_gain, then Add) or 'fc' (the int8 export: ScoreMaskSum, one FULLY_CONNECTED on
            [score, max], which XNNPACK delegates whatever w_m).
        stem_noise: Training only (train_fast.py --stem_noise): 0 (off, the model as it was) or a standard deviation in (0, 0.2]; the ReLU6
            expanded_conv_depthwise_relu of MobileNetV2 becomes StemNoiseReLU6, which adds Gaussian noise of that deviation in training mode
            and is the same ReLU6 otherwise (same layer name, no weight: weights files and exports are those of a model without it).

    Returns:
        Keras Model with outputs dict
    """
    inp = keras.Input((img_size, img_size, 3), name="image")
    conv1d_layer = Conv1DAsConv2D if bool(conv1d_as_conv2d) else layers.Conv1D
    score_pool_impl_resolved = global_pool_impl if score_pool_impl in (None, "") else str(score_pool_impl)
    simcc_layout = str(simcc_output_layout).lower().strip()

    # =========================================================================
    # Backbone (optionally ImageNet pretrained)
    # =========================================================================
    backbone_model = _build_backbone(
        inp=inp,
        backbone=backbone,
        alpha=alpha,
        backbone_weights=backbone_weights,
        backbone_minimalistic=backbone_minimalistic,
        backbone_include_preprocessing=backbone_include_preprocessing,
        backbone_nonfused_hardswish=backbone_nonfused_hardswish,
        stem_noise=stem_noise,
    )

    # CSPNeXt uses its own input tensor (from keras_cv_attention_models)
    # Other backbones use our inp tensor
    if getattr(backbone_model, '_uses_own_input', False):
        inp = backbone_model.input  # Use CSPNeXt's input tensor

    c2, c3, c4, c5 = _get_feature_layers(backbone_model, img_size=img_size)

    # =========================================================================
    # Mini-FPN: Merge multi-scale features
    # =========================================================================
    p4 = layers.Conv2D(fpn_ch, 1, padding="same", use_bias=False, name="fpn_lat_c4")(c4)
    p4 = layers.BatchNormalization(name="fpn_lat_c4_bn")(p4)

    p3 = layers.Conv2D(fpn_ch, 1, padding="same", use_bias=False, name="fpn_lat_c3")(c3)
    p3 = layers.BatchNormalization(name="fpn_lat_c3_bn")(p3)

    p2 = layers.Conv2D(fpn_ch, 1, padding="same", use_bias=False, name="fpn_lat_c2")(c2)
    p2 = layers.BatchNormalization(name="fpn_lat_c2_bn")(p2)

    # Top-down pathway
    # 2x nearest without RESIZE_NEAREST_NEIGHBOR / TILE, so XNNPACK can fully delegate it.
    p4_up = NearestUpsample2x(name="fpn_p4_up")(p4)
    p3 = layers.Add(name="fpn_p3_add")([p3, p4_up])
    p3 = _separable_conv_block(p3, fpn_ch, "fpn_p3_refine")
    if aux_mask:
        # Where the document is, read from the level shared by the corner and FPN paths: a target of training alone.
        mask_logit = layers.Conv2D(1, 1, use_bias=True, name="aux_mask_conv")(p3)  # [B, 28, 28, 1] at 224

    p3_up = NearestUpsample2x(name="fpn_p3_up")(p3)
    p2 = layers.Add(name="fpn_p2_add")([p2, p3_up])
    p2 = _separable_conv_block(p2, fpn_ch, "fpn_p2_refine")  # [B, 56, 56, fpn_ch]

    # =========================================================================
    # SimCC Head: Spatial-aware coordinate classification
    # =========================================================================
    # Instead of GAP which loses spatial info, use 1D convolutions along axes
    # This preserves spatial structure while reducing to 1D distributions

    # P2 is [B, 56, 56, fpn_ch] - high resolution features
    # P3 is [B, 28, 28, fpn_ch] - medium resolution features

    # Multi-scale fusion: combine P2 and upsampled P3 for richer features
    # Bilinear resize returns float32 whatever it receives. Declared float32, the layer gets its input
    # already cast: same numbers, and under mixed precision XLA can compile its gradient (with a float16
    # input the XLA kernel returns a gradient of the wrong type).
    p3_up_feat = layers.UpSampling2D(size=2, interpolation="bilinear", name="simcc_p3_up", dtype="float32")(p3)
    p_fused = layers.Concatenate(name="simcc_fuse")([p2, p3_up_feat])  # [B, 56, 56, 2*fpn_ch]

    # Refine fused features
    p_fused = _separable_conv_block(p_fused, fpn_ch * 2, "simcc_refine1")
    p_fused = _separable_conv_block(p_fused, fpn_ch, "simcc_refine2")  # [B, 56, 56, fpn_ch]

    # Generate X marginals: reduce along Y axis (vertical pooling)
    # [B, 56, 56, fpn_ch] -> [B, 56, fpn_ch] via mean along axis 1
    x_marginal = AxisMean(axis=1, impl=axis_mean_impl, name="x_marginal_pool")(p_fused)  # [B, 56, fpn_ch]

    # Generate Y marginals: reduce along X axis (horizontal pooling)
    # [B, 56, 56, fpn_ch] -> [B, 56, fpn_ch] via mean along axis 2
    y_marginal = AxisMean(axis=2, impl=axis_mean_impl, name="y_marginal_pool")(p_fused)  # [B, 56, fpn_ch]

    # Upsample marginals to num_bins resolution
    # [B, 56, fpn_ch] -> [B, num_bins, fpn_ch]
    # float32 for the same reason as simcc_p3_up
    x_marginal = Resize1D(target_length=num_bins, name="x_marginal_resize", dtype="float32")(x_marginal)  # [B, 224, fpn_ch]
    y_marginal = Resize1D(target_length=num_bins, name="y_marginal_resize", dtype="float32")(y_marginal)  # [B, 224, fpn_ch]

    # 1D convolutions for coordinate refinement along each axis
    x_feat = conv1d_layer(simcc_ch, 5, padding="same", name="simcc_x_conv1")(x_marginal)
    x_feat = layers.BatchNormalization(name="simcc_x_bn1")(x_feat)
    x_feat = layers.ReLU(name="simcc_x_relu1")(x_feat)
    x_feat = conv1d_layer(simcc_ch // 2, 3, padding="same", name="simcc_x_conv2")(x_feat)
    x_feat = layers.BatchNormalization(name="simcc_x_bn2")(x_feat)
    x_feat = layers.ReLU(name="simcc_x_relu2")(x_feat)

    y_feat = conv1d_layer(simcc_ch, 5, padding="same", name="simcc_y_conv1")(y_marginal)
    y_feat = layers.BatchNormalization(name="simcc_y_bn1")(y_feat)
    y_feat = layers.ReLU(name="simcc_y_relu1")(y_feat)
    y_feat = conv1d_layer(simcc_ch // 2, 3, padding="same", name="simcc_y_conv2")(y_feat)
    y_feat = layers.BatchNormalization(name="simcc_y_bn2")(y_feat)
    y_feat = layers.ReLU(name="simcc_y_relu2")(y_feat)

    # Global context via GAP (auxiliary, for corner disambiguation)
    global_feat = GlobalAveragePool2DAsAvgPool(impl=global_pool_impl, name="simcc_global_gap")(p_fused)  # [B, fpn_ch]
    global_feat = layers.Dense(simcc_ch // 2, name="simcc_global_fc")(global_feat)
    global_feat = layers.ReLU(name="simcc_global_relu")(global_feat)

    # Broadcast global features to each position
    # [B, simcc_ch//2] -> [B, num_bins, simcc_ch//2]
    global_x = Broadcast1D(target_length=num_bins, name="global_x_broadcast")(global_feat)
    global_y = Broadcast1D(target_length=num_bins, name="global_y_broadcast")(global_feat)

    # Concatenate local and global features
    x_feat = layers.Concatenate(name="simcc_x_cat")([x_feat, global_x])  # [B, 224, simcc_ch]
    y_feat = layers.Concatenate(name="simcc_y_cat")([y_feat, global_y])  # [B, 224, simcc_ch]

    # =========================================================================
    # FC Expansion (RTMPose-inspired): expand feature dimension before classification
    # =========================================================================
    if fc_expansion_dim > 0:
        x_feat = layers.Dense(fc_expansion_dim, name="simcc_x_expand")(x_feat)
        x_feat = layers.ReLU(name="simcc_x_expand_relu")(x_feat)
        y_feat = layers.Dense(fc_expansion_dim, name="simcc_y_expand")(y_feat)
        y_feat = layers.ReLU(name="simcc_y_expand_relu")(y_feat)

    # Output heads: 4 corners for each axis
    # [B, num_bins, simcc_ch] -> [B, num_bins, 4]
    simcc_x = conv1d_layer(
        4, 1,
        kernel_initializer=keras.initializers.RandomNormal(stddev=0.01),
        bias_initializer=keras.initializers.Zeros(),
        name="simcc_x_out"
    )(x_feat)  # [B, 224, 4]
    if simcc_layout in {"corners_first", "corner_first", "channels_first", "first"}:
        simcc_x = layers.Permute((2, 1), name="simcc_x")(simcc_x)  # [B, 4, num_bins]
    elif simcc_layout in {"bins_first", "bin_first", "channels_last", "last"}:
        # Keep as [B, num_bins, 4] (no TRANSPOSE op).
        pass
    else:
        raise ValueError(f"Unsupported simcc_output_layout='{simcc_output_layout}'")

    simcc_y = conv1d_layer(
        4, 1,
        kernel_initializer=keras.initializers.RandomNormal(stddev=0.01),
        bias_initializer=keras.initializers.Zeros(),
        name="simcc_y_out"
    )(y_feat)  # [B, 224, 4]
    if simcc_layout in {"corners_first", "corner_first", "channels_first", "first"}:
        simcc_y = layers.Permute((2, 1), name="simcc_y")(simcc_y)  # [B, 4, num_bins]
    elif simcc_layout in {"bins_first", "bin_first", "channels_last", "last"}:
        # Keep as [B, num_bins, 4] (no TRANSPOSE op).
        pass
    else:
        raise ValueError(f"Unsupported simcc_output_layout='{simcc_output_layout}'")

    # Decode coordinates from logits via soft-argmax
    coords = SimCCDecode(num_bins=num_bins, tau=tau, name="coords")([simcc_x, simcc_y])  # [B, 8]

    # =========================================================================
    # GAU (Geometric Attention Unit): refine coordinates via self-attention
    # Operates on decoded coordinates [B, 4, 2], not on logits
    # =========================================================================
    if use_gau:
        # Reshape coords [B, 8] -> [B, 4, 2] for attention over corners
        coords_4x2 = layers.Reshape((4, 2), name="coords_reshape")(coords)

        # Apply geometric attention to refine coordinates
        coords_refined_4x2 = CornerGAU(
            hidden_dim=gau_hidden_dim,
            name="corner_gau"
        )(coords_4x2)  # [B, 4, 2]

        # Reshape back to [B, 8]
        coords = layers.Reshape((8,), name="coords_refined")(coords_refined_4x2)

    # =========================================================================
    # Score Head: Document presence classification
    # =========================================================================
    # With "c4" the backbone ends at stride 16: its last blocks, which only this output reads (more than
    # half of the weights of the model with MobileNetV2 0.35), are not part of the model at all.
    if score_from not in ("c5", "c4"):
        raise ValueError(f"score_from must be 'c5' or 'c4', got {score_from!r}")
    if score_pool not in ("avg", "avgmax", "avgmax_fine", "avg_mask"):
        raise ValueError(f"score_pool must be 'avg', 'avgmax', 'avgmax_fine' or 'avg_mask', got {score_pool!r}")
    if score_pool != "avg" and (score_from != "c5" or score_ch > 0):
        raise ValueError(f"score_pool {score_pool!r} reads C5 as it is: it needs score_from 'c5' and score_ch 0 "
                         f"(got {score_from!r}, {score_ch})")
    if score_pool == "avg_mask" and not aux_mask:
        raise ValueError("score_pool 'avg_mask' reads the max of the document mask: it needs aux_mask=True (--aux_mask)")
    if score_depth not in (1, 2):
        raise ValueError(f"score_depth must be 1 or 2, got {score_depth!r}")
    if score_depth > 1 and (score_from != "c4" or score_ch <= 0):
        raise ValueError(f"score_depth {score_depth} deepens the block of the presence output: it needs score_from 'c4' "
                         f"and score_ch > 0 (got {score_from!r}, {score_ch})")
    score_source = c5 if score_from == "c5" else c4
    if score_ch > 0:
        # A block of its own before the pooling. Read straight from C4, the output is one neuron on the mean of
        # the channels of a layer that was trained for the corners: it found the corners of a document and
        # then said there was none (848 documents missed out of 5,866, against 297 with the whole backbone).
        score_source = layers.SeparableConv2D(score_ch, 3, strides=2, padding="same", use_bias=False, name="score_sepconv")(score_source)
        score_source = layers.BatchNormalization(name="score_bn")(score_source)
        score_source = layers.ReLU(6.0, name="score_relu")(score_source)
        if score_depth == 2:
            score_source = layers.SeparableConv2D(score_ch, 3, strides=1, padding="same", use_bias=False, name="score_sepconv2")(score_source)
            score_source = layers.BatchNormalization(name="score_bn2")(score_source)
            score_source = layers.ReLU(6.0, name="score_relu2")(score_source)
    score_features = GlobalAveragePool2DAsAvgPool(impl=score_pool_impl_resolved, name="score_gap")(score_source)
    if score_pool in ("avgmax", "avgmax_fine"):
        # A document of 2-10% of the frame covers 1-5 of the 49 cells of C5: the mean all but hides it, the max keeps it.
        pooled = [score_features, GlobalMaxPool2DAsMaxPool(name="score_max")(score_source)]
        if score_pool == "avgmax_fine":
            # The same at stride 16 (C4, 14x14 at 224 px), where such a document covers 4-20 of 196 cells. C4 rather
            # than the FPN level of that stride (fpn_lat_c4_bn): that one is linear and trained by the corner losses alone.
            fine = layers.Conv2D(32, 1, use_bias=False, name="score_fine_conv")(c4)
            fine = layers.BatchNormalization(name="score_fine_bn")(fine)
            fine = layers.ReLU(6.0, name="score_fine_relu")(fine)
            pooled.append(GlobalMaxPool2DAsMaxPool(name="score_fine_max")(fine))
        score_features = layers.Concatenate(name="score_features")(pooled)
    score_logit = layers.Dense(
        1,
        bias_initializer=keras.initializers.Constant(score_init_bias),
        name="score_logit"
    )(score_features)
    if score_pool == "avg_mask":
        # + w_m x the max of the mask logit (before the sigmoid): the mask is trained densely and balanced on the small
        # documents. The presence reads it without moving it (stop_gradient; the mask loss alone trains P3 and the
        # branch); w_m starts at zero, so the presence starts as avg.
        mask_peak = StopGradient(name="score_mask_stop")(mask_logit)
        mask_peak = GlobalMaxPool2DAsMaxPool(name="score_mask_max")(mask_peak)                   # [B, 1]
        if score_mask_impl == "add":
            mask_term = layers.Dense(1, use_bias=False, kernel_initializer="zeros", name="score_mask_gain")(mask_peak)
            score_logit = layers.Add(name="score_logit_mask")([score_logit, mask_term])
        elif score_mask_impl == "fc":
            score_logit = ScoreMaskSum(name="score_mask_gain")([score_logit, mask_peak])
        else:
            raise ValueError(f"score_mask_impl must be 'add' or 'fc', got {score_mask_impl!r}")

    # =========================================================================
    # Build Model
    # =========================================================================
    outputs = {
        "simcc_x": simcc_x,
        "simcc_y": simcc_y,
        "score_logit": score_logit,
        "coords": coords,
    }
    if aux_mask:
        outputs["mask_logit"] = mask_logit
    model = keras.Model(inputs=inp, outputs=outputs, name="DocCornerNetV3_SimCC")

    return model


def create_model(
    alpha: float = 0.75,
    fpn_ch: int = 48,
    simcc_ch: int = 128,
    img_size: int = 224,
    num_bins: int = 224,
    tau: float = 1.0,
    score_init_bias: float = 1.75,
    backbone_weights="imagenet",
    backbone: str = "mobilenetv3_small",
    backbone_minimalistic: bool = False,
    backbone_include_preprocessing: bool = False,
    backbone_nonfused_hardswish: bool = False,
    conv1d_as_conv2d: bool = False,
    axis_mean_impl: str = "mean",
    global_pool_impl: str = "mean",
    score_pool_impl=None,
    simcc_output_layout: str = "corners_first",
    use_gau: bool = False,
    gau_hidden_dim: int = 64,
    fc_expansion_dim: int = 0,
    score_from: str = "c5",
    score_ch: int = 0,
    score_depth: int = 1,
    score_pool: str = "avg",
    aux_mask: bool = False,
    score_mask_impl: str = "add",
    stem_noise: float = 0.0,
):
    """
    Factory function to create DocCornerNetV3 training model with SimCC.

    Returns model with dict outputs for training:
    - simcc_x: [B, 4, num_bins] - X coordinate logits
    - simcc_y: [B, 4, num_bins] - Y coordinate logits
    - score_logit: [B, 1] - document presence logit
    - coords: [B, 8] - decoded coordinates
    - mask_logit: [B, img_size/8, img_size/8, 1] - with aux_mask only, the logit of the document covering each cell

    Args:
        alpha: MobileNetV3 width multiplier (default 0.75)
        fpn_ch: FPN channels (default 48)
        simcc_ch: SimCC head channels (default 128)
        img_size: Input size (default 224)
        num_bins: Coordinate bins (default 224)
        tau: Softmax temperature (default 1.0)
        score_init_bias: Score bias init (default 1.75)
        use_gau: Enable Gated Attention Unit for corner relationships (default False)
        gau_hidden_dim: GAU hidden dimension (default 64)
        fc_expansion_dim: FC expansion dimension (0=disabled, 256=RTMPose default)
        score_depth: 1 or 2 blocks before the pooling of the presence output (see build_doccorner_simcc_v3)
        score_pool: Pooling of the presence output ('avg', 'avgmax', 'avgmax_fine', 'avg_mask'; see build_doccorner_simcc_v3)
        aux_mask: Output of the document mask, for the loss of training alone (see build_doccorner_simcc_v3)
        score_mask_impl: 'add' (training) or 'fc' (int8 export) for score_pool 'avg_mask' (see build_doccorner_simcc_v3)
        stem_noise: Noise of training on the first depthwise node of MobileNetV2, 0 = off (see build_doccorner_simcc_v3)

    Returns:
        DocCornerNetV3 Keras Model (training version)
    """
    return build_doccorner_simcc_v3(
        alpha=alpha,
        fpn_ch=fpn_ch,
        simcc_ch=simcc_ch,
        img_size=img_size,
        num_bins=num_bins,
        tau=tau,
        score_init_bias=score_init_bias,
        backbone_weights=backbone_weights,
        backbone=backbone,
        backbone_minimalistic=backbone_minimalistic,
        backbone_include_preprocessing=backbone_include_preprocessing,
        backbone_nonfused_hardswish=backbone_nonfused_hardswish,
        conv1d_as_conv2d=conv1d_as_conv2d,
        axis_mean_impl=axis_mean_impl,
        global_pool_impl=global_pool_impl,
        score_pool_impl=score_pool_impl,
        simcc_output_layout=simcc_output_layout,
        use_gau=use_gau,
        gau_hidden_dim=gau_hidden_dim,
        fc_expansion_dim=fc_expansion_dim,
        score_from=score_from,
        score_ch=score_ch,
        score_depth=score_depth,
        score_pool=score_pool,
        aux_mask=aux_mask,
        score_mask_impl=score_mask_impl,
        stem_noise=stem_noise,
    )


def build_doccorner_simcc_v3_inference(**model_kwargs) -> keras.Model:
    """
    Backwards-compatible inference-model builder.

    Returns a model with outputs: [coords, score_logit].
    """
    train_model = create_model(**model_kwargs)
    return create_inference_model(train_model)


def create_inference_model(train_model):
    """
    Create inference model from training model with simplified output.

    Output format matches DocCornerNet-MobileNetV3-Enhanced:
    - coords: [B, 8] - normalized corner coordinates (x0,y0,x1,y1,x2,y2,x3,y3)
    - score: [B, 1] - document presence logit (apply sigmoid for probability)

    The inference model shares weights with the training model. It holds only the layers its two outputs need: the
    branch of the document mask of training (aux_mask_conv, with aux_mask) is not part of it, unless score_pool
    'avg_mask' reads it (then the branch is there, but mask_logit is not an output).

    Args:
        train_model: Training model created by create_model()

    Returns:
        Keras Model with tuple output (coords, score)
    """
    # Extract the relevant outputs from training model
    coords = train_model.output["coords"]
    score_logit = train_model.output["score_logit"]

    # Create inference model with simplified outputs
    inference_model = keras.Model(
        inputs=train_model.input,
        outputs=[coords, score_logit],
        name="DocCornerNetV3_Inference"
    )

    return inference_model


def load_inference_model(weights_path: str, **model_kwargs):
    """
    Load inference model from saved weights.

    Args:
        weights_path: Path to .weights.h5 file
        **model_kwargs: Arguments for create_model (alpha, fpn_ch, etc.)

    Returns:
        Inference model with weights loaded
    """
    # Create training model to load weights
    train_model = create_model(**model_kwargs)
    train_model.load_weights(weights_path)

    # Convert to inference model
    return create_inference_model(train_model)


if __name__ == "__main__":
    import numpy as np

    print("Testing DocCornerNetV3 with SimCC (TensorFlow)...")
    print("=" * 60)

    # Create training model
    train_model = create_model(
        alpha=0.75,
        fpn_ch=48,
        simcc_ch=128,
        img_size=224,
        num_bins=224,
        tau=1.0,
    )

    print(f"\n[Training Model]")
    print(f"Name: {train_model.name}")
    print(f"Parameters: {train_model.count_params():,}")

    if train_model.count_params() < 1_000_000:
        print("✓ Under 1M parameters target")
    else:
        print(f"✗ Over 1M parameters by {train_model.count_params() - 1_000_000:,}")

    # Test training model forward pass
    print("\nTesting training model forward pass...")
    x = np.random.randn(2, 224, 224, 3).astype(np.float32)
    outputs = train_model(x, training=False)

    print(f"  simcc_x: {outputs['simcc_x'].shape}")
    print(f"  simcc_y: {outputs['simcc_y'].shape}")
    print(f"  score_logit: {outputs['score_logit'].shape}")
    print(f"  coords: {outputs['coords'].shape}")

    # Create inference model
    print("\n" + "-" * 60)
    print("[Inference Model]")
    inference_model = create_inference_model(train_model)
    print(f"Name: {inference_model.name}")
    print(f"Parameters: {inference_model.count_params():,}")

    # Test inference model forward pass
    print("\nTesting inference model forward pass...")
    coords, score_logit = inference_model(x, training=False)

    print(f"  coords: {coords.shape}")
    print(f"  score_logit: {score_logit.shape}")

    # Verify outputs match
    print("\nVerifying outputs match between models...")
    train_coords = outputs['coords'].numpy()
    infer_coords = coords.numpy()
    coords_match = np.allclose(train_coords, infer_coords)
    print(f"  Coords match: {'✓' if coords_match else '✗'}")

    train_score = outputs['score_logit'].numpy()
    infer_score = score_logit.numpy()
    score_match = np.allclose(train_score, infer_score)
    print(f"  Score match: {'✓' if score_match else '✗'}")

    # Show sample output
    print(f"\nCoords (sample 0): {infer_coords[0]}")
    print(f"Coords range: [{infer_coords.min():.4f}, {infer_coords.max():.4f}]")

    score_prob = tf.nn.sigmoid(score_logit).numpy()
    print(f"Score (sigmoid): {score_prob.flatten()}")

    print("\n" + "=" * 60)
    if coords_match and score_match:
        print("All tests passed!")
    else:
        print("TESTS FAILED!")
