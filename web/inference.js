/* Execute exported PyTorch layers in the browser or Node without UI dependencies. */
"use strict";

const MnistInference = (() => {
  /** Decode an embedded byte array without requiring a network request. */
  function bytes(encoded) {
    const raw = atob(encoded);
    const result = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i += 1) result[i] = raw.charCodeAt(i);
    return result;
  }

  /** Read little-endian float32 weights on any JavaScript host. */
  function weights(encoded) {
    const raw = bytes(encoded);
    const view = new DataView(raw.buffer);
    const values = new Float32Array(raw.length / 4);
    for (let i = 0; i < values.length; i += 1) values[i] = view.getFloat32(4 * i, true);
    return values;
  }

  /** Apply one dense layer in PyTorch's output-neuron-major weight order. */
  function linear(input, layer) {
    const output = new Float32Array(layer.rows);
    for (let row = 0; row < layer.rows; row += 1) {
      let sum = layer.bias[row];
      for (let col = 0; col < layer.cols; col += 1) {
        sum += layer.weights[row * layer.cols + col] * input.values[col];
      }
      output[row] = sum;
    }
    return { values: output };
  }

  /** Cross-correlate channel-first image planes with zero-padded 3 by 3 filters. */
  function convolution(input, layer) {
    const { values, width, height } = input;
    const area = width * height;
    const output = new Float32Array(layer.outChannels * area);
    for (let channel = 0; channel < layer.outChannels; channel += 1) {
      for (let y = 0; y < height; y += 1) {
        for (let x = 0; x < width; x += 1) {
          let sum = layer.bias[channel];
          for (let incoming = 0; incoming < layer.inChannels; incoming += 1) {
            const filter = (channel * layer.inChannels + incoming) * 9;
            for (let ky = 0; ky < 3; ky += 1) {
              const iy = y + ky - 1;
              if (iy < 0 || iy >= height) continue;
              for (let kx = 0; kx < 3; kx += 1) {
                const ix = x + kx - 1;
                if (ix >= 0 && ix < width) {
                  sum += values[incoming * area + iy * width + ix] * layer.weights[filter + ky * 3 + kx];
                }
              }
            }
          }
          output[channel * area + y * width + x] = sum;
        }
      }
    }
    return { values: output, channels: layer.outChannels, width, height };
  }

  /** Take one maximum per nonoverlapping square, halving the spatial dimensions. */
  function pooling(input) {
    const { values, channels, width, height } = input;
    const outWidth = Math.floor(width / 2);
    const outHeight = Math.floor(height / 2);
    const output = new Float32Array(channels * outWidth * outHeight);
    for (let channel = 0; channel < channels; channel += 1) {
      for (let y = 0; y < outHeight; y += 1) {
        for (let x = 0; x < outWidth; x += 1) {
          const top = channel * width * height + y * 2 * width + x * 2;
          const index = (channel * outHeight + y) * outWidth + x;
          output[index] = Math.max(values[top], values[top + 1], values[top + width], values[top + width + 1]);
        }
      }
    }
    return { values: output, channels, width: outWidth, height: outHeight };
  }

  /** Convert an offline export into a predictor over exact 28 by 28 byte pixels. */
  function create(spec) {
    const layers = spec.layers.map(layer => layer.w ? {
      ...layer, weights: weights(layer.w), bias: weights(layer.b),
    } : layer);
    return function predict(pixels) {
      // Flattening is implicit because the channel-first arrays are already contiguous.
      if (pixels.length !== 784) throw new Error("Expected exactly 784 pixels.");
      let activations = { values: Float32Array.from(pixels, value => value / 255),
                          channels: 1, width: 28, height: 28 };
      for (const layer of layers) {
        if (layer.type === "linear") activations = linear(activations, layer);
        else if (layer.type === "convolution") activations = convolution(activations, layer);
        else if (layer.type === "pool") activations = pooling(activations);
        else if (layer.type === "relu") {
          activations.values = activations.values.map(value => Math.max(value, 0));
        } else throw new Error("Unsupported exported layer " + layer.type);
      }
      // Subtracting the largest logit keeps the exponentials bounded before normalization.
      const peak = Math.max(...activations.values);
      const exponentials = Array.from(activations.values, value => Math.exp(value - peak));
      const total = exponentials.reduce((sum, value) => sum + value, 0);
      return { logits: Array.from(activations.values), probabilities: exponentials.map(value => value / total) };
    };
  }

  return { bytes, create };
})();

if (typeof module === "object") module.exports = MnistInference;
