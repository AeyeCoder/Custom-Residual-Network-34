Custom ResNet Implementation

This repository contains a custom TensorFlow/Keras implementation of ResNet-34, built from scratch using the tf.keras.layers.Layer API. The code reproduces the key ideas of residual learning, including skip connections and identity mappings, to demonstrate how modern deep architectures can be implemented without relying on high-level prebuilt blocks.

Architecture Overview

The implemented model follows the design of ResNet-34, which is based on basic residual blocks:

Each block consists of:

Two 3×3 convolutional layers with batch normalization and ReLU activation.

A skip connection (identity or projection using 1×1 convolution when dimensions change).

Downsampling is handled with stride = 2 in selected layers.

Final layers include global average pooling followed by a dense softmax classifier.

Implemented Block (Basic Block – ResNet-34 style)
Conv3×3 → BN → ReLU
Conv3×3 → BN
Skip connection (identity or 1×1 projection)
Output: ReLU(Z + Skip)

Network Depth

The full model stacks blocks as follows:

Initial: 7×7 convolution, stride 2, max pooling

Residual blocks:

64 filters × 3 blocks

128 filters × 4 blocks

256 filters × 6 blocks

512 filters × 3 blocks

Global average pooling

Dense softmax classifier

This matches the ResNet-34 architecture from the original paper.

Comparison with Other ResNet Variants

ResNet-18, ResNet-34
Use basic blocks (two 3×3 convolutions).
Shallower, fewer parameters, suitable for smaller datasets.

ResNet-50, ResNet-101, ResNet-152
Use bottleneck blocks:

Conv1×1 (reduce channels)
→ Conv3×3 (spatial conv)
→ Conv1×1 (restore channels)


Enables much deeper networks while keeping computation manageable.

This Implementation:
ResNet-34 (basic block design).
Provides a clear, educational example of how to build deep residual networks without shortcuts.
