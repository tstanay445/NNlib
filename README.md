# NNLib — Neural Network From Scratch

This repository contains a neural network framework implemented from scratch in Python.
The goal of this project is to deeply understand how neural networks work internally,
including automatic differentiation, backpropagation, and training dynamics.

## Architecture Overview

```mermaid
flowchart TD

A[Input Data] --> B[Value Class<br>Scalar with Operator Overloading]

B --> C[Computation Graph Construction]

C --> D[Autograd Engine<br>Reverse Mode Backpropagation]

D --> E[Gradient Computation]

E --> F[Neural Network Components]

subgraph Network Layers
F --> G[Linear Layer<br>Weights + Bias]
G --> H[Activation Functions<br>ReLU / Tanh / Sigmoid]
end

H --> I[Loss Function<br>Binary Cross Entropy / BCEWithLogits]

I --> J[Backward Pass]

J --> K[Parameter Gradients]

K --> L[Optimizer Step<br>Gradient Descent]

L --> M[Updated Weights]

M --> B

M --> N[Prediction Output]

N --> O[Evaluation<br>XOR Classification Accuracy]
```


## Features

- Custom reverse-mode automatic differentiation (autograd) engine
- Scalar `Value` class with operator overloading
- Vector and Linear layers built on top of autograd
- Nonlinear activations (ReLU, Tanh, Sigmoid)
- Binary classification with stable loss functions
- Training loop implemented without external ML frameworks
- Validated on the XOR classification problem

## Motivation

Modern deep learning frameworks abstract away many important details.
This project was built to understand:
- how computation graphs are constructed
- how gradients flow through networks
- why certain loss/activation combinations are used
- common numerical stability and optimization pitfalls

## Structure

- `NNLib.ipynb` — Main implementation and experiments

The project is intentionally kept in a notebook format to allow easy experimentation
and inspection of intermediate results.

## Results

- Successfully trains a neural network to solve the XOR problem
- Achieves 100% classification accuracy
- Demonstrates correct gradient flow and learning behavior

## Notes

This project is intended for learning and exploration.
It is not optimized for performance or production use.

## Future Work (Optional)

- Refactor core logic into standalone Python modules
- Implement multi-class classification with softmax and cross-entropy
- Add optimizers such as Momentum or Adam
- Compare results against PyTorch implementations

## Lessons Learned

- Why sigmoid + BCE can cause saturation
- Why BCEWithLogits improves numerical stability
- How silent graph breaks can prevent learning
- Why modern frameworks fuse certain operations
