# GradFlow

GradFlow is a **minimal deep learning framework built from scratch in Python** designed to demonstrate how **automatic differentiation and neural networks work internally**.

The goal of this project is educational clarity. Instead of hiding the mechanics behind large libraries, GradFlow shows exactly how gradients flow through a computation graph and how neural networks are trained using backpropagation.

Every number in a computation becomes a **node in a computation graph**, and gradients are computed using **reverse-mode automatic differentiation**.

GradFlow is heavily inspired by **Andrej Karpathy's micrograd**, but organized as a small modular mini-library.


---

# What This Project Demonstrates

GradFlow helps illustrate the core ideas behind modern deep learning frameworks:

- How **computation graphs** are built
- How **automatic differentiation** works
- How **backpropagation** propagates gradients
- How **neural networks** are constructed from simple building blocks
- How models are trained using **gradient descent**

The implementation intentionally avoids unnecessary abstractions so the code stays easy to read and understand.


---

# Project Structure

```
gradflow/
│
├── engine.py        # Autograd engine
├── neural_net.py    # Neural network modules
├── graph.py         # Computation graph visualization
└── __init__.py
│
train.ipynb          # Training example notebook
README.md
```

Each module focuses on a single core concept.


---

# 1. Autograd Engine

Implemented in **`engine.py`**.

The heart of GradFlow is the `Value` class.  
Each `Value` object represents a **scalar node in a computation graph**.

Every value stores:

- the numeric data
- the gradient
- the operation that created it
- references to parent nodes
- a backward function for gradient propagation

Example internal structure:

```
Value
 ├── data
 ├── grad
 ├── _prev (parent nodes)
 ├── _op (operation)
 └── _backward()
```

Supported operations include:

- addition
- subtraction
- multiplication
- division
- power
- negation
- tanh
- ReLU
- sigmoid
- exponential
- logarithm

Gradients are computed using:

```
Value.backward()
```

This method performs **topological sorting of the computation graph** and propagates gradients backwards.


---

# 2. Neural Network Module

Implemented in **`neural_net.py`**.

This module provides simple neural network building blocks.

### Neuron

A neuron contains:

- weights
- a bias

It computes:

```
output = activation(w · x + b)
```

### Layer

A layer is simply a **collection of neurons**.

Inputs are passed through each neuron independently.

### MLP (Multi-Layer Perceptron)

The MLP stacks multiple layers together.

Example architecture:

```
MLP(3, [4, 4, 1])
```

This represents:

```
3 inputs → 4 neurons → 4 neurons → 1 output
```

This structure allows flexible network architectures.


---

# 3. Graph Visualization

Implemented in **`graph.py`**.

GradFlow can visualize computation graphs using **Graphviz**.

The visualization shows:

- nodes
- operations
- connections
- values
- gradients

This is extremely useful for understanding how gradients propagate through the network.

Example:

```
value → operation → value → operation → value
```

Graph visualization makes the gradient flow visible.


---

# 4. Training Example

The repository includes a Jupyter notebook:

```
train.ipynb
```

This notebook demonstrates a full training loop using GradFlow.

The example:

- defines a small dataset
- builds an MLP
- computes predictions
- calculates squared error loss
- runs backpropagation
- updates parameters using gradient descent
- plots the training loss

Even with this tiny framework, the network successfully learns the dataset.


---

# Installation

Clone the repository:

```
git clone https://github.com/yourusername/Grad-Flow.git
cd GradFlow
```

The framework only requires Python.

Recommended version:

```
Python 3.8+
```

Optional dependency for graph visualization:

```
pip install graphviz
```


---

# Usage Examples

## Basic Autograd Example

```
from gradflow.engine import Value

a = Value(2.0)
b = Value(-3.0)

c = a * b
d = c + a

d.backward()

print(d.data)
print(a.grad)
print(b.grad)
```

This builds a computation graph and computes gradients using backpropagation.


---

## Building a Neural Network

```
from gradflow.neural_net import MLP

model = MLP(3, [4, 4, 1])

x = [Value(1.0), Value(2.0), Value(3.0)]

y = model(x)

print(y)
```

This creates a small neural network and runs a forward pass.


---

## Simple Training Loop

```
for epoch in range(100):

    preds = [model(x) for x in xs]

    loss = sum((pred - y) ** 2 for pred, y in zip(preds, ys))

    for p in model.parameters():
        p.grad = 0.0

    loss.backward()

    for p in model.parameters():
        p.data += -0.05 * p.grad
```

This demonstrates the entire learning process:

- forward pass
- loss calculation
- backpropagation
- parameter update


---

# Goals of the Project

GradFlow is designed to help understand the **foundations of deep learning frameworks**.

It demonstrates:

- how computation graphs are built
- how gradients propagate
- how reverse-mode autodiff works
- how neural networks are constructed
- how models are trained using gradient descent


---

# Inspiration

This project was inspired by:

- Andrej Karpathy's **micrograd**
- PyTorch's **autograd system**

---

# Author
Abishek Manoj