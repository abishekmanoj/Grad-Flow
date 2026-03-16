# GradFlow

GradFlow is a **minimal deep learning framework built from scratch in Python** designed to show how neural networks and automatic differentiation work internally.

The goal of this project is educational: instead of relying on large frameworks like PyTorch or TensorFlow, GradFlow builds the core ideas from the ground up so you can see exactly what is happening behind the scenes.

At its core, GradFlow implements a **scalar automatic differentiation engine** and a small neural network library that can train simple models using **backpropagation**.

Every number in a computation becomes a **node in a computation graph**, and gradients are calculated using **reverse-mode automatic differentiation**.

The project focuses on **clarity and understanding**, not performance.

---

# Why GradFlow?

Modern deep learning frameworks hide a lot of complexity. That’s great for productivity, but it can make it difficult to understand how things actually work.

GradFlow was built to answer questions like:

- How does backpropagation actually compute gradients?
- What does a computation graph look like?
- How do neural networks propagate gradients through layers?
- What does PyTorch’s autograd system do internally?

GradFlow keeps the implementation **small, readable, and transparent** so these ideas become easy to follow.

---

# Features

GradFlow includes a few core components:

- A **scalar automatic differentiation engine**
- A **minimal neural network library**
- **MLP support** with configurable architectures
- **Graph visualization** of computation graphs
- A **training notebook** demonstrating how to train a small model

The codebase is intentionally simple so each part can be understood independently.

---

# Project Structure

```
gradflow/
│
├── engine.py
├── neural_net.py
├── graph.py
└── __init__.py
│
├── train.ipynb
└── README.md
```

### File overview

**engine.py**

Implements the automatic differentiation engine and the `Value` class.

**neural_net.py**

Contains neural network building blocks such as neurons, layers, and multi-layer perceptrons.

**graph.py**

Provides tools for visualizing computation graphs using Graphviz.

**train.ipynb**

A Jupyter notebook demonstrating how to train a neural network using GradFlow.

---

# Autograd Engine

The core of GradFlow is implemented in `engine.py`.

The main component is the **Value** class.

A `Value` represents a **single scalar value in a computation graph**.

Each instance stores:

- the numeric value (`data`)
- the gradient (`grad`)
- the operation that produced it
- references to parent nodes
- a backward function used during gradient propagation

This design allows every operation to build a **computation graph dynamically**.

### Supported Operations

GradFlow supports common scalar operations such as:

- addition
- subtraction
- multiplication
- division
- exponentiation
- negation
- tanh
- ReLU
- sigmoid
- exponential
- logarithm

Each operation automatically constructs the graph and defines how gradients should propagate.

---

# Backpropagation

Gradients are computed using **reverse-mode automatic differentiation**.

When `backward()` is called on a value:

1. The computation graph is **topologically sorted**
2. Gradients are initialized
3. Nodes are processed in reverse order
4. Each node propagates gradients to its parents

This is essentially the same principle used in frameworks like **PyTorch**.

Example:

```python
from gradflow.engine import Value

a = Value(2.0)
b = Value(3.0)

c = a * b
d = c + a

d.backward()

print(a.grad)
print(b.grad)
```

---

# Neural Network Module

The neural network components are implemented in `neural_net.py`.

GradFlow provides three core building blocks:

- **Neuron**
- **Layer**
- **MLP (Multi-Layer Perceptron)**

These components mirror the structure used in real deep learning frameworks.

---

## Neuron

A neuron contains:

- a set of weights
- a bias
- an activation function

It computes:

```
output = activation(w1*x1 + w2*x2 + ... + b)
```

---

## Layer

A layer is simply a **collection of neurons**.

The input is passed through each neuron and their outputs are returned.

---

## MLP (Multi-Layer Perceptron)

An MLP stacks multiple layers together.

You can define arbitrary architectures such as:

```
[3, 4, 4, 1]
```

which means:

- 3 input features
- two hidden layers with 4 neurons
- 1 output neuron

Example:

```python
from gradflow.neural_net import MLP

model = MLP(3, [4, 4, 1])

x = [1.0, 2.0, 3.0]
y = model(x)

print(y)
```

---

# Graph Visualization

GradFlow also includes tools to **visualize computation graphs**.

Implemented in `graph.py`, this uses **Graphviz** to display:

- nodes
- operations
- connections
- values
- gradients

This makes it much easier to understand how gradients propagate during backpropagation.

Example:

```python
from gradflow.graph import draw_dot

draw_dot(loss)
```

The visualization shows the entire computational structure of the network.

---

# Training Example

The repository includes a **Jupyter Notebook** demonstrating how to train a neural network.

File:

```
train.ipynb
```

The notebook walks through the full training process:

1. Define a small dataset
2. Create an MLP
3. Generate predictions
4. Compute squared error loss
5. Perform backpropagation
6. Update parameters using gradient descent
7. Track and plot training loss

Even though GradFlow is minimal, it can still successfully train a small neural network.

---

# Example Training Loop

A simplified training loop looks like this:

```python
for k in range(100):

    # forward pass
    ypred = [model(x) for x in xs]

    # compute loss
    loss = sum((yout - ygt)**2 for ygt, yout in zip(ys, ypred))

    # zero gradients
    for p in model.parameters():
        p.grad = 0

    # backward pass
    loss.backward()

    # update parameters
    for p in model.parameters():
        p.data += -0.05 * p.grad

    print(k, loss.data)
```

This demonstrates the **entire deep learning training pipeline in only a few lines of code**.

---

# Requirements

GradFlow has very minimal dependencies.

Python version:

```
Python 3.8+
```

Optional dependency for graph visualization:

```
pip install graphviz
```

---

# Inspiration

GradFlow is inspired by several educational projects and frameworks:

- Andrej Karpathy's **micrograd**
- PyTorch's **autograd system**
- minimal deep learning frameworks used for teaching

These projects helped demonstrate how powerful deep learning concepts can be implemented with surprisingly little code.

---

# Goals of the Project

GradFlow was built to help developers understand:

- how **computation graphs** are constructed
- how **gradients flow through networks**
- how **backpropagation works internally**
- how neural networks are built from basic primitives

The project intentionally avoids unnecessary abstractions to keep the implementation **simple and easy to read**.

---

# Future Improvements

Possible future additions include:

- vector and tensor support
- additional activation functions
- optimizers (Adam, RMSprop)
- dataset utilities
- mini-batch training
- more visualization tools

---

# Author

Abishek Manoj.