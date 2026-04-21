import numpy as np
import math

# -------------------------------
# 1. Basic Neuron Calculation
# -------------------------------
inputs = [1.3, 2.4, 3.5]
weights = [5.6, 7.8, 9.2]
bias = 3

output = inputs[0]*weights[0] + inputs[1]*weights[1] + inputs[2]*weights[2] + bias
print("Single Neuron Output:", output)


# -------------------------------
# 2. Dot Product Example
# -------------------------------
inputs = [1, 2, 3, 4]
weights = [[1.2,3.4,5.6,7.8],
           [1.3,4.6,7.9,0.1],
           [2.4,5.9,2.0,-9.3]]
biases = [0.2, 3.4, 6.5]

output = np.dot(weights, inputs) + biases
print("Dot Product Output:", output)


# -------------------------------
# 3. Multi-layer (Manual)
# -------------------------------
inputs = [[2,1,4,5],
          [0.1,0.3,0.5,0.6],
          [1.5,3.7,3.3,-0.8]]

weights = [[0.2,0.8,-0.5,1.0],
           [0.5,-0.9,0.26,-0.5],
           [-0.26,-0.27,0.17,0.87]]

biases = [1, 0.5, 2]

weights2 = [[0.1,0.14,-0.5],
            [-0.5,0.12,-0.33],
            [-0.44,0.73,-0.13]]

biases2 = [-1, 2, -0.5]

layer1_output = np.dot(inputs, np.array(weights).T) + biases
layer2_output = np.dot(layer1_output, np.array(weights2).T) + biases2

print("Two Layer Output:", layer2_output)


# -------------------------------
# 4. Classes: Dense + ReLU + Softmax
# -------------------------------
class Layer_Dense:
    def __init__(self, n_inputs, n_neurons):
        self.weights = 0.01 * np.random.randn(n_inputs, n_neurons)
        self.biases = np.zeros((1, n_neurons))

    def forward(self, inputs):
        self.output = np.dot(inputs, self.weights) + self.biases


class Activation_ReLU:
    def forward(self, inputs):
        self.output = np.maximum(0, inputs)


class Activation_Softmax:
    def forward(self, inputs):
        exp_values = np.exp(inputs - np.max(inputs, axis=1, keepdims=True))
        probabilities = exp_values / np.sum(exp_values, axis=1, keepdims=True)
        self.output = probabilities


# Sample Input
X = np.array([
    [1, 2],
    [2, 3],
    [3, 1],
    [4, 2]
])

# Forward Pass
layer1 = Layer_Dense(2, 4)
activation1 = Activation_ReLU()

layer2 = Layer_Dense(4, 3)
activation2 = Activation_Softmax()

layer1.forward(X)
activation1.forward(layer1.output)

layer2.forward(activation1.output)
activation2.forward(layer2.output)

print("Final Output (Softmax):")
print(activation2.output[:5])


# -------------------------------
# 5. Loss Calculation (Cross Entropy)
# -------------------------------
softmax_output = [0.7, 0.1, 0.2]
target_output = [1, 0, 0]

loss = -(math.log(softmax_output[0])*target_output[0] +
         math.log(softmax_output[1])*target_output[1] +
         math.log(softmax_output[2])*target_output[2])

print("Loss:", loss)
print("Simplified Loss:", -(math.log(0.7)))
