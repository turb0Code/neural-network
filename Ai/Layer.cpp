#include "Layer.h"

Layer::Layer(int size, int input_size) {
    for (int i = 0; i < size; i++) {
        neurons.emplace_back(input_size);
    }
}

vector<float> Layer::forward(const std::vector<float>& inputs) {
    outputs.clear();
    for (auto& neuron : neurons) {
        outputs.push_back(neuron.activate(inputs));  // dla ka¿dego neuronu dodaje wynik jego aktywacji do wektora wyjœæ warstwy
    }

    return outputs;
}
