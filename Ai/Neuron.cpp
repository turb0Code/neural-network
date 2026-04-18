#include "Neuron.h"
#include "main.h"

float sigmoid(float x);

Neuron::Neuron(int size)
{
    for (int i = 0; i < size; i++) {
        weights.push_back(((float)rand() / RAND_MAX) * 2 - 1);
        // przypisanie losowych wartoœci do wag
    }

    bias = ((float)rand() / RAND_MAX) * 2 - 1;  // losowy bias
    output = 0.0;  // wyjœcie neuronu
    delta = 0.0;
}

float Neuron::activate(const vector<float>& inputs) {
    float sum = bias;  // ustawia sumê na bias, ¿eby potem ju¿ nie musieæ go dodawaæ
    for (size_t i = 0; i < weights.size(); i++) {
        sum += inputs[i] * weights[i];  // suma wa¿ona wejœæ
    }
    output = sigmoid(sum);  // obliczanie wyjœcia neuronu
    return output;
}
