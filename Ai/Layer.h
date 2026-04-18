#pragma once

#include "main.h"
#include "Neuron.h"

class Layer
{
public:
    vector<Neuron> neurons;
    vector<float> outputs;  // wektor wyjœæ
    Layer(int size, int input_size);
    vector<float> forward(const vector<float>& inputs);
};

