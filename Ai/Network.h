#pragma once

#include "main.h"
#include "Layer.h"

class Network
{
public:
    vector<Layer> hidden_layers;
    Layer output;
    float learning_rate;

    Network(int input_size, vector<int> hidden_layers_size, int output_size, float learning_rate);
    vector<float> forward(const vector<float>& inputs);
    void train(const vector<vector<float>>& X, const vector<vector<float>>& Y, int epochs);
};

