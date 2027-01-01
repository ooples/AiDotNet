using AiDotNet.Enums;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.SpeechRecognition.Specialized;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// The network of Chen, Parada and Heigold (2014) ends in a softmax and learns with the cross-entropy. It took the squared
/// error of the other audio networks before, which hardly corrects a sure but wrong answer.
/// </summary>
public class KeywordSpottingLossTests
{
    [Fact(Timeout = 120000)]
    public async Task ItLearnsWithTheCrossEntropyOfEveryRow()
    {
        await Task.Yield();
        const int rows = 4, features = 6, labels = 3;
        var architecture = new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputSize: features, outputSize: labels);
        using var network = new KeywordSpotting<double>(architecture, new KeywordSpottingOptions { EncoderDim = 16, NumEncoderLayers = 2, Seed = 3 });
        Assert.IsType<CategoricalCrossEntropyLoss<double>>(network.DefaultLossFunction);

        var sounds = new Tensor<double>(new[] { rows, features });
        for (int i = 0; i < sounds.Length; i++) sounds[i] = Math.Sin(1.7 * i + .3);
        var target = new Tensor<double>(new[] { rows, labels });
        for (int row = 0; row < rows; row++) target[row, row % labels] = 1;

        var chances = network.Predict(sounds);
        double expected = -Enumerable.Range(0, rows).Average(row => Math.Log(chances[row, row % labels]));
        network.Train(sounds, target);
        Assert.Equal(expected, network.GetLastLoss(), 6);
    }
}
