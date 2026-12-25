using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>Clipping is a choice of the caller: neither network clips by default, and both read the option.</summary>
public class DefaultGradientClippingTests
{
    [Fact]
    public void ConvolutionalNetworkClipsOnlyWhenAsked()
    {
        NeuralNetworkArchitecture<double> Architecture() => new(InputType.ThreeDimensional, NeuralNetworkTaskType.ImageClassification,
            inputHeight: 8, inputWidth: 8, inputDepth: 1, outputSize: 3);
        Assert.Equal(0, new ConvolutionalNeuralNetwork<double>(Architecture()).MaxGradNormValue);
        Assert.Equal(0.3, new ConvolutionalNeuralNetwork<double>(
            Architecture(), options: new ConvolutionalNeuralNetworkOptions { MaxGradNorm = 0.3 }).MaxGradNormValue);
    }

    [Fact]
    public void GatedRecurrentNetworkClipsOnlyWhenAsked()
    {
        NeuralNetworkArchitecture<double> Architecture() => new(InputType.TwoDimensional, NeuralNetworkTaskType.SequenceClassification,
            inputHeight: 4, inputWidth: 2, outputSize: 3);
        Assert.Equal(0, new GRUNeuralNetwork<double>(Architecture()).MaxGradNormValue);
        Assert.Equal(0.3, new GRUNeuralNetwork<double>(Architecture(), options: new GRUOptions { MaxGradNorm = 0.3 }).MaxGradNormValue);
    }
}
