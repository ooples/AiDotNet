using System;
using System.Reflection;
using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.Inference;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines.Export;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Inference;

/// <summary>
/// The compiled plans of a result hold device memory, so they are released when the result is disposed and not when a
/// garbage collection finds them.
/// </summary>
public class CompiledPredictorReleaseTests
{
    [Fact]
    public void DisposingAResult_ReleasesItsCompiledPlans()
    {
        using var network = new FeedForwardNeuralNetwork<float>(new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Simple, inputSize: 4, outputSize: 2));
        var result = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(network)
            .ConfigureJitCompilation(JitCompilationConfig.Default)
            .BuildForInference();
        CompiledNeuralPredictor<float> predictor;
        ProgramPackage package;
        using (result)
        {
            for (int i = 0; i < 3; i++)
                result.Predict(new Tensor<float>(new[] { 1, 4 }, new Vector<float>(new[] { 0.1f * i, 0.2f, 0.3f, 0.4f })));
            predictor = Assert.IsType<CompiledNeuralPredictor<float>>(Field(result, "_compiledPredictor"));
            package = Assert.IsType<ProgramPackage>(Field(predictor, "_package"));
            Assert.NotEmpty(package.Targets);
        }

        Assert.Empty(package.Targets);
        Assert.Null(Field(result, "_compiledPredictor"));
        Assert.Null(Field(predictor, "_package"));
    }

    private static object? Field(object owner, string name)
    {
        var field = owner.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new MissingFieldException(owner.GetType().Name, name);
        return field.GetValue(owner);
    }
}
