using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Inputs;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.NeuralNetworks;

// Optimizer evaluation passes an identity feature selection straight through instead of copying the columns, so the
// training, validation and test subsets it reports share storage with the data it was given. Training must therefore
// write into none of it: through the facade the caller's X and Y stay bit-identical to copies taken before training;
// through the optimizer, the subsets it reports and the inputs it was given stay bit-identical to copies taken before
// training, and running the trained model leaves the reported subsets unchanged.
public sealed class FacadeTrainingInputAliasingTests
{
    private const int Inputs = 16, Hidden = 24, Classes = 4, Samples = 96, Batch = 32;

    private static (Tensor<float> x, Tensor<float> y) Data()
    {
        var rng = new Random(11);
        var x = new Tensor<float>(new[] { Samples, Inputs });
        var y = new Tensor<float>(new[] { Samples, Classes });
        for (int n = 0; n < Samples; n++)
        {
            int c = n % Classes;
            for (int d = 0; d < Inputs; d++) x[n, d] = (float)(rng.NextDouble() - 0.5 + (d % Classes == c ? 1.0 : 0.0));
            y[n, c] = 1f;
        }
        return (x, y);
    }

    private static NeuralNetwork<float> Mlp()
    {
        var layers = new List<ILayer<float>>
        {
            new FullyConnectedLayer<float>(Inputs, Hidden, new ReLUActivation<float>()),
            new FullyConnectedLayer<float>(Hidden, Classes, new SoftmaxActivation<float>()),
        };
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Simple,
            inputSize: Inputs,
            outputSize: Classes,
            layers: layers)
        {
            RandomSeed = 3,
        };
        return new NeuralNetwork<float>(architecture);
    }

    private static int[] Bits(Tensor<float> t)
    {
        var bits = new int[t.Length];
        // BitConverter.SingleToInt32Bits does not exist on net471, which this project also builds.
        for (int i = 0; i < t.Length; i++) bits[i] = BitConverter.ToInt32(BitConverter.GetBytes(t[i]), 0);
        return bits;
    }

    [Fact]
    public void OptimizerReportedSubsets_AndInputs_StayUnchanged()
    {
        var (x, y) = Data();
        Tensor<float> Rows(Tensor<float> source, int start, int count)
        {
            var t = new Tensor<float>(new[] { count, source.Shape[1] });
            for (int r = 0; r < count; r++)
                for (int c = 0; c < source.Shape[1]; c++) t[r, c] = source[start + r, c];
            return t;
        }
        var xTrain = Rows(x, 0, 64); var yTrain = Rows(y, 0, 64);
        var xVal = Rows(x, 64, 16); var yVal = Rows(y, 64, 16);
        var xTest = Rows(x, 80, 16); var yTest = Rows(y, 80, 16);
        var before = new[] { Bits(xTrain), Bits(xVal), Bits(xTest), Bits(yTrain), Bits(yVal), Bits(yTest) };
        var model = Mlp();
        var optimizer = new AdamOptimizer<float, Tensor<float>, Tensor<float>>(model,
            new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = 1e-2,
                MaxIterations = 10,
                BatchSize = Batch,
                UseEarlyStopping = false,
                Tolerance = 0,
            });
        var optimization = optimizer.Optimize(new OptimizationInputData<float, Tensor<float>, Tensor<float>>
        {
            XTrain = xTrain, YTrain = yTrain,
            XValidation = xVal, YValidation = yVal,
            XTest = xTest, YTest = yTest,
        });

        var reported = new[] { optimization.TrainingResult.X, optimization.ValidationResult.X, optimization.TestResult.X };
        var given = new[] { xTrain, xVal, xTest };
        for (int i = 0; i < 3; i++)
        {
            Assert.Equal(given[i].Shape.ToArray(), reported[i].Shape.ToArray());
            Assert.Equal(before[i], Bits(reported[i]));
            Assert.Equal(before[i], Bits(given[i]));
        }
        Assert.Equal(before[3], Bits(yTrain));
        Assert.Equal(before[4], Bits(yVal));
        Assert.Equal(before[5], Bits(yTest));

        Assert.NotNull(optimization.BestSolution);
        foreach (var subset in reported)
            optimization.BestSolution.Predict(subset);
        for (int i = 0; i < 3; i++)
            Assert.Equal(before[i], Bits(reported[i]));
    }

    [Fact(Timeout = 300_000)]
    public async Task Training_WritesIntoNeitherTheCallersDataNorTheReportedSubsets()
    {
        var (x, y) = Data();
        var xBits = Bits(x);
        var yBits = Bits(y);
        var optimizer = new AdamOptimizer<float, Tensor<float>, Tensor<float>>(null,
            new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = 1e-2,
                MaxIterations = 10,
                BatchSize = Batch,
                UseEarlyStopping = false,
                Tolerance = 0,
            });

        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(Mlp())
            .ConfigureOptimizer(optimizer)
            .ConfigureLossFunction(new CategoricalCrossEntropyLoss<float>())
            .ConfigureDataLoader(new InMemoryDataLoader<float, Tensor<float>, Tensor<float>>(x, y))
            .BuildAsync();

        Assert.Equal(xBits, Bits(x));
        Assert.Equal(yBits, Bits(y));

        // Running the trained model must not write into the caller's data either.
        result.Predict(x);
        Assert.Equal(xBits, Bits(x));
    }
}
