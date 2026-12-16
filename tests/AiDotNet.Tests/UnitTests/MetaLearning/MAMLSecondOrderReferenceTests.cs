using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Structures;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.MetaLearning.Algorithms;
using AiDotNet.MetaLearning.Models;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.MetaLearning;

/// <summary>
/// MAML with <c>UseFirstOrder = false</c> must compute the exact second-order meta-gradient (checked against
/// PyTorch autograd through the inner loop), and meta-learners must accept library networks (issue #2935).
/// </summary>
public class MAMLSecondOrderReferenceTests
{
    private static TaskBatch<double, Matrix<double>, Vector<double>> LinearBatch() =>
        new(new[]
        {
            new MetaLearningTask<double, Matrix<double>, Vector<double>>
            {
                SupportSetX = new Matrix<double>(new[,] { { 1, 0.5 }, { -0.3, 0.8 }, { 0.2, -1 }, { 0.7, 0.1 } }),
                SupportSetY = new Vector<double>(new[] { 1, -0.5, 0.3, 0.9 }),
                QuerySetX = new Matrix<double>(new[,] { { 0.4, 0.4 }, { -1, 0.2 }, { 0.6, -0.6 } }),
                QuerySetY = new Vector<double>(new[] { 0.2, -0.7, 0.5 }),
                NumWays = 1, NumShots = 4, NumQueryPerClass = 3,
            },
        });

    private static double[] MetaTrainOnce(int steps, bool firstOrder)
    {
        var model = new LinearVectorModel(2);
        model.SetParameters(new Vector<double>(new[] { 0.3, -0.2, 0.1 })); // [w0, w1, b]
        var options = new MAMLOptions<double, Matrix<double>, Vector<double>>(model)
        {
            InnerLearningRate = 0.1,
            OuterLearningRate = 0.5,
            AdaptationSteps = steps,
            UseFirstOrder = firstOrder,
            GradientClipThreshold = null,
            LossFunction = new MeanSquaredErrorLoss<double>(),
        };
        new MAMLAlgorithm<double, Matrix<double>, Vector<double>>(options).MetaTrain(LinearBatch());
        return model.GetParameters().ToArray();
    }

    [Theory]
    [InlineData(1, 0.451248, -0.230952, -0.027410)]
    [InlineData(3, 0.417519, -0.211984, -0.021240)]
    public void SecondOrder_MatchesExactMamlThroughTheInnerLoop(int steps, double w0, double w1, double b)
    {
        var p = MetaTrainOnce(steps, firstOrder: false);

        // torch exact MAML (autograd through the inner SGD steps). FOMAML gives 0.4517, -0.236316, -0.045 at 1 step.
        Assert.Equal(w0, p[0], 5);
        Assert.Equal(w1, p[1], 5);
        Assert.Equal(b, p[2], 5);
    }

    [Theory]
    [InlineData(1, 0.4517, -0.236316, -0.045)]
    [InlineData(3, 0.403771, -0.225679, -0.096334)]
    public void FirstOrder_StillMatchesFomaml(int steps, double w0, double w1, double b)
    {
        var p = MetaTrainOnce(steps, firstOrder: true);

        Assert.Equal(w0, p[0], 5);
        Assert.Equal(w1, p[1], 5);
        Assert.Equal(b, p[2], 5);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void SecondOrder_RejectsACustomInnerOptimizer_FirstOrderAcceptsIt(bool firstOrder)
    {
        var options = new MAMLOptions<double, Matrix<double>, Vector<double>>(new LinearVectorModel(2))
        {
            UseFirstOrder = firstOrder,
            LossFunction = new MeanSquaredErrorLoss<double>(),
            InnerOptimizer = new AdamOptimizer<double, Matrix<double>, Vector<double>>(null,
                new AdamOptimizerOptions<double, Matrix<double>, Vector<double>> { InitialLearningRate = 0.1 }),
        };

        if (firstOrder)
        {
            _ = new MAMLAlgorithm<double, Matrix<double>, Vector<double>>(options);
            return;
        }

        // Second order differentiates through plain SGD steps: an inner optimizer would silently change the algorithm.
        var ex = Assert.Throws<ArgumentException>(() => new MAMLAlgorithm<double, Matrix<double>, Vector<double>>(options));
        Assert.Contains("UseFirstOrder = true", ex.Message);
    }

    [Fact]
    public void MetaTrain_AcceptsANeuralNetwork()
    {
        var net = new NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 1,
            layers: new List<ILayer<double>> { new DenseLayer<double>(1, (IActivationFunction<double>)new IdentityActivation<double>()) }));
        var before = net.GetParameters().ToArray();
        var task = new MetaLearningTask<double, Tensor<double>, Tensor<double>>
        {
            SupportSetX = new Tensor<double>(new[] { 4, 2 }, new Vector<double>(new[] { 1, 0.5, -0.3, 0.8, 0.2, -1, 0.7, 0.1 })),
            SupportSetY = new Tensor<double>(new[] { 4, 1 }, new Vector<double>(new[] { 1, -0.5, 0.3, 0.9 })),
            QuerySetX = new Tensor<double>(new[] { 3, 2 }, new Vector<double>(new[] { 0.4, 0.4, -1, 0.2, 0.6, -0.6 })),
            QuerySetY = new Tensor<double>(new[] { 3, 1 }, new Vector<double>(new[] { 0.2, -0.7, 0.5 })),
            NumWays = 1, NumShots = 4, NumQueryPerClass = 3,
        };
        var maml = new MAMLAlgorithm<double, Tensor<double>, Tensor<double>>(
            new MAMLOptions<double, Tensor<double>, Tensor<double>>(net) { LossFunction = new MeanSquaredErrorLoss<double>() });

        // CloneModel used to require System.ICloneable and threw for every library network.
        double loss = maml.MetaTrain(new TaskBatch<double, Tensor<double>, Tensor<double>>(new[] { task }));

        Assert.False(double.IsNaN(loss) || double.IsInfinity(loss));
        var after = net.GetParameters().ToArray();
        Assert.Contains(Enumerable.Range(0, after.Length), i => after[i] != before[i]);
    }
}
