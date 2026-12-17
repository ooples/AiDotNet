using System;
using System.Collections.Generic;
using AiDotNet.MetaLearning.Algorithms;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.MetaLearning;
using Xunit;

namespace AiDotNet.Tests.UnitTests.MetaLearning;

/// <summary>
/// Reference tests for <see cref="TETNPAlgorithm{T, TInput, TOutput}"/> against Ashman et al., "Translation-Equivariant
/// Transformer Neural Processes" (ICML 2024): attention depends on the INPUT displacements x_i - x_j, so translating
/// every input leaves the refined representations unchanged, and no regularizer is needed for it.
/// </summary>
public class TETNPPaperTests
{
    private static TETNPAlgorithm<double, Matrix<double>, Vector<double>> Algorithm()
        => new(new TETNPOptions<double, Matrix<double>, Vector<double>>(new LinearVectorModel(2))
        {
            RepresentationDim = 4, NumHeads = 2, NumFrequencyBands = 3, Seed = 8,
        });

    private static AiDotNet.Data.Structures.TaskBatch<double, Matrix<double>, Vector<double>> Batch()
    {
        var task = new AiDotNet.Data.Structures.MetaLearningTask<double, Matrix<double>, Vector<double>>
        {
            SupportSetX = new Matrix<double>(new[,] { { 0.1, 0.5 }, { 1.2, -0.4 }, { -0.7, 0.3 } }),
            SupportSetY = new Vector<double>(new[] { 4.0, -3.0, 5.0 }),
            QuerySetX = new Matrix<double>(new[,] { { 0.4, 0.2 }, { -1.0, 0.9 } }),
            QuerySetY = new Vector<double>(new[] { 2.0, -1.5 }),
            NumWays = 1, NumShots = 3, NumQueryPerClass = 2,
        };
        return new AiDotNet.Data.Structures.TaskBatch<double, Matrix<double>, Vector<double>>(new[] { task });
    }

    [Fact]
    public void Defaults_UseNoEquivarianceRegularizer()
    {
        Assert.Equal(0.0, new TETNPOptions<double, Matrix<double>, Vector<double>>(new LinearVectorModel(2)).EquivarianceRegWeight);
    }

    [Fact]
    public void MetaTrain_LearnsTheRelativePositionWeights()
    {
        // The relative-position weights are part of the head that scores the query likelihood, so each meta-training
        // step moves them (they used to be read only by an SPSA side objective that scored unmodulated predictions).
        var model = new LinearVectorModel(2);
        model.SetParameters(new Vector<double>(new[] { 0.8, -0.6, 0.3 }));
        var algorithm = new TETNPAlgorithm<double, Matrix<double>, Vector<double>>(
            new TETNPOptions<double, Matrix<double>, Vector<double>>(model)
            {
                RepresentationDim = 4, NumHeads = 2, NumFrequencyBands = 3, Seed = 8,
            });
        Assert.Empty(algorithm.RelativePositionParametersForTesting.ToArray());

        algorithm.MetaTrain(Batch());
        var first = algorithm.RelativePositionParametersForTesting.ToArray();
        Assert.Equal((1 + 2 * 3) * 2, first.Length);
        algorithm.MetaTrain(Batch());
        var second = algorithm.RelativePositionParametersForTesting.ToArray();

        Assert.True(first.Zip(second, (a, b) => Math.Abs(a - b)).Max() > 1e-12, "MetaTrain did not move the relative-position weights.");
    }

    [Fact]
    public void Adapt_PredictsWithTheTrainedHead()
    {
        var algorithm = Algorithm();
        algorithm.MetaTrain(Batch());
        var task = Batch().Tasks[0];
        var adapted = Assert.IsType<NeuralProcessModel<double, Matrix<double>, Vector<double>>>(algorithm.Adapt(task));
        var prediction = adapted.Predict(task.QueryInput);
        Assert.Equal(2, prediction.Length);
        Assert.All(prediction.ToArray(), p => Assert.False(double.IsNaN(p) || double.IsInfinity(p)));
    }
}
