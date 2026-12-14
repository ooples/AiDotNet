using System;
using System.Linq;
using AiDotNet.Data.Structures;
using AiDotNet.Interfaces;
using AiDotNet.MetaLearning.Algorithms;
using AiDotNet.MetaLearning.Models;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.MetaLearning;

/// <summary>
/// Members a meta-learner derives from its meta-model when it is built (or resized during a load) must outlive any
/// TensorArena that was ambient at the time. HyperNeRF's positional encodings came from the arena, so once the arena
/// reused the buffer, meta-training a copy rewrote the original's encodings.
/// </summary>
public class MetaLearnerArenaLifetimeTests
{
    private const int Features = 3;

    private static TaskBatch<double, Matrix<double>, Vector<double>> Batch(int seed)
    {
        var random = new Random(seed);
        Matrix<double> X(int rows)
        {
            var x = new Matrix<double>(rows, Features);
            for (int i = 0; i < rows; i++)
                for (int j = 0; j < Features; j++) x[i, j] = random.NextDouble() - 0.5;
            return x;
        }

        Vector<double> Y(int rows)
        {
            var y = new Vector<double>(rows);
            for (int i = 0; i < rows; i++) y[i] = i % 2;
            return y;
        }

        return new TaskBatch<double, Matrix<double>, Vector<double>>(Enumerable.Range(0, 2)
            .Select(_ => new MetaLearningTask<double, Matrix<double>, Vector<double>>
            {
                SupportSetX = X(4), SupportSetY = Y(4), QuerySetX = X(4), QuerySetY = Y(4),
                NumWays = 2, NumShots = 2, NumQueryPerClass = 2, Name = "arena-task",
            }).ToArray());
    }

    private static IMetaLearner<double, Matrix<double>, Vector<double>> Create(string name) => name switch
    {
        "HyperNeRF" => new HyperNeRFMetaAlgorithm<double, Matrix<double>, Vector<double>>(
            new HyperNeRFMetaOptions<double, Matrix<double>, Vector<double>>(new LinearVectorModel(Features))),
        "FreqPrompt" => new FreqPromptAlgorithm<double, Matrix<double>, Vector<double>>(
            new FreqPromptOptions<double, Matrix<double>, Vector<double>>(new LinearVectorModel(Features))),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    [Theory]
    [InlineData("HyperNeRF")]
    [InlineData("FreqPrompt")]
    public void TrainingACopyUnderTheSameArena_LeavesTheOriginalsStateUnchanged(string name)
    {
        using var arena = TensorArena.Create();
        var learner = Create(name);
        learner.MetaTrain(Batch(8));
        var serializer = Assert.IsAssignableFrom<IModelSerializer>(learner);
        byte[] before;
        using (AiDotNet.Helpers.ModelPersistenceGuard.InternalOperation()) before = serializer.Serialize();

        var copy = Assert.IsAssignableFrom<IMetaLearner<double, Matrix<double>, Vector<double>>>(
            Assert.IsAssignableFrom<IFullModel<double, Matrix<double>, Vector<double>>>(learner).DeepCopy());
        copy.MetaTrain(Batch(9));

        byte[] after;
        using (AiDotNet.Helpers.ModelPersistenceGuard.InternalOperation()) after = serializer.Serialize();
        Assert.Equal(before, after);
    }
}
