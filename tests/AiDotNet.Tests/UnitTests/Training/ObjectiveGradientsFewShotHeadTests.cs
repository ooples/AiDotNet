using System;
using System.Linq;
using AiDotNet.MetaLearning.Algorithms;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Training;

/// <summary>
/// Pins the few-shot head gradients the meta-learner base now takes from <c>TapeTrainingStepper.ObjectiveGradients</c>
/// to the hand-written tape it replaced, and to central finite differences of the same episode loss.
/// </summary>
[Collection("EngineCurrentGlobalState")]
public sealed class ObjectiveGradientsFewShotHeadTests
{
    private static readonly int[] SupportLabels = { 0, 0, 1, 1 };
    private static readonly int[] QueryLabels = { 1, 0 };

    private static Tensor<double> Filled(int[] shape, int seed)
    {
        var random = new Random(seed);
        int length = shape.Aggregate(1, (a, b) => a * b);
        return new Tensor<double>(Enumerable.Range(0, length).Select(_ => random.NextDouble() - 0.5).ToArray(), shape);
    }

    // A learned head over the episode: logits = query·W + (query·supportᵀ)·V, so the gradient flows through both the
    // query and the support embeddings. U is a head tensor the loss never reads.
    private static (FewShotEpisodeObjective<double> Objective, Tensor<double>[] Head) Episode()
    {
        var w = Filled(new[] { 3, 2 }, 11);
        var v = Filled(new[] { 4, 2 }, 12);
        var u = Filled(new[] { 2, 2 }, 13);
        var episode = PrototypeEpisode<double>.Build(SupportLabels, QueryLabels);
        Func<FewShotSupport<double>, Tensor<double>, Tensor<double>> head = (support, query) =>
        {
            var engine = AiDotNetEngine.Current;
            var direct = engine.TensorMatMul(query, w);
            var similarity = engine.TensorMatMul(query, engine.TensorTranspose(support.Embeddings));
            return engine.TensorAdd(direct, engine.TensorMatMul(similarity, v));
        };
        var objective = new FewShotEpisodeObjective<double>(SupportLabels, episode, head, null, null, null);
        return (objective, new[] { w, v, u });
    }

    [Fact]
    public void HeadGradients_MatchTheReplacedHandWrittenTape_AndFiniteDifferences()
    {
        var embeddings = Filled(new[] { SupportLabels.Length + QueryLabels.Length, 3 }, 7);
        var placeholder = new Tensor<double>(new[] { embeddings.Shape[0], 1 });
        var (objective, head) = Episode();

        var (loss, shared) = TapeTrainingStepper<double>.ObjectiveGradients(
            head, () => objective.ComputeTapeLoss(embeddings, placeholder));

        // The code this replaced in MetaLearnerBase, verbatim in shape.
        Vector<double>[] old = new Vector<double>[head.Length];
        double oldLoss;
        using (var tape = new GradientTape<double>())
        {
            var lossTensor = objective.ComputeTapeLoss(embeddings, placeholder);
            oldLoss = lossTensor[0];
            var gradients = tape.ComputeGradients(lossTensor, head.ToArray());
            for (int i = 0; i < head.Length; i++)
                old[i] = gradients.TryGetValue(head[i], out var g) ? g.ToVector() : new Vector<double>(head[i].Length);
        }

        Assert.Equal(oldLoss, loss, 12);
        for (int i = 0; i < head.Length; i++)
        {
            var actual = shared[i].ToVector();
            Assert.Equal(old[i].Length, actual.Length);
            for (int k = 0; k < actual.Length; k++) Assert.Equal(old[i][k], actual[k], 12);
        }

        Assert.All(shared[2].ToVector().ToArray(), g => Assert.Equal(0.0, g));

        const double h = 1e-6;
        for (int i = 0; i < 2; i++)
        {
            var values = head[i].ToVector();
            for (int k = 0; k < values.Length; k++)
            {
                double saved = head[i].GetFlat(k);
                head[i].SetFlat(k, saved + h);
                double plus = objective.ComputeTapeLoss(embeddings, placeholder)[0];
                head[i].SetFlat(k, saved - h);
                double minus = objective.ComputeTapeLoss(embeddings, placeholder)[0];
                head[i].SetFlat(k, saved);
                Assert.Equal((plus - minus) / (2 * h), shared[i].GetFlat(k), 6);
            }
        }
    }
}
