using System;
using System.Linq;
using AiDotNet.Interfaces;
using AiDotNet.KnowledgeDistillation;
using AiDotNet.KnowledgeDistillation.Strategies;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.KnowledgeDistillation;

/// <summary>
/// Distillation input validation (labels, teacher shapes, sparse targets), float range handling (extreme temperatures,
/// large logits and rows), and the tensor-path opt-in for derived strategies.
/// </summary>
public sealed class DistillationInputValidationAndRangeTests
{
    // float.IsFinite does not exist on .NET Framework 4.7.1.
    private static bool IsFiniteSingle(float value) => !float.IsNaN(value) && !float.IsInfinity(value);

    private static Tensor<float> T2(int rows, int cols, params float[] values) => new(values, new[] { rows, cols });

    /// <summary>A matrix-only strategy with a fixed loss and gradient, for the base class's tensor bridge.</summary>
    private sealed class FixedStrategy : DistillationStrategyBase<float>
    {
        private readonly float _loss;
        private readonly float _gradient;

        public FixedStrategy(float loss, float gradient, double alpha = 0.5) : base(2.0, alpha)
        {
            _loss = loss;
            _gradient = gradient;
        }

        public Matrix<float>? LastLabels { get; private set; }

        public override float ComputeLoss(Matrix<float> s, Matrix<float> t, Matrix<float>? y = null)
        {
            LastLabels = y;
            return _loss;
        }

        public override Matrix<float> ComputeGradient(Matrix<float> s, Matrix<float> t, Matrix<float>? y = null)
        {
            var g = new Matrix<float>(s.Rows, s.Columns);
            for (int r = 0; r < s.Rows; r++)
                for (int c = 0; c < s.Columns; c++)
                    g[r, c] = _gradient;
            return g;
        }
    }

    private sealed class CustomKl : DistillationLoss<float>
    {
        public CustomKl() : base(2.0, 0.5) { }

        public override float ComputeLoss(Matrix<float> s, Matrix<float> t, Matrix<float>? y = null) => 7f;
    }

    [Fact]
    public void StrategyBase_RejectsTeacherWithADifferentClassAxis()
    {
        var strategy = new FixedStrategy(1f, 0f);
        var student = T2(2, 3, 1, 2, 3, 4, 5, 6);
        var teacher = T2(3, 2, 1, 2, 3, 4, 5, 6);
        Assert.Throws<ArgumentException>(() => strategy.ComputeLossTensor(student, teacher));

        // An equivalent layout of the same rows and classes is accepted.
        var teacher3D = new Tensor<float>(new float[] { 1, 2, 3, 4, 5, 6 }, new[] { 1, 2, 3 });
        Assert.Equal(1f, strategy.ComputeLossTensor(student, teacher3D).ToArray()[0], 5);
    }

    [Fact]
    public void StrategyBase_RejectsLabelsOfNeitherLayoutInsteadOfDroppingThem()
    {
        var strategy = new FixedStrategy(1f, 0f);
        var student = T2(2, 3, 1, 2, 3, 4, 5, 6);
        Assert.Throws<ArgumentException>(() => strategy.ComputeLossTensor(student, student, new Tensor<float>(new float[4], new[] { 4 })));
        Assert.Throws<ArgumentException>(() => strategy.ComputeLossTensor(student, student, null, new Tensor<int>(new[] { 0, 1, 2 }, new[] { 3 })));
        Assert.Throws<ArgumentOutOfRangeException>(() => strategy.ComputeLossTensor(student, student, null, new Tensor<int>(new[] { 0, 3 }, new[] { 2 })));

        // Valid class indices reach the matrix strategy as one-hot rows.
        strategy.ComputeLossTensor(student, student, null, new Tensor<int>(new[] { 2, 0 }, new[] { 2 }));
        Assert.NotNull(strategy.LastLabels);
        Assert.Equal(1f, strategy.LastLabels![0, 2]);
        Assert.Equal(1f, strategy.LastLabels[1, 0]);
    }

    [Fact]
    public void StrategyBase_ReportsTheLossWhenTheSurrogateIsLarge()
    {
        // Gradient 1e20 on logits of 1 makes the surrogate ~6e20: adding the loss to the detached offset first rounded it away.
        var strategy = new FixedStrategy(1f, 1e20f);
        var student = T2(2, 3, 1, 1, 1, 1, 1, 1);
        Assert.Equal(1f, strategy.ComputeLossTensor(student, student).ToArray()[0]);
    }

    [Fact]
    public void DerivedStrategies_UseTheirMatrixOverridesUnlessTheyOptIn()
    {
        Assert.True(new DistillationLoss<float>(2.0, 0.5).SupportsTensorExecution);
        var custom = new CustomKl();
        Assert.False(custom.SupportsTensorExecution);
        Assert.False(custom.SupportsCompiledTrainingPlan);

        var adapter = new DistillationLossAdapter<float>(custom);
        var logits = new Vector<float>(new float[] { 0.1f, 0.4f, -0.2f });
        Assert.Equal(7f, adapter.CalculateLoss(logits, logits));
    }

    [Fact]
    public void Hybrid_KeepsAPrivateCopyOfItsChildren()
    {
        var kl = new DistillationLoss<float>(2.0, 0.5);
        var children = new (IDistillationStrategy<float> Strategy, double Weight)[] { (kl, 1.0) };
        var hybrid = new HybridDistillationStrategy<float>(children);
        Assert.True(hybrid.SupportsTensorExecution);

        children[0] = (new FixedStrategy(1f, 0f), 1.0);
        var returned = hybrid.GetStrategies();
        returned[0] = (new FixedStrategy(1f, 0f), 1.0);

        Assert.Same(kl, hybrid.GetStrategies()[0].Strategy);
        var student = T2(1, 3, 0.1f, 0.2f, 0.3f);
        Assert.True(IsFiniteSingle(hybrid.ComputeLossTensor(student, student).ToArray()[0]));
    }

    [Fact]
    public void DistillationLoss_Float_KeepsExtremeTemperaturesFinite()
    {
        // T = 2e19: T^2 is not a float, yet the loss (~4.4e37) is.
        var hot = new DistillationLoss<float>(2e19, 0.0);
        var student = new Matrix<float>(1, 2);
        var teacher = new Matrix<float>(1, 2);
        teacher[0, 0] = 2e19f;
        float hotLoss = hot.ComputeLoss(student, teacher);
        Assert.True(IsFiniteSingle(hotLoss) && hotLoss > 1e37f, $"loss {hotLoss}");

        // T = 1e-50 narrows to 0 in float; the hard-only objective must still have a finite gradient.
        var cold = new DistillationLoss<float>(1e-50, 1.0);
        var labels = new Matrix<float>(1, 2);
        labels[0, 1] = 1f;
        var grad = cold.ComputeGradient(student, teacher, labels);
        Assert.All(new[] { grad[0, 0], grad[0, 1] }, g => Assert.True(IsFiniteSingle(g)));
        Assert.Equal(0.5f, grad[0, 0], 5);
        Assert.Equal(-0.5f, grad[0, 1], 5);
    }

    [Fact]
    public void CosineSimilarity_Float_HandlesRowsWhoseSquaresOverflow()
    {
        var a = T2(1, 2, 1e20f, 0f);
        var b = T2(1, 2, 1f, 0f);
        Assert.Equal(1f, DistillationHelper<float>.CosineSimilarityMatrix(a, b).ToArray()[0], 5);
    }

    [Fact]
    public void Bridge_RejectsMalformedHardTargetsOnEveryPath()
    {
        var engine = AiDotNetEngine.Current;
        var logits = T2(2, 3, 1, 2, 3, 4, 5, 6);
        var fourTargets = new Tensor<float>(new float[] { 0, 1, 0, 1 }, new[] { 4 });
        Assert.Throws<ArgumentException>(() => DistillationTensorEngineBridge<float>.DistillationKlCrossEntropy(
            engine, logits, logits, fourTargets, null, 1.0, 0.5));
        var probs = T2(2, 2, 0.5f, 0.3f, 0.6f, 0.2f);
        var idx = new Tensor<int>(new[] { 0, 1, 2, 0 }, new[] { 2, 2 });
        Assert.Throws<ArgumentException>(() => DistillationTensorEngineBridge<float>.SparseTopKTailDistillationLoss(
            engine, logits, probs, idx, fourTargets, null, 1.0, 0.5));

        // Teacher-only calls ignore labels entirely.
        Assert.True(IsFiniteSingle(DistillationTensorEngineBridge<float>.DistillationKlCrossEntropy(
            engine, logits, logits, fourTargets, null, 1.0, 0.0).ToArray()[0]));
    }

    [Fact]
    public void Bridge_DenseTargetsDoNotMultiplyZeroWeightsByInfiniteLogProbabilities()
    {
        var engine = AiDotNetEngine.Current;
        var student = T2(1, 2, -float.MaxValue, float.MaxValue);
        var dense = T2(1, 2, 0f, 1f);
        float denseLoss = DistillationTensorEngineBridge<float>.DistillationKlCrossEntropy(
            engine, student, student, dense, null, 1.0, 1.0).ToArray()[0];
        float indexLoss = DistillationTensorEngineBridge<float>.DistillationKlCrossEntropy(
            engine, student, student, null, new Tensor<int>(new[] { 1 }, new[] { 1 }), 1.0, 1.0).ToArray()[0];
        Assert.False(float.IsNaN(denseLoss));
        Assert.Equal(indexLoss, denseLoss, 5);
    }

    [Fact]
    public void Bridge_ClassIdsAsValuesKeepTheirSupervisionInACompiledPlan()
    {
        var engine = AiDotNetEngine.Current;
        var student = T2(2, 3, 0.2f, 1.1f, -0.4f, 0.9f, -0.3f, 0.5f);
        var teacher = T2(2, 3, 0.1f, 0.3f, 0.2f, -0.2f, 0.4f, 0.6f);
        var ids = new Tensor<float>(new float[] { 1, 2 }, new[] { 2 });
        var otherIds = new Tensor<float>(new float[] { 0, 1 }, new[] { 2 });

        float Eager(Tensor<float> labels) => DistillationTensorEngineBridge<float>.DistillationKlCrossEntropy(
            engine, student, teacher, labels, null, 2.0, 1.0).ToArray()[0];

        // References first: SetInputs copies the new inputs into the captured leaves, ids included.
        float expected = Eager(ids);
        float expectedOther = Eager(otherIds);
        Assert.True(Math.Abs(expected - expectedOther) > 0.5f, $"labels {expected} vs {expectedOther}");

        CompiledInferencePlan<float> plan;
        using (var scope = GraphMode.Enable())
        {
            var loss = DistillationTensorEngineBridge<float>.DistillationKlCrossEntropy(engine, student, teacher, ids, null, 2.0, 1.0);
            plan = scope.CompileInference(loss, new[] { student, ids });
        }

        using (plan)
        {
            Assert.Equal(expected, plan.Execute().ToArray()[0], 4);
            plan.SetInputs(new[] { student, otherIds });
            Assert.Equal(expectedOther, plan.Execute().ToArray()[0], 4);
        }
    }

    [Fact]
    public void Sparse_RejectsTeacherVocabularyThatDiffersFromTheStudent()
    {
        var strategy = new SparseTopKTailBucketDistillationStrategy<float>(topK: 2);
        var student = T2(2, 4, 1, 2, 3, 4, 5, 6, 7, 8);
        var teacher = T2(2, 3, 1, 2, 3, 4, 5, 6);
        Assert.Throws<ArgumentException>(() => strategy.ComputeLossTensor(student, teacher));
    }

    [Fact]
    public void Sparse_PublicEntryValidatesCallerTargetsAndTheirLayout()
    {
        var strategy = new SparseTopKTailBucketDistillationStrategy<float>(topK: 2);
        var student = T2(1, 3, 0f, 0f, 0f);
        // Class 0 twice: would give a negative KL if accepted.
        Assert.Throws<ArgumentException>(() => strategy.ComputeLossFromSparseTargetsTensor(
            student, T2(1, 2, 0.4f, 0.4f), new Tensor<int>(new[] { 0, 0 }, new[] { 1, 2 })));

        // Indices whose rows do not pair with the probabilities' rows.
        var student2 = T2(2, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        Assert.Throws<ArgumentException>(() => strategy.ComputeLossFromSparseTargetsTensor(
            student2, T2(2, 2, 0.4f, 0.3f, 0.5f, 0.2f), new Tensor<int>(new[] { 1, 2, 3, 4 }, new[] { 1, 4 })));

        Assert.True(IsFiniteSingle(strategy.ComputeLossFromSparseTargetsTensor(
            student2, T2(2, 2, 0.4f, 0.3f, 0.5f, 0.2f), new Tensor<int>(new[] { 1, 2, 3, 4 }, new[] { 2, 2 })).ToArray()[0]));
    }

    [Fact]
    public void Sparse_PerStepValidationTurnsCompiledPlansOff()
    {
        var strategy = new SparseTopKTailBucketDistillationStrategy<float>(topK: 2);
        Assert.True(strategy.SupportsCompiledTrainingPlan);
        strategy.ValidateSparseTargetsEachStep = true;
        Assert.False(strategy.SupportsCompiledTrainingPlan);
        Assert.True(strategy.SupportsTensorExecution);
    }

    [Fact]
    public void Sparse_HardOnlyGradientIgnoresAnUnusableTemperature()
    {
        var strategy = new SparseTopKTailBucketDistillationStrategy<float>(topK: 1, temperature: 1e-50, alpha: 1.0);
        var student = new Matrix<float>(1, 2);
        var teacher = new Matrix<float>(1, 2);
        teacher[0, 0] = 1f;
        var labels = new Matrix<float>(1, 2);
        labels[0, 1] = 1f;
        var grad = strategy.ComputeGradient(student, teacher, labels);
        Assert.Equal(0.5f, grad[0, 0], 5);
        Assert.Equal(-0.5f, grad[0, 1], 5);
    }
}
