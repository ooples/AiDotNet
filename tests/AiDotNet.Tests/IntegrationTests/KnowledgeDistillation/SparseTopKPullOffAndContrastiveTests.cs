using AiDotNet.KnowledgeDistillation.Strategies;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.KnowledgeDistillation;

/// <summary>
/// Pull-off-safe gating and contrastive skew-KL on the sparse top-K strategy: the gate scales only each row's own
/// teacher term, the hard cross-entropy is never gated, every label layout gates the same way, and the matrix gradient
/// differentiates exactly the adjusted objective.
/// </summary>
public class SparseTopKPullOffAndContrastiveTests
{
    private const int Cols = 5;

    private static readonly float[] Student =
    {
        3.0f, 0.1f, -0.2f, -0.5f, 0.4f,   // confident in class 0 (the gold class)
        0.2f, 0.3f, 0.1f, -0.3f, 0.0f,    // unsure; gold class 3 has low probability
        -1.0f, 2.0f, 0.5f, 0.0f, -0.4f,   // confident in class 1 (the gold class)
    };

    private static readonly float[] Teacher =
    {
        2.0f, 1.5f, 0.0f, -0.5f, 0.3f,
        0.5f, 2.0f, 0.3f, -0.1f, 0.2f,
        0.1f, 1.0f, 0.9f, -0.2f, 0.0f,
    };

    private static readonly int[] Gold = { 0, 3, 1 };

    private static Tensor<float> T2(float[] data) => new(new[] { data.Length / Cols, Cols }, new Vector<float>(data));

    private static SparseTopKTailBucketDistillationStrategy<float> Strategy(double alpha, bool gate, bool contrast = false)
        => new(topK: 3, temperature: 2.0, alpha: alpha)
        {
            UsePullOffSafeGating = gate,
            PullOffConfidenceThreshold = 0.5,
            UseContrastiveSkewKL = contrast,
            ContrastiveSkewAlpha = 0.1,
            ContrastivePenaltyBeta = 0.25,
        };

    private static float Loss(SparseTopKTailBucketDistillationStrategy<float> s, float[] student, float[] teacher, int[]? gold)
        => s.ComputeLossTensor(T2(student), T2(teacher),
            trueLabelIndices: gold is null ? null : new Tensor<int>(new[] { gold.Length }, new Vector<int>(gold))).GetFlat(0);

    private static float[] Row(float[] data, int r) => data.Skip(r * Cols).Take(Cols).ToArray();

    private static double Softmax(float[] row, int c) => Math.Exp(row[c]) / row.Sum(v => Math.Exp(v));

    // The gate the strategy documents: 1 up to the threshold, falling linearly to 0.1 at full confidence.
    private static double Gate(double gold) => Math.Min(1.0, Math.Max(0.1, 1.0 - 0.9 * Math.Max(0.0, gold - 0.5) / 0.5));

    [Fact]
    public void EachRowsTeacherTerm_IsScaledByThatRowsOwnGate()
    {
        // Alpha 0: the gated objective is mean_r(g_r s_r); s_r is the ungated soft loss of row r alone.
        double expected = 0;
        for (int r = 0; r < 3; r++)
        {
            double soft = Loss(Strategy(0.0, gate: false), Row(Student, r), Row(Teacher, r), gold: null);
            expected += Gate(Softmax(Row(Student, r), Gold[r])) * soft;
        }
        expected /= 3;

        Assert.Equal(expected, Loss(Strategy(0.0, gate: true), Student, Teacher, Gold), 5);
        // Rows 0 and 2 are confident, so the gated loss is clearly below the ungated one.
        Assert.True(Loss(Strategy(0.0, gate: true), Student, Teacher, Gold) < 0.9 * Loss(Strategy(0.0, gate: false), Student, Teacher, Gold));
    }

    [Fact]
    public void TheHardCrossEntropy_IsNeverGated()
    {
        // Alpha * hard + (1 - Alpha) * gated soft, with the hard term exactly the strategy's own hard loss (Alpha = 1).
        const double alpha = 0.4;
        double hard = Loss(Strategy(1.0, gate: true), Student, Teacher, Gold);
        double gatedSoft = Loss(Strategy(0.0, gate: true), Student, Teacher, Gold);
        Assert.Equal(alpha * hard + (1 - alpha) * gatedSoft, Loss(Strategy(alpha, gate: true), Student, Teacher, Gold), 5);
        // Alpha = 1 is the hard objective whatever the gate says.
        Assert.Equal(Loss(Strategy(1.0, gate: false), Student, Teacher, Gold), hard, 6);
    }

    [Fact]
    public void ClassIndexOneHotAndPerRowFloatLabels_GateTheSame()
    {
        var s = Strategy(0.3, gate: true);
        float byIndex = Loss(s, Student, Teacher, Gold);

        var oneHot = new float[Gold.Length * Cols];
        for (int r = 0; r < Gold.Length; r++) oneHot[r * Cols + Gold[r]] = 1f;
        float byOneHot = s.ComputeLossTensor(T2(Student), T2(Teacher), trueLabelsBatch: T2(oneHot)).GetFlat(0);

        var perRow = new Tensor<float>(new[] { Gold.Length }, new Vector<float>(Gold.Select(g => (float)g).ToArray()));
        float byFloatIndex = s.ComputeLossTensor(T2(Student), T2(Teacher), trueLabelsBatch: perRow).GetFlat(0);

        Assert.Equal(byIndex, byOneHot, 5);
        Assert.Equal(byIndex, byFloatIndex, 5);
    }

    [Fact]
    public void TheGate_ReadsEachBatchsOwnLabels()
    {
        // The same label tensor rewritten in place (as a compiled step's label leaf is each batch): the gate follows it.
        var s = Strategy(0.0, gate: true);
        var labels = new Tensor<int>(new[] { 3 }, new Vector<int>(new[] { 0, 3, 1 }));
        float confidentGold = s.ComputeLossTensor(T2(Student), T2(Teacher), trueLabelIndices: labels).GetFlat(0);
        labels.CopyFromArray(new[] { 4, 3, 4 });
        float unsureGold = s.ComputeLossTensor(T2(Student), T2(Teacher), trueLabelIndices: labels).GetFlat(0);
        Assert.Equal(Loss(Strategy(0.0, gate: false), Student, Teacher, null), unsureGold, 5);
        Assert.True(confidentGold < unsureGold);
    }

    [Theory]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void TheMatrixGradient_DifferentiatesTheAdjustedObjective(bool gate, bool contrast)
    {
        var oneHot = new Matrix<double>(3, Cols);
        for (int r = 0; r < 3; r++) oneHot[r, Gold[r]] = 1.0;
        var ds = new SparseTopKTailBucketDistillationStrategy<double>(topK: 3, temperature: 2.0, alpha: 0.4)
        {
            UsePullOffSafeGating = gate,
            PullOffConfidenceThreshold = 0.5,
            UseContrastiveSkewKL = contrast,
            ContrastiveSkewAlpha = 0.1,
            ContrastivePenaltyBeta = 0.25,
        };
        var student = new Matrix<double>(3, Cols);
        var teacher = new Matrix<double>(3, Cols);
        for (int i = 0; i < Student.Length; i++)
        {
            student[i / Cols, i % Cols] = Student[i];
            teacher[i / Cols, i % Cols] = Teacher[i];
        }

        var gradient = ds.ComputeGradient(student, teacher, oneHot);
        const double h = 1e-6;
        if (!gate)
        {
            // Without the gate the objective is smooth, so central differences must match the analytic gradient.
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < Cols; c++)
                {
                    var plus = student.Clone(); plus[r, c] += h;
                    var minus = student.Clone(); minus[r, c] -= h;
                    double numeric = (ds.ComputeLoss(plus, teacher, oneHot) - ds.ComputeLoss(minus, teacher, oneHot)) / (2 * h);
                    Assert.True(Math.Abs(numeric - gradient[r, c]) < 1e-6, $"[{r},{c}]: analytic {gradient[r, c]}, numeric {numeric}");
                }
        }

        if (gate)
        {
            // With the gate held at its value, the gradient is Alpha * dHard + (1 - Alpha) * g_r * dSoft_r (+ penalty).
            var ungated = new SparseTopKTailBucketDistillationStrategy<double>(topK: 3, temperature: 2.0, alpha: 0.4)
            {
                UseContrastiveSkewKL = contrast,
                ContrastiveSkewAlpha = 0.1,
                ContrastivePenaltyBeta = 0.25,
            };
            var hardOnly = new SparseTopKTailBucketDistillationStrategy<double>(topK: 3, temperature: 2.0, alpha: 1.0);
            var softOnly = new SparseTopKTailBucketDistillationStrategy<double>(topK: 3, temperature: 2.0, alpha: 0.0);
            var dHard = hardOnly.ComputeGradient(student, teacher, oneHot);
            var dSoft = softOnly.ComputeGradient(student, teacher);
            var dFull = ungated.ComputeGradient(student, teacher, oneHot);
            for (int r = 0; r < 3; r++)
            {
                var row = new double[Cols];
                for (int c = 0; c < Cols; c++) row[c] = student[r, c];
                double g = Gate(Math.Exp(row[Gold[r]]) / row.Sum(Math.Exp));
                for (int c = 0; c < Cols; c++)
                {
                    // dFull - (0.4 dHard + 0.6 dSoft) is the contrastive penalty's gradient (0 without it).
                    double penalty = dFull[r, c] - (0.4 * dHard[r, c] + 0.6 * dSoft[r, c]);
                    double expected = 0.4 * dHard[r, c] + 0.6 * g * dSoft[r, c] + penalty;
                    Assert.True(Math.Abs(expected - gradient[r, c]) < 1e-9, $"[{r},{c}]: {gradient[r, c]} vs {expected}");
                }
            }
        }
    }
}
