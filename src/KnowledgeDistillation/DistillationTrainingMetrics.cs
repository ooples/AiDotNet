using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.KnowledgeDistillation;

/// <summary>
/// Collects the distillation loss components a training run's steps add to one accumulator tensor and turns them into
/// per-interval and per-epoch metrics.
/// </summary>
/// <remarks>
/// The steps add into <see cref="Accumulator"/> on the engine (on the device for a GPU engine); a read downloads its six
/// values, zeroes it, and folds them into double-precision host sums. Reading therefore synchronizes only once per
/// logging interval and per epoch, and the device sum never grows large enough to lose the small per-interval amounts.
/// </remarks>
/// <typeparam name="T">The numeric type of the student.</typeparam>
internal sealed class DistillationTrainingMetrics<T>
{
    /// <summary>Mean <c>T^2 * KL(teacher || student)</c> per row: the soft term at its usual scale.</summary>
    public const string SoftKlMetric = "kd_soft_kl";

    /// <summary>Mean hard-label cross-entropy per labeled row (reported only when rows carried labels).</summary>
    public const string HardCrossEntropyMetric = "kd_hard_ce";

    /// <summary>Mean teacher entropy (nats) per row at the distillation temperature.</summary>
    public const string TeacherEntropyMetric = "kd_teacher_entropy";

    /// <summary>Fraction of rows whose student arg-max agrees with the teacher's.</summary>
    public const string Top1AgreementMetric = "kd_top1_agreement";

    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _engine;
    private readonly double[] _epochSums = new double[DistillationComponentSlots.Count];
    private readonly double[] _intervalSums = new double[DistillationComponentSlots.Count];

    public DistillationTrainingMetrics(IEngine engine)
    {
        _engine = engine ?? throw new ArgumentNullException(nameof(engine));
        Accumulator = new Tensor<T>(new[] { DistillationComponentSlots.Count });
    }

    /// <summary>The tensor the training steps add their components into.</summary>
    public Tensor<T> Accumulator { get; }

    /// <summary>The metrics since the previous interval read.</summary>
    public Dictionary<string, T> TakeInterval()
    {
        Drain();
        return TakeAndClear(_intervalSums);
    }

    /// <summary>The metrics since the previous epoch read.</summary>
    public Dictionary<string, T> TakeEpoch()
    {
        Drain();
        Array.Clear(_intervalSums, 0, _intervalSums.Length);
        return TakeAndClear(_epochSums);
    }

    [AiDotNet.Attributes.ScalarKernel("Reads six accumulator values once per logging interval.")]
    private void Drain()
    {
        var values = Accumulator.ToArray();
        _engine.TensorFill(Accumulator, NumOps.Zero);
        for (int i = 0; i < DistillationComponentSlots.Count; i++)
        {
            double v = NumOps.ToDouble(values[i]);
            _epochSums[i] += v;
            _intervalSums[i] += v;
        }
    }

    [AiDotNet.Attributes.ScalarKernel("Turns six host sums into at most four metrics once per logging interval.")]
    private static Dictionary<string, T> TakeAndClear(double[] sums)
    {
        var metrics = new Dictionary<string, T>();
        double rows = sums[DistillationComponentSlots.Rows];
        if (rows > 0)
        {
            metrics[SoftKlMetric] = NumOps.FromDouble(sums[DistillationComponentSlots.SoftKlTemperatureScaled] / rows);
            metrics[TeacherEntropyMetric] = NumOps.FromDouble(sums[DistillationComponentSlots.TeacherEntropy] / rows);
            metrics[Top1AgreementMetric] = NumOps.FromDouble(sums[DistillationComponentSlots.Top1Agreement] / rows);
            double labeled = sums[DistillationComponentSlots.LabeledRows];
            if (labeled > 0)
                metrics[HardCrossEntropyMetric] = NumOps.FromDouble(sums[DistillationComponentSlots.HardCrossEntropy] / labeled);
        }
        Array.Clear(sums, 0, sums.Length);
        return metrics;
    }
}
