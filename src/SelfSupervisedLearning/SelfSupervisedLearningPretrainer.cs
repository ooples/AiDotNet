using AiDotNet.Helpers;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>Runs the pretraining the builder was configured with and measures what the encoder learned.</summary>
internal static class SelfSupervisedLearningPretrainer
{
    /// <summary>Pretrains the method's encoder.</summary>
    /// <param name="method">The method.</param>
    /// <param name="data">The samples, in the shape the encoder takes.</param>
    /// <param name="targets">One target per sample, or null. They only measure the encoder.</param>
    /// <param name="config">The settings.</param>
    /// <param name="collapseThreshold">Spread of the encoder's output below which it counts as collapsed.</param>
    public static SelfSupervisedLearningPretrainingResult<T> Run<T>(
        ISelfSupervisedLearningMethod<T> method, Tensor<T> data, Vector<T>? targets, SelfSupervisedLearningConfig<T> config,
        double collapseThreshold = 1e-3)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var session = new SelfSupervisedLearningSession<T>(method, config);
        var trained = session.Train(data, EvaluationData(data, targets, config));
        var features = SampleRows.Encode(method.Encode, data);
        double spread = features.Shape[0] < 2 || features.Shape[1] == 0 ? 0 : FeatureStdDev(features);
        var losses = session.GetHistory().LossHistory.Select(numOps.ToDouble).ToList();
        return new SelfSupervisedLearningPretrainingResult<T>
        {
            MethodName = method.Name,
            EpochsRun = trained.EpochsTrained,
            StepsRun = session.GlobalStep,
            FinalLoss = losses.Count > 0 ? losses[^1] : 0,
            EpochLosses = losses,
            CollapseDetected = spread < collapseThreshold,
            RepresentationStdDev = spread,
            LinearProbeR2 = targets is null ? null : RidgeR2(features, targets.AsTensor().Reshape(targets.Length, 1)),
            KNNAccuracy = trained.KNNAccuracy,
            LinearAccuracy = trained.LinearEvaluation?.FinalValidAccuracy,
        };
    }

    // Targets that are classes: whole numbers from 0, each used by several samples. Every fifth sample is held out.
    private static SelfSupervisedLearningEvaluationData<T>? EvaluationData<T>(
        Tensor<T> data, Vector<T>? targets, SelfSupervisedLearningConfig<T> config)
    {
        if (targets is null || targets.Length < 10 || !(config.EnableKNNEvaluation || config.EnableLinearEvaluation)) return null;
        var numOps = MathHelper.GetNumericOperations<T>();
        var values = targets.Select(numOps.ToDouble).ToArray();
        if (values.Any(value => value < 0 || value > int.MaxValue || value != Math.Floor(value))) return null;
        var labels = values.Select(value => (int)value).ToArray();
        if (labels.Max() + 1 > labels.Length / 2 || labels.Distinct().Count() < 2) return null;
        var held = Enumerable.Range(0, labels.Length).Where(sample => sample % 5 == 4).ToArray();
        var kept = Enumerable.Range(0, labels.Length).Where(sample => sample % 5 != 4).ToArray();
        return new SelfSupervisedLearningEvaluationData<T>(
            SampleRows.Take(data, kept), kept.Select(sample => labels[sample]).ToArray(),
            SampleRows.Take(data, held), held.Select(sample => labels[sample]).ToArray());
    }

    /// <summary>
    /// Mean over features of the unbiased per-feature standard deviation of a [rows, k] matrix, computed in
    /// double as master did: in Half the squared deviations overflow past 65504.
    /// </summary>
    internal static double FeatureStdDev<T>(Tensor<T> matrix)
    {
        int rows = matrix.Shape[0];
        var engine = AiDotNetEngine.Current;
        var values = matrix.Cast<double>();
        var centered = engine.TensorSubtract(values, engine.ReduceMean(values, new[] { 0 }, keepDims: true));
        var variance = engine.TensorDivideScalar(
            engine.ReduceSum(engine.TensorMultiply(centered, centered), new[] { 0 }, keepDims: false), (double)(rows - 1));

        return engine.TensorMean(engine.TensorSqrt(variance));
    }

    /// <summary>
    /// R² of a ridge fit (λ = 1e-3, with a bias column) of the first n targets on [n, k] features. Fitted
    /// in double as master did: in Half the normal equations FᵀF overflow past 65504.
    /// </summary>
    internal static double RidgeR2<T>(Tensor<T> features, Tensor<T> targets)
    {
        int n = features.Shape[0];
        int k = features.Shape[1];
        var engine = AiDotNetEngine.Current;

        // Design matrix with a bias column: F[n, k+1].
        int p = k + 1;
        var ones = engine.TensorAddScalar(new Tensor<double>(new[] { n, 1 }), 1.0);
        var f = engine.TensorConcatenate(new[] { features.Cast<double>(), ones }, 1);
        var y = engine.TensorSlice(targets.Cast<double>(), new[] { 0, 0 }, new[] { n, 1 });

        // Ridge normal equations: (FᵀF + λI) w = Fᵀy, solved by LU with partial pivoting.
        const double lambda = 1e-3;
        var fT = engine.TensorTranspose(f);
        var ata = engine.TensorAdd(
            engine.TensorMatMul(fT, f), engine.TensorMultiplyScalar(engine.TensorEye<double>(p), lambda));
        var aty = engine.TensorMatMul(fT, y);

        var (w, info) = LinalgDispatch<double>.SolveEx(ata, aty);
        if (engine.TensorCountNonzero(info) != 0)
        {
            return 0.0;
        }

        double meanY = engine.TensorMean(y);
        var residual = engine.TensorSubtract(y, engine.TensorMatMul(f, w));
        var deviation = engine.TensorAddScalar(y, -meanY);
        double ssRes = engine.TensorSum(engine.TensorMultiply(residual, residual));
        double ssTot = engine.TensorSum(engine.TensorMultiply(deviation, deviation));

        return ssTot > 0 ? 1.0 - (ssRes / ssTot) : 0.0;
    }
}
