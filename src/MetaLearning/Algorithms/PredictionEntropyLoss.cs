using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.MetaLearning.Algorithms;

/// <summary>
/// A weighted sum of two entropies of a classifier's predictions: the mean entropy of each row's class
/// probabilities, H(Y|X), and the entropy of the probabilities averaged over the rows, H(Y).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// It never reads a target, so it can be minimized on unlabeled queries. Every step is an engine op, so a live tape
/// differentiates it.
/// </remarks>
internal sealed class PredictionEntropyLoss<T> : ILossFunction<T>
{
    // Below this a probability adds nothing to p log p. Half still represents it.
    private const double Tiny = 1e-7;
    private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();

    private readonly int _rows;
    private readonly bool _probabilities;
    private readonly double _conditionalWeight;
    private readonly double _marginalWeight;

    /// <param name="rows">The number of examples; the outputs hold one row of class scores for each.</param>
    /// <param name="probabilities">Whether the outputs are probabilities already rather than raw scores.</param>
    /// <param name="conditionalWeight">The weight of H(Y|X).</param>
    /// <param name="marginalWeight">The weight of H(Y).</param>
    internal PredictionEntropyLoss(int rows, bool probabilities, double conditionalWeight, double marginalWeight)
    {
        if (rows <= 0) throw new ArgumentOutOfRangeException(nameof(rows));
        _rows = rows;
        _probabilities = probabilities;
        _conditionalWeight = conditionalWeight;
        _marginalWeight = marginalWeight;
    }

    /// <inheritdoc/>
    /// <remarks>The target is not read.</remarks>
    public Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        if (predicted is null) throw new ArgumentNullException(nameof(predicted));
        if (predicted.Length == 0 || predicted.Length % _rows != 0)
        {
            throw new ArgumentException($"{predicted.Length} outputs do not divide evenly into {_rows} examples.", nameof(predicted));
        }

        var engine = AiDotNetEngine.Current;
        int columns = predicted.Length / _rows;
        var outputs = engine.Reshape(predicted, new[] { _rows, columns });
        var probabilities = _probabilities ? outputs : columns == 1 ? engine.Sigmoid(outputs) : engine.Softmax(outputs, axis: 1);

        // One column holds the probability of the second of two classes.
        var total = Entropies(probabilities);
        if (columns == 1)
        {
            total = engine.TensorAdd(total, Entropies(engine.TensorAddScalar(engine.TensorNegate(probabilities), Ops.One)));
        }

        return total;
    }

    /// <inheritdoc/>
    public T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        using var noGrad = new NoGradScope<T>();
        return ComputeTapeLoss(Tensor<T>.FromVector(predicted), Tensor<T>.FromVector(actual))[0];
    }

    /// <inheritdoc/>
    public (T Loss, Tensor<T> Gradient) CalculateLossAndGradientGpu(Tensor<T> predicted, Tensor<T> actual)
    {
        var (loss, gradient) = LossFunctionExtensions.ComputeLossAndGradient(this, predicted, actual);
        return (loss, gradient);
    }

    // What these class columns add to both entropies, weighted.
    private Tensor<T> Entropies(Tensor<T> probabilities)
    {
        var engine = AiDotNetEngine.Current;
        var marginal = engine.ReduceMean(probabilities, new[] { 0 }, keepDims: true);
        return engine.TensorAdd(
            SumOfPLogP(probabilities, -_conditionalWeight / _rows),
            SumOfPLogP(marginal, -_marginalWeight));
    }

    private static Tensor<T> SumOfPLogP(Tensor<T> p, double scale)
    {
        var engine = AiDotNetEngine.Current;
        var terms = engine.TensorMultiply(p, engine.TensorLog(engine.TensorClampMin(p, Ops.FromDouble(Tiny))));
        return engine.TensorMultiplyScalar(engine.Reshape(engine.ReduceSum(terms, null), new[] { 1 }), Ops.FromDouble(scale));
    }
}
