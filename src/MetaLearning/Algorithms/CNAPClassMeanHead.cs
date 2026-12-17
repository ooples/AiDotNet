using System;
using System.Linq;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.MetaLearning.Algorithms;

/// <summary>
/// The CNAPs classifier built from the support set's class means (Requeima et al. 2019, section 3.2): class
/// <c>c</c>'s weights are <c>2 mu_c</c>, twice the mean of its adapted support features, and its bias is
/// <c>-||mu_c||^2</c>, so the logits <c>2 f mu_c^T - ||mu_c||^2 = -||f - mu_c||^2 + ||f||^2</c> give the softmax over
/// negative squared distances to the class means (the linear form of the prototype classifier, Snell et al. 2017).
/// </summary>
internal sealed class CNAPClassMeanHead<T>
{
    private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();

    private CNAPClassMeanHead(Tensor<T> means, Tensor<T> bias)
    {
        Means = means;
        Bias = bias;
    }

    /// <summary>The class means, <c>[classes, width]</c>.</summary>
    internal Tensor<T> Means { get; }

    /// <summary>The biases <c>-||mu_c||^2</c>, <c>[1, classes]</c>.</summary>
    internal Tensor<T> Bias { get; }

    /// <summary>The number of classes (score columns).</summary>
    internal int Classes => Means.Shape[0];

    /// <summary>The feature width.</summary>
    internal int Width => Means.Shape[1];

    /// <summary>
    /// Builds the head from support features <c>[n, width]</c> and one-hot support labels <c>[n, classes]</c>. A class
    /// with no support example has a zero mean.
    /// </summary>
    internal static CNAPClassMeanHead<T> Build(Tensor<T> supportFeatures, Tensor<T> oneHot)
    {
        var engine = AiDotNetEngine.Current;
        using var noGrad = new NoGradScope<T>();
        using var heapOwned = TensorArena.Suspend();
        var membership = engine.TensorTranspose(oneHot);
        var counts = engine.TensorClampMin(engine.ReduceSum(membership, new[] { 1 }, keepDims: true), Ops.One);
        var means = engine.TensorDivide(engine.TensorMatMul(membership, supportFeatures), counts).Clone();
        var squaredNorms = engine.ReduceSum(engine.TensorMultiply(means, means), new[] { 1 }, keepDims: false);
        var bias = engine.Reshape(engine.TensorNegate(squaredNorms), new[] { 1, means.Shape[0] }).Clone();
        return new CNAPClassMeanHead<T>(means, bias);
    }

    /// <summary>Logits <c>2 features mu^T + b</c>, <c>[rows, classes]</c>; recorded on a live tape.</summary>
    internal Tensor<T> Logits(Tensor<T> features)
    {
        var engine = AiDotNetEngine.Current;
        int rows = features.Length / Width;
        var asRows = engine.Reshape(features, new[] { rows, Width });
        var weights = engine.TensorMultiplyScalar(engine.TensorTranspose(Means), Ops.FromDouble(2.0));
        return engine.TensorAdd(engine.TensorMatMul(asRows, weights), Bias);
    }

    /// <summary>Class probabilities <c>softmax(Logits)</c>, <c>[rows, classes]</c>.</summary>
    internal Tensor<T> Probabilities(Tensor<T> features) => AiDotNetEngine.Current.Softmax(Logits(features), axis: 1);

    /// <summary>
    /// The query probabilities of one episode, recorded on the tape from the features of the support rows then the query
    /// rows <c>[support + query, width]</c>: the class means are rebuilt from the support features rather than frozen,
    /// so a gradient reaches the encoder through both the means and the queries, as the query loss depends on both.
    /// </summary>
    internal static Tensor<T> EpisodeProbabilities(Tensor<T> features, Tensor<T> supportOneHot, int supportRows)
    {
        var engine = AiDotNetEngine.Current;
        int rows = features.Shape[0];
        var support = engine.TensorNarrow(features, 0, 0, supportRows);
        var query = engine.TensorNarrow(features, 0, supportRows, rows - supportRows);
        var membership = engine.TensorTranspose(supportOneHot);
        var counts = engine.TensorClampMin(engine.ReduceSum(membership, new[] { 1 }, keepDims: true), Ops.One);
        var means = engine.TensorDivide(engine.TensorMatMul(membership, support), counts);                    // [C, W]
        var squaredNorms = engine.Reshape(
            engine.ReduceSum(engine.TensorMultiply(means, means), new[] { 1 }, keepDims: false), new[] { 1, means.Shape[0] });
        var logits = engine.TensorSubtract(
            engine.TensorMultiplyScalar(engine.TensorMatMul(query, engine.TensorTranspose(means)), Ops.FromDouble(2.0)),
            squaredNorms);
        return engine.Softmax(logits, axis: 1);
    }

    /// <summary>
    /// Reads classification labels for <paramref name="rows"/> examples as one-hot rows: either one-hot rows already
    /// (0/1 entries, one 1 per row), or one non-negative whole class index per example.
    /// </summary>
    /// <param name="labels">The labels.</param>
    /// <param name="rows">The number of examples.</param>
    /// <param name="classes">The number of columns for index labels; null takes the largest index plus one.</param>
    /// <param name="oneHot">The one-hot labels, <c>[rows, classes]</c>.</param>
    /// <returns>False when the labels are not classification labels (regression targets, for example).</returns>
    internal static bool TryOneHot(object? labels, int rows, int? classes, out Tensor<T> oneHot)
    {
        oneHot = new Tensor<T>(new[] { 0, 0 });
        if (rows <= 0 || labels is not (Tensor<T> or Matrix<T> or Vector<T>)) return false;
        var engine = AiDotNetEngine.Current;
        var table = ClassifierOutputs<T>.AsRows(labels);
        // One-hot rows flattened into a single column (the vector form a finite-difference fallback passes).
        if (classes is int known && known >= 2 && table.Shape[1] == 1 && table.Length == rows * known)
            table = engine.Reshape(table, new[] { rows, known });
        var wide = table.Cast<double>();

        if (table.Shape[0] == rows && table.Shape[1] >= 2)
        {
            var binary = engine.TensorAdd(engine.TensorEquals(wide, 0.0), engine.TensorEquals(wide, 1.0));
            var rowSums = engine.ReduceSum(wide, new[] { 1 }, keepDims: false);
            if (engine.TensorMinValue(binary) < 1.0 || engine.TensorMinValue(engine.TensorEquals(rowSums, 1.0)) < 1.0) return false;
            if (classes is int width && width != table.Shape[1]) return false;
            oneHot = table;
            return true;
        }

        if (table.Length != rows) return false;
        var flat = engine.Reshape(wide, new[] { rows });
        var whole = engine.TensorEquals(engine.TensorRound(flat), flat);
        if (engine.TensorMinValue(whole) < 1.0 || engine.TensorMinValue(flat) < 0.0) return false;
        int depth = classes ?? (int)engine.TensorMaxValue(flat) + 1;
        if (engine.TensorMaxValue(flat) >= depth) return false;
        oneHot = engine.TensorOneHot<T>(flat.Cast<int>(), depth);
        return true;
    }
}

/// <summary>
/// The configured loss of the class-mean head's probabilities against the one-hot labels, as a loss on the
/// encoder's features, so the base model is trained through the head. The class means are fixed for one episode.
/// </summary>
internal sealed class CNAPClassMeanHeadLoss<T> : ILossFunction<T>
{
    private readonly CNAPClassMeanHead<T> _head;
    private readonly ILossFunction<T> _inner;

    internal CNAPClassMeanHeadLoss(CNAPClassMeanHead<T> head, ILossFunction<T> inner)
    {
        _head = head ?? throw new ArgumentNullException(nameof(head));
        _inner = inner ?? throw new ArgumentNullException(nameof(inner));
    }

    /// <summary>The loss of features <c>[rows, width]</c> against labels for those rows.</summary>
    internal T Value(Tensor<T> features, object? labels)
    {
        using var noGrad = new NoGradScope<T>();
        return AiDotNetEngine.Current.TensorSum(Loss(features, labels));
    }

    public T CalculateLoss(Vector<T> predicted, Vector<T> actual) => Value(Tensor<T>.FromVector(predicted), actual);

    public Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target) => Loss(predicted, target);

    public (T Loss, Tensor<T> Gradient) CalculateLossAndGradientGpu(Tensor<T> predicted, Tensor<T> actual)
    {
        var leaf = predicted.Clone();
        using var tape = new GradientTape<T>();
        var loss = Loss(leaf, actual);
        var gradients = tape.ComputeGradients(loss, new[] { leaf });
        var gradient = gradients.TryGetValue(leaf, out var g) ? g : new Tensor<T>(predicted.Shape.ToArray());
        return (AiDotNetEngine.Current.TensorSum(loss), gradient);
    }

    private Tensor<T> Loss(Tensor<T> features, object? labels)
    {
        int rows = features.Length / _head.Width;
        if (!CNAPClassMeanHead<T>.TryOneHot(labels, rows, _head.Classes, out var oneHot))
            throw new ArgumentException(
                $"The labels are not class labels for {rows} examples over the support set's {_head.Classes} classes.",
                nameof(labels));
        return _inner.ComputeTapeLoss(_head.Probabilities(features), oneHot);
    }
}

/// <summary>
/// The model CNAP adapts to a classification task: the fast-weight-adapted network followed by the class-mean head.
/// <see cref="Predict"/> returns class probabilities <c>[rows, classes]</c> for Tensor and Matrix outputs, and the most
/// probable class of each example for a Vector output.
/// </summary>
internal sealed class CNAPAdaptedModel<T, TInput, TOutput> : IModel<TInput, TOutput, ModelMetadata<T>>
{
    private readonly IFullModel<T, TInput, TOutput> _encoder;
    private readonly CNAPClassMeanHead<T> _head;

    internal CNAPAdaptedModel(IFullModel<T, TInput, TOutput> encoder, CNAPClassMeanHead<T> head)
    {
        _encoder = encoder ?? throw new ArgumentNullException(nameof(encoder));
        _head = head ?? throw new ArgumentNullException(nameof(head));
    }

    /// <summary>The model metadata.</summary>
    public ModelMetadata<T> Metadata { get; } = new ModelMetadata<T>();

    /// <inheritdoc/>
    public TOutput Predict(TInput input)
    {
        using var noGrad = new NoGradScope<T>();
        var engine = AiDotNetEngine.Current;
        var probabilities = _head.Probabilities(ClassifierOutputs<T>.AsRows(_encoder.Predict(input)));
        if (typeof(TOutput) == typeof(Vector<T>))
            return (TOutput)(object)engine.TensorArgMax(probabilities, 1).Cast<T>().ToVector();
        return ClassifierOutputs<T>.ToOutput<TOutput>(probabilities);
    }

    /// <inheritdoc/>
    public void Train(TInput input, TOutput expectedOutput)
        => throw new NotSupportedException("An adapted CNAP model is fixed; adapt again to a new support set instead.");

    /// <inheritdoc/>
    public ModelMetadata<T> GetModelMetadata() => Metadata;
}
