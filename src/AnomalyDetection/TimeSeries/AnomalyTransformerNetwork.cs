using AiDotNet.ActivationFunctions;
using AiDotNet.AnomalyDetection.NeuralNetwork;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.TimeSeries;

/// <summary>The sizes of an <see cref="AnomalyTransformerNetwork{T}"/> and the parts in which the published versions differ.</summary>
/// <param name="Columns">Columns of the series.</param>
/// <param name="Window">Time points in a window.</param>
/// <param name="ModelDim">Width of the hidden states.</param>
/// <param name="Heads">Attention heads.</param>
/// <param name="Layers">Attention layers.</param>
/// <param name="FeedForwardDim">Width between the two feed-forward maps.</param>
/// <param name="DropoutRate">Share of values dropped in training.</param>
/// <param name="AsPyOD">
/// PyOD's network instead of the authors': one prior width per head, learned positions, zeros around a window instead of its
/// other end, no normalization after the last layer, and no dropout of the embedding and the attention.
/// </param>
internal sealed record AnomalyTransformerShape(
    int Columns, int Window, int ModelDim, int Heads, int Layers, int FeedForwardDim, double DropoutRate, bool AsPyOD)
{
    /// <summary>What both programs add inside the logarithms of the discrepancy.</summary>
    internal double LogEpsilon => AsPyOD ? 1e-8 : 1e-4;
}

/// <summary>
/// The network of the Anomaly Transformer: a reconstructing transformer whose layers also give the association discrepancy.
/// </summary>
/// <remarks>
/// <para>
/// Rows of all windows are stacked: a batch of B windows of N time points is [B N, width], and the attention of B windows and H
/// heads is [B H, N, N].
/// </para>
/// <para>
/// The prior association of time point i is a normal density of the distance to every time point j, divided by its sum over j.
/// The factor in front of the density cancels, so it is the softmax of -(i - j)^2 / (2 width^2).
/// </para>
/// </remarks>
internal sealed class AnomalyTransformerNetwork<T>
{
    private const double NormalizationEpsilon = 1e-5;
    private const double SmallestPyODWidth = 1e-4;

    // Positions of the weights inside a layer
    private const int Query = 0, Key = 2, Value = 4, Output = 6, FirstNorm = 8, Expand = 10, Contract = 12, SecondNorm = 14, Width = 16;

    private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();
    private static readonly ExactGELUActivation<T> Gelu = new();
    private static readonly int[] Rows = { 0 };
    private static readonly int[] Columns = { 1 };

    private readonly AnomalyTransformerShape _shape;
    private readonly Tensor<T>[] _parameters;
    private readonly Tensor<T>?[] _gradients;
    private readonly Tensor<T>?[] _firstMoments;
    private readonly Tensor<T>?[] _secondMoments;
    private readonly int[] _steps;

    private AnomalyTransformerNetwork(AnomalyTransformerShape shape, Tensor<T>[] parameters)
    {
        _shape = shape;
        _parameters = parameters;
        _gradients = new Tensor<T>?[parameters.Length];
        _firstMoments = new Tensor<T>?[parameters.Length];
        _secondMoments = new Tensor<T>?[parameters.Length];
        _steps = new int[parameters.Length];
    }

    private static IEngine Engine => AiDotNetEngine.Current;

    // The embedding's weights, and PyOD's biases and learned positions
    private int FirstLayer => _shape.AsPyOD ? 3 : 1;

    private int LayerSize => _shape.AsPyOD ? 17 : 18;

    // The normalization after the last layer if there is one, then the projection to the columns
    private int Last => FirstLayer + _shape.Layers * LayerSize;

    /// <summary>All weights, in the order of <see cref="Shapes"/>.</summary>
    internal Vector<T> Parameters
        => Engine.TensorConcatenate(_parameters.Select(p => Engine.Reshape(p, new[] { p.Length })).ToArray(), 0).ToVector();

    /// <summary>The number of weights.</summary>
    internal static int ParameterCount(AnomalyTransformerShape shape) => Shapes(shape).Sum(s => s.Aggregate(1, (a, b) => a * b));

    /// <summary>
    /// The sizes of the weights in the order they are saved. A map from m to n values is [m, n]; the embedding's inputs are the
    /// columns of the previous, the same and the next time point.
    /// </summary>
    internal static IEnumerable<int[]> Shapes(AnomalyTransformerShape shape)
    {
        int d = shape.ModelDim;
        yield return new[] { 3 * shape.Columns, d };
        if (shape.AsPyOD)
        {
            yield return new[] { d };
            yield return new[] { shape.Window, d };
        }

        for (int layer = 0; layer < shape.Layers; layer++)
        {
            for (int map = 0; map < 4; map++)
            {
                yield return new[] { d, d };
                yield return new[] { d };
            }

            yield return new[] { d };
            yield return new[] { d };
            yield return new[] { d, shape.FeedForwardDim };
            yield return new[] { shape.FeedForwardDim };
            yield return new[] { shape.FeedForwardDim, d };
            yield return new[] { d };
            yield return new[] { d };
            yield return new[] { d };
            if (!shape.AsPyOD) yield return new[] { d, shape.Heads };
            yield return new[] { shape.Heads };
        }

        if (!shape.AsPyOD)
        {
            yield return new[] { d };
            yield return new[] { d };
        }

        yield return new[] { d, shape.Columns };
        yield return new[] { shape.Columns };
    }

    /// <summary>A network with the random starting weights of the program it follows.</summary>
    internal static AnomalyTransformerNetwork<T> Create(AnomalyTransformerShape shape, Random random)
    {
        var network = new AnomalyTransformerNetwork<T>(shape, Shapes(shape).Select(s => Tensor<T>.CreateZeros(s)).ToArray());
        var parameters = network._parameters;
        void Fill(int index, Func<double> next)
        {
            var values = new double[parameters[index].Length];
            for (int i = 0; i < values.Length; i++) values[i] = next();
            parameters[index] = AnomalyTensorOps.FromDoubles<T>(values, parameters[index].Shape.ToArray());
        }

        // PyTorch's start of a linear map and of a convolution: uniform within 1 / sqrt(inputs), biases included
        void Linear(int index)
        {
            double bound = 1.0 / Math.Sqrt(parameters[index].Shape[0]);
            Fill(index, () => bound * (2.0 * random.NextDouble() - 1.0));
            Fill(index + 1, () => bound * (2.0 * random.NextDouble() - 1.0));
        }

        void One(int index) => parameters[index] = Tensor<T>.CreateOnes(new[] { parameters[index].Length });

        if (shape.AsPyOD)
        {
            Linear(0);
            Fill(2, () => 0.02 * random.NextGaussian());
        }
        else
        {
            // Kaiming's normal start with PyTorch's gain of a leaky ReLU of slope 0.01
            double deviation = Math.Sqrt(2.0 / (1.0 + 0.01 * 0.01) / parameters[0].Shape[0]);
            Fill(0, () => deviation * random.NextGaussian());
        }

        for (int layer = 0; layer < shape.Layers; layer++)
        {
            int at = network.FirstLayer + layer * network.LayerSize;
            foreach (int map in new[] { Query, Key, Value, Output, Expand, Contract }) Linear(at + map);
            One(at + FirstNorm);
            One(at + SecondNorm);
            if (shape.AsPyOD) One(at + Width);
            else Linear(at + Width);
        }

        if (!shape.AsPyOD) One(network.Last);
        Linear(parameters.Length - 2);
        return network;
    }

    /// <summary>The network whose <see cref="Parameters"/> were saved.</summary>
    internal static AnomalyTransformerNetwork<T> Restore(AnomalyTransformerShape shape, Vector<T> parameters)
    {
        if (parameters.Length != ParameterCount(shape))
        {
            throw new InvalidOperationException("The saved weights do not fit the sizes of this detector.");
        }

        int next = 0;
        var pieces = new List<Tensor<T>>();
        foreach (int[] sizes in Shapes(shape))
        {
            int length = sizes.Aggregate(1, (a, b) => a * b);
            pieces.Add(Engine.Reshape(parameters.GetSubVector(next, length).AsTensor(), sizes));
            next += length;
        }

        return new AnomalyTransformerNetwork<T>(shape, pieces.ToArray());
    }

    /// <summary>What a pass keeps for its result and for <see cref="Backward"/>.</summary>
    internal sealed class Pass
    {
        internal Pass(int windows, int length, int layers)
        {
            Windows = windows;
            Length = length;
            Layers = new LayerPass[layers];
        }

        internal int Windows { get; }

        internal int Length { get; }

        internal LayerPass[] Layers { get; }

        /// <summary>The reconstructed rows.</summary>
        internal Tensor<T> Reconstruction { get; set; } = Tensor<T>.Empty();

        internal Tensor<T> Embedded { get; set; } = Tensor<T>.Empty();

        internal Tensor<T>? EmbeddingMask { get; set; }

        internal Normalized? LastNorm { get; set; }

        internal Tensor<T> BeforeProjection { get; set; } = Tensor<T>.Empty();
    }

    /// <summary>What one layer keeps.</summary>
    internal sealed class LayerPass
    {
        internal LayerPass(Tensor<T> input) => Input = input;

        internal Tensor<T> Input { get; }

        internal Tensor<T> Queries { get; set; } = Tensor<T>.Empty();

        internal Tensor<T> Keys { get; set; } = Tensor<T>.Empty();

        internal Tensor<T> Values { get; set; } = Tensor<T>.Empty();

        // The softmax, and what is left of it after dropout: the series association
        internal Tensor<T> Attention { get; set; } = Tensor<T>.Empty();

        internal Tensor<T> Series { get; set; } = Tensor<T>.Empty();

        internal Tensor<T> Prior { get; set; } = Tensor<T>.Empty();

        // log(prior + e) - log(series + e)
        internal Tensor<T> LogRatio { get; set; } = Tensor<T>.Empty();

        internal double[] Widths { get; set; } = Array.Empty<double>();

        internal Tensor<T> Heads { get; set; } = Tensor<T>.Empty();

        internal Normalized FirstNorm { get; set; } = Normalized.None;

        internal Tensor<T> BeforeActivation { get; set; } = Tensor<T>.Empty();

        internal Tensor<T> Expanded { get; set; } = Tensor<T>.Empty();

        internal Normalized SecondNorm { get; set; } = Normalized.None;

        // Dropout of the attention, its output, the activation and the feed-forward output
        internal Tensor<T>?[] Masks { get; } = new Tensor<T>?[4];
    }

    /// <summary>A layer normalization: its output, the standardized rows and their deviations.</summary>
    internal sealed record Normalized(Tensor<T> Output, Tensor<T> Standardized, Tensor<T> Deviation)
    {
        internal static Normalized None { get; } = new(Tensor<T>.Empty(), Tensor<T>.Empty(), Tensor<T>.Empty());
    }

    /// <summary>Sends windows through the network.</summary>
    /// <param name="input">For every time point of every window its own columns after the previous and before the next point's.</param>
    /// <param name="windows">The number of windows.</param>
    /// <param name="random">The source of dropout in training, or null.</param>
    internal Pass Forward(Tensor<T> input, int windows, Random? random = null)
    {
        int rows = input.Shape[0];
        int length = rows / windows;
        int d = _shape.ModelDim;
        var pass = new Pass(windows, length, _shape.Layers) { Embedded = input };
        Tensor<T>? Mask(int height, int width) => random is null || _shape.DropoutRate == 0.0
            ? null : DenseNetwork<T>.DropoutMask(height, width, _shape.DropoutRate, random);

        var hidden = Engine.TensorMatMul(input, _parameters[0]);
        if (_shape.AsPyOD) hidden = Engine.TensorAdd(hidden, AnomalyTensorOps.BroadcastRow(_parameters[1], rows));
        hidden = Engine.TensorAdd(hidden, Positions(windows, length));
        if (!_shape.AsPyOD)
        {
            pass.EmbeddingMask = Mask(rows, d);
            hidden = Drop(hidden, pass.EmbeddingMask);
        }

        for (int i = 0; i < _shape.Layers; i++)
        {
            int at = FirstLayer + i * LayerSize;
            var layer = new LayerPass(hidden);
            pass.Layers[i] = layer;
            Attend(layer, at, windows, length);
            if (!_shape.AsPyOD && Mask(windows * _shape.Heads * length, length) is { } mask)
            {
                layer.Masks[0] = Engine.Reshape(mask, new[] { windows * _shape.Heads, length, length });
            }

            layer.Series = Drop(layer.Attention, layer.Masks[0]);
            Compare(layer);
            layer.Heads = Merge(Engine.TensorBatchMatMul(layer.Series, layer.Values), windows, length);
            layer.Masks[1] = Mask(rows, d);
            layer.FirstNorm = Normalize(Engine.TensorAdd(hidden, Drop(Linear(layer.Heads, at + Output), layer.Masks[1])), at + FirstNorm);

            var first = layer.FirstNorm.Output;
            layer.BeforeActivation = Linear(first, at + Expand);
            layer.Masks[2] = Mask(rows, _shape.FeedForwardDim);
            layer.Expanded = Drop(Gelu.Activate(layer.BeforeActivation), layer.Masks[2]);
            layer.Masks[3] = Mask(rows, d);
            layer.SecondNorm = Normalize(Engine.TensorAdd(first, Drop(Linear(layer.Expanded, at + Contract), layer.Masks[3])), at + SecondNorm);
            hidden = layer.SecondNorm.Output;
        }

        if (!_shape.AsPyOD)
        {
            pass.LastNorm = Normalize(hidden, Last);
            hidden = pass.LastNorm.Output;
        }

        pass.BeforeProjection = hidden;
        pass.Reconstruction = Linear(hidden, _parameters.Length - 2);
        return pass;
    }

    /// <summary>
    /// For every time point the sum over the layers of KL(prior, series) + KL(series, prior), averaged over the heads.
    /// </summary>
    internal Tensor<T> Discrepancy(Pass pass)
    {
        var total = Tensor<T>.CreateZeros(new[] { pass.Windows * pass.Length });
        foreach (var layer in pass.Layers)
        {
            // P log(P / S) + S log(S / P) = (P - S) log(P / S)
            var perHead = Engine.ReduceSum(
                Engine.TensorMultiply(Engine.TensorSubtract(layer.Prior, layer.Series), layer.LogRatio), new[] { 2 }, false);
            var mean = Engine.ReduceMean(Engine.Reshape(perHead, new[] { pass.Windows, _shape.Heads, pass.Length }), Columns, false);
            total = Engine.TensorAdd(total, Engine.Reshape(mean, new[] { total.Length }));
        }

        return total;
    }

    /// <summary>
    /// Adds the gradients of a loss to those collected since the last <see cref="Step"/>. The loss is a function of the
    /// reconstruction, plus weights times the mean over time points of <see cref="Discrepancy"/>, once as a function of the
    /// series association alone and once of the prior association alone.
    /// </summary>
    /// <param name="pass">The pass.</param>
    /// <param name="reconstruction">The gradient of the reconstruction, or null when only the prior widths of PyOD's network are trained.</param>
    /// <param name="seriesWeight">The weight of the discrepancy with the prior held fixed.</param>
    /// <param name="priorWeight">The weight of the discrepancy with the series held fixed.</param>
    internal void Backward(Pass pass, Tensor<T>? reconstruction, double seriesWeight, double priorWeight)
    {
        double share = 1.0 / ((double)pass.Windows * pass.Length * _shape.Heads);
        if (reconstruction is null)
        {
            if (!_shape.AsPyOD) throw new NotSupportedException("The widths of this network depend on its other weights.");
            for (int i = 0; i < pass.Layers.Length; i++) WidthGradient(pass, i, priorWeight * share);
            return;
        }

        var gradient = LinearGradient(pass.BeforeProjection, reconstruction, _parameters.Length - 2);
        if (pass.LastNorm is { } last) gradient = NormalizationGradient(last, gradient, Last);
        for (int i = pass.Layers.Length - 1; i >= 0; i--)
        {
            int at = FirstLayer + i * LayerSize;
            var layer = pass.Layers[i];
            gradient = NormalizationGradient(layer.SecondNorm, gradient, at + SecondNorm);
            var branch = LinearGradient(layer.Expanded, Drop(gradient, layer.Masks[3]), at + Contract);
            branch = Engine.TensorMultiply(Drop(branch, layer.Masks[2]), Gelu.Derivative(layer.BeforeActivation));
            gradient = Engine.TensorAdd(gradient, LinearGradient(layer.FirstNorm.Output, branch, at + Expand));
            gradient = NormalizationGradient(layer.FirstNorm, gradient, at + FirstNorm);

            var heads = Split(LinearGradient(layer.Heads, Drop(gradient, layer.Masks[1]), at + Output), pass.Windows, pass.Length);
            gradient = Engine.TensorAdd(gradient, AttentionGradient(pass, layer, at, heads, seriesWeight * share));
            if (priorWeight != 0.0 && WidthGradient(pass, i, priorWeight * share) is { } fromWidths)
            {
                gradient = Engine.TensorAdd(gradient, fromWidths);
            }
        }

        gradient = Drop(gradient, pass.EmbeddingMask);
        Collect(0, Engine.TensorMatMul(Engine.TensorTranspose(pass.Embedded), gradient));
        if (!_shape.AsPyOD) return;
        Collect(1, Engine.ReduceSum(gradient, Rows, false));
        Collect(2, Engine.ReduceSum(Engine.Reshape(gradient, new[] { pass.Windows, pass.Length, _shape.ModelDim }), Rows, false));
    }

    /// <summary>
    /// One step of PyTorch's Adam for every weight that has a gradient; the others keep their values and step counts.
    /// </summary>
    internal void Step(double learningRate)
    {
        const double firstDecay = 0.9, secondDecay = 0.999;
        for (int i = 0; i < _parameters.Length; i++)
        {
            if (_gradients[i] is not { } gradient) continue;
            int step = ++_steps[i];
            var first = Scale(gradient, 1.0 - firstDecay);
            var second = Scale(Engine.TensorSquare(gradient), 1.0 - secondDecay);
            if (_firstMoments[i] is { } earlierFirst) first = Engine.TensorAdd(first, Scale(earlierFirst, firstDecay));
            if (_secondMoments[i] is { } earlierSecond) second = Engine.TensorAdd(second, Scale(earlierSecond, secondDecay));
            var size = Engine.TensorAddScalar(
                Scale(Engine.TensorSqrt(second), 1.0 / Math.Sqrt(1.0 - Math.Pow(secondDecay, step))), Ops.FromDouble(1e-8));
            _parameters[i] = Engine.TensorSubtract(_parameters[i],
                Scale(Engine.TensorDivide(first, size), learningRate / (1.0 - Math.Pow(firstDecay, step))));
            _firstMoments[i] = first;
            _secondMoments[i] = second;
            _gradients[i] = null;
        }
    }

    private void Attend(LayerPass layer, int at, int windows, int length)
    {
        layer.Queries = Split(Linear(layer.Input, at + Query), windows, length);
        layer.Keys = Split(Linear(layer.Input, at + Key), windows, length);
        layer.Values = Split(Linear(layer.Input, at + Value), windows, length);
        var products = Engine.TensorBatchMatMul(layer.Queries, Engine.TensorSwapAxes(layer.Keys, 1, 2));
        layer.Attention = Engine.TensorSoftmax(Scale(products, 1.0 / Math.Sqrt(_shape.ModelDim / _shape.Heads)), 2);

        // The width of every time point of every head, [B H, N]
        int heads = _shape.Heads;
        var widths = new double[windows * heads * length];
        if (_shape.AsPyOD)
        {
            double[] perHead = AnomalyTensorOps.ToDoubles(_parameters[at + Width]);
            for (int i = 0; i < widths.Length; i++) widths[i] = Math.Max(SmallestPyODWidth, perHead[i / length % heads]);
        }
        else
        {
            double[] raw = AnomalyTensorOps.ToDoubles(Linear(layer.Input, at + Width));
            for (int i = 0; i < widths.Length; i++)
            {
                int window = i / (heads * length);
                double value = raw[(window * length + i % length) * heads + i / length % heads];
                widths[i] = Math.Pow(3.0, 1.0 / (1.0 + Math.Exp(-5.0 * value)) + 1e-5) - 1.0;
            }
        }

        layer.Widths = widths;
        var logits = new double[widths.Length * length];
        for (int i = 0; i < widths.Length; i++)
        {
            double factor = -0.5 / (widths[i] * widths[i]);
            int row = i % length;
            for (int j = 0; j < length; j++) logits[i * length + j] = factor * (row - j) * (row - j);
        }

        layer.Prior = Engine.TensorSoftmax(AnomalyTensorOps.FromDoubles<T>(logits, windows * heads, length, length), 2);
    }

    private void Compare(LayerPass layer)
    {
        T epsilon = Ops.FromDouble(_shape.LogEpsilon);
        layer.LogRatio = Engine.TensorSubtract(
            Engine.TensorLog(Engine.TensorAddScalar(layer.Prior, epsilon)), Engine.TensorLog(Engine.TensorAddScalar(layer.Series, epsilon)));
    }

    // The gradient of the layer's input through queries, keys and values
    private Tensor<T> AttentionGradient(Pass pass, LayerPass layer, int at, Tensor<T> heads, double weight)
    {
        var values = Engine.TensorBatchMatMul(Engine.TensorSwapAxes(layer.Series, 1, 2), heads);
        var series = Engine.TensorBatchMatMul(heads, Engine.TensorSwapAxes(layer.Values, 1, 2));
        if (weight != 0.0)
        {
            // d/dS of (P - S) log((P + e) / (S + e)) = -log((P + e) / (S + e)) - (P - S) / (S + e)
            var slope = Engine.TensorAdd(layer.LogRatio, Engine.TensorDivide(Engine.TensorSubtract(layer.Prior, layer.Series),
                Engine.TensorAddScalar(layer.Series, Ops.FromDouble(_shape.LogEpsilon))));
            series = Engine.TensorSubtract(series, Scale(slope, weight));
        }

        var scores = Scale(SoftmaxGradient(layer.Attention, Drop(series, layer.Masks[0])), 1.0 / Math.Sqrt(_shape.ModelDim / _shape.Heads));
        var queries = Engine.TensorBatchMatMul(scores, layer.Keys);
        var keys = Engine.TensorBatchMatMul(Engine.TensorSwapAxes(scores, 1, 2), layer.Queries);
        return Engine.TensorAdd(
            Engine.TensorAdd(LinearGradient(layer.Input, Merge(queries, pass.Windows, pass.Length), at + Query),
                LinearGradient(layer.Input, Merge(keys, pass.Windows, pass.Length), at + Key)),
            LinearGradient(layer.Input, Merge(values, pass.Windows, pass.Length), at + Value));
    }

    // Collects the gradient of the widths' weights; for widths computed from the layer's input, returns that input's gradient
    private Tensor<T>? WidthGradient(Pass pass, int index, double weight)
    {
        var layer = pass.Layers[index];
        int at = FirstLayer + index * LayerSize + Width;
        int heads = _shape.Heads;
        int length = pass.Length;

        // d/dP of (P - S) log((P + e) / (S + e)) = log((P + e) / (S + e)) + (P - S) / (P + e)
        var slope = Engine.TensorAdd(layer.LogRatio, Engine.TensorDivide(Engine.TensorSubtract(layer.Prior, layer.Series),
            Engine.TensorAddScalar(layer.Prior, Ops.FromDouble(_shape.LogEpsilon))));
        double[] logits = AnomalyTensorOps.ToDoubles(SoftmaxGradient(layer.Prior, slope));
        var perWidth = new double[layer.Widths.Length];
        for (int i = 0; i < perWidth.Length; i++)
        {
            int row = i % length;
            double sum = 0.0;
            for (int j = 0; j < length; j++) sum += logits[i * length + j] * (row - j) * (row - j);
            double width = layer.Widths[i];
            perWidth[i] = weight * sum / (width * width * width);
        }

        if (_shape.AsPyOD)
        {
            double[] widths = AnomalyTensorOps.ToDoubles(_parameters[at]);
            var perHead = new double[heads];
            for (int i = 0; i < perWidth.Length; i++) perHead[i / length % heads] += perWidth[i];
            for (int h = 0; h < heads; h++)
            {
                if (widths[h] < SmallestPyODWidth) perHead[h] = 0.0;
            }

            Collect(at, AnomalyTensorOps.FromDoubles<T>(perHead, heads));
            return null;
        }

        var raw = new double[perWidth.Length];
        for (int i = 0; i < raw.Length; i++)
        {
            int window = i / (heads * length);
            double width = layer.Widths[i];
            double sigmoid = Math.Log(width + 1.0) / Math.Log(3.0) - 1e-5;
            raw[(window * length + i % length) * heads + i / length % heads] =
                perWidth[i] * Math.Log(3.0) * (width + 1.0) * 5.0 * sigmoid * (1.0 - sigmoid);
        }

        return LinearGradient(layer.Input, AnomalyTensorOps.FromDoubles<T>(raw, pass.Windows * length, heads), at);
    }

    private Tensor<T> Positions(int windows, int length)
    {
        int d = _shape.ModelDim;
        Tensor<T> window;
        if (_shape.AsPyOD)
        {
            window = length == _shape.Window ? _parameters[2] : Engine.TensorSlice(_parameters[2], new[] { 0, 0 }, new[] { length, d });
        }
        else
        {
            var values = new double[length * d];
            for (int i = 0; i < values.Length; i++)
            {
                int column = i % d;
                double angle = i / d * Math.Exp(column / 2 * 2 * -(Math.Log(10000.0) / d));
                values[i] = column % 2 == 0 ? Math.Sin(angle) : Math.Cos(angle);
            }

            window = AnomalyTensorOps.FromDoubles<T>(values, length, d);
        }

        if (windows == 1) return window;
        return Engine.Reshape(
            Engine.TensorBroadcastTo(Engine.Reshape(window, new[] { 1, length, d }), new[] { windows, length, d }),
            new[] { windows * length, d });
    }

    private Tensor<T> Linear(Tensor<T> rows, int index)
        => Engine.TensorAdd(Engine.TensorMatMul(rows, _parameters[index]), AnomalyTensorOps.BroadcastRow(_parameters[index + 1], rows.Shape[0]));

    private Tensor<T> LinearGradient(Tensor<T> input, Tensor<T> gradient, int index)
    {
        Collect(index, Engine.TensorMatMul(Engine.TensorTranspose(input), gradient));
        Collect(index + 1, Engine.ReduceSum(gradient, Rows, false));
        return Engine.TensorMatMul(gradient, Engine.TensorTranspose(_parameters[index]));
    }

    private Normalized Normalize(Tensor<T> rows, int index)
    {
        var centered = AnomalyTensorOps.SubtractColumn(rows, Engine.ReduceMean(rows, Columns, false));
        var deviation = Engine.TensorSqrt(Engine.TensorAddScalar(
            Engine.ReduceMean(Engine.TensorSquare(centered), Columns, false), Ops.FromDouble(NormalizationEpsilon)));
        var standardized = AnomalyTensorOps.DivideColumn(centered, deviation);
        var output = Engine.TensorAdd(AnomalyTensorOps.MultiplyRow(standardized, _parameters[index]),
            AnomalyTensorOps.BroadcastRow(_parameters[index + 1], rows.Shape[0]));
        return new Normalized(output, standardized, deviation);
    }

    private Tensor<T> NormalizationGradient(Normalized normalized, Tensor<T> gradient, int index)
    {
        Collect(index, Engine.ReduceSum(Engine.TensorMultiply(gradient, normalized.Standardized), Rows, false));
        Collect(index + 1, Engine.ReduceSum(gradient, Rows, false));
        gradient = AnomalyTensorOps.MultiplyRow(gradient, _parameters[index]);
        var mean = Engine.ReduceMean(gradient, Columns, false);
        var slope = Engine.ReduceMean(Engine.TensorMultiply(gradient, normalized.Standardized), Columns, false);
        return AnomalyTensorOps.DivideColumn(Engine.TensorSubtract(AnomalyTensorOps.SubtractColumn(gradient, mean),
            AnomalyTensorOps.MultiplyColumn(normalized.Standardized, slope)), normalized.Deviation);
    }

    // The gradient before a softmax over the last axis
    private static Tensor<T> SoftmaxGradient(Tensor<T> softmax, Tensor<T> gradient)
    {
        var mean = Engine.ReduceSum(Engine.TensorMultiply(softmax, gradient), new[] { 2 }, true);
        return Engine.TensorMultiply(softmax, Engine.TensorSubtract(gradient, Engine.TensorBroadcastTo(mean, softmax.Shape.ToArray())));
    }

    // [B N, H E] to [B H, N, E]
    private Tensor<T> Split(Tensor<T> rows, int windows, int length)
    {
        int size = _shape.ModelDim / _shape.Heads;
        var split = Engine.TensorPermute(Engine.Reshape(rows, new[] { windows, length, _shape.Heads, size }), new[] { 0, 2, 1, 3 });
        return Engine.Reshape(split, new[] { windows * _shape.Heads, length, size });
    }

    // [B H, N, E] to [B N, H E]
    private Tensor<T> Merge(Tensor<T> heads, int windows, int length)
    {
        int size = _shape.ModelDim / _shape.Heads;
        var merged = Engine.TensorPermute(Engine.Reshape(heads, new[] { windows, _shape.Heads, length, size }), new[] { 0, 2, 1, 3 });
        return Engine.Reshape(merged, new[] { windows * length, _shape.ModelDim });
    }

    private void Collect(int index, Tensor<T> gradient)
        => _gradients[index] = _gradients[index] is { } earlier ? Engine.TensorAdd(earlier, gradient) : gradient;

    private static Tensor<T> Drop(Tensor<T> values, Tensor<T>? mask) => mask is null ? values : Engine.TensorMultiply(values, mask);

    private static Tensor<T> Scale(Tensor<T> values, double factor) => Engine.TensorMultiplyScalar(values, Ops.FromDouble(factor));
}
