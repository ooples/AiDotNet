using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Extensions;
using AiDotNet.Helpers;

namespace AiDotNet.Finance.Forecasting.Transformers;

/// <summary>
/// One TimesBlock (Wu et al. 2023, Sec. 3.2), the reference <c>TimesBlock</c>: it folds the series into a grid for each of its
/// strongest periods, runs two inception blocks over the grid, and adds the results weighted by the periods' amplitudes.
/// </summary>
/// <remarks>
/// It takes and returns <c>[batch, time, modelDimension]</c>. An inception block averages convolutions with the kernels 1, 3, 5
/// and so on. Convolution is linear, so the block pads the kernels to the largest one, averages them, and convolves once.
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[LayerCategory(LayerCategory.Convolution)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = true, TestInputShape = "2, 12, 4", TestConstructorArgs = "4, 8, 2, 2")]
[ElementWiseShape(Note = "[batch, time, modelDimension] keeps its shape.")]
[AutoParameters]
internal sealed partial class TimesBlockLayer<T> : LayerBase<T>
{
    private readonly int _modelDimension;
    private readonly int _hiddenDimension;
    private readonly int _topK;
    private readonly int _numKernels;

    // The kernels of the first inception block, then those of the second: kernel i is [out, in, 2i + 1, 2i + 1].
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private readonly List<Tensor<T>> _kernels = new();
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private readonly List<Tensor<T>> _biases = new();

    public override bool SupportsTraining => true;

    /// <summary>The weights are sized by the constructor, so no input shape is needed.</summary>
    protected override bool ParametersAreConstructionSized => true;

    /// <param name="modelDimension">The width of the series.</param>
    /// <param name="hiddenDimension">The channels between the two inception blocks.</param>
    /// <param name="topK">How many periods the block folds the series by.</param>
    /// <param name="numKernels">The kernels of an inception block; the largest is 2 * <paramref name="numKernels"/> - 1.</param>
    public TimesBlockLayer(
        [LayerState] int modelDimension, [LayerState] int hiddenDimension, [LayerState] int topK, [LayerState] int numKernels)
        : base(new[] { -1, modelDimension }, new[] { -1, modelDimension })
    {
        if (modelDimension <= 0) throw new ArgumentOutOfRangeException(nameof(modelDimension));
        if (hiddenDimension <= 0) throw new ArgumentOutOfRangeException(nameof(hiddenDimension));
        if (topK <= 0) throw new ArgumentOutOfRangeException(nameof(topK));
        if (numKernels <= 0) throw new ArgumentOutOfRangeException(nameof(numKernels));
        _modelDimension = modelDimension;
        _hiddenDimension = hiddenDimension;
        _topK = topK;
        _numKernels = numKernels;
        AddInception(modelDimension, hiddenDimension);
        AddInception(hiddenDimension, modelDimension);
    }

    // kaiming_normal_(mode="fan_out", nonlinearity="relu") for the weights, 0 for the biases.
    private void AddInception(int inputs, int outputs)
    {
        for (int i = 0; i < _numKernels; i++)
        {
            int size = 2 * i + 1;
            double deviation = Math.Sqrt(2.0 / (outputs * size * size));
            var values = new double[outputs * inputs * size * size];
            for (int v = 0; v < values.Length; v++) values[v] = Random.NextGaussian() * deviation;
            _kernels.Add(new Tensor<double>(values, new[] { outputs, inputs, size, size }).Cast<T>());
            _biases.Add(new Tensor<T>(new[] { outputs }));
        }
    }

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank is not (2 or 3) || input.Shape[input.Rank - 1] != _modelDimension)
            throw new ArgumentException(
                $"This block takes [batch, time, {_modelDimension}]; got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));
        var x = input.Rank == 2 ? Engine.Reshape(input, new[] { 1, input.Shape[0], _modelDimension }) : input;
        int batch = x.Shape[0], time = x.Shape[1];
        var shape = new[] { batch, time, _modelDimension };

        int[] frequencies = TopFrequencies(x, _topK);
        var weights = Engine.Softmax(Amplitudes(x, frequencies), 1);
        var (up, upBias) = Inception(0);
        var (down, downBias) = Inception(_numKernels);

        var result = x;
        for (int i = 0; i < frequencies.Length; i++)
        {
            int period = time / frequencies[i];
            int rows = (time + period - 1) / period, padded = rows * period;
            var series = padded == time
                ? x
                : Engine.TensorConcatenate(new[] { x, new Tensor<T>(new[] { batch, padded - time, _modelDimension }) }, 1);

            // [batch, rows * period, width] to the grid [batch, width, rows, period], and back after the convolutions.
            var grid = Engine.TensorPermute(
                Engine.Reshape(series, new[] { batch, rows, period, _modelDimension }), new[] { 0, 3, 1, 2 });
            grid = Convolve(Gelu(Convolve(grid, up, upBias)), down, downBias);
            var unfolded = Engine.Reshape(
                Engine.TensorPermute(grid, new[] { 0, 2, 3, 1 }), new[] { batch, padded, _modelDimension });
            if (padded != time) unfolded = Engine.TensorSlice(unfolded, new[] { 0, 0, 0 }, shape);

            var weight = Engine.Reshape(Engine.TensorSlice(weights, new[] { 0, i }, new[] { batch, 1 }), new[] { batch, 1, 1 });
            result = Engine.TensorAdd(result, Engine.TensorMultiply(unfolded, Engine.TensorBroadcastTo(weight, shape)));
        }

        return input.Rank == 2 ? Engine.Reshape(result, new[] { time, _modelDimension }) : result;
    }

    /// <summary>The one kernel and bias that equal an inception block: the mean of its kernels, each centred in the largest.</summary>
    private (Tensor<T> Kernel, Tensor<T> Bias) Inception(int first)
    {
        var kernel = _kernels[first];
        var bias = _biases[first];
        for (int i = 1; i < _numKernels; i++)
        {
            kernel = Engine.TensorAdd(Engine.Pad(kernel, 1, 1, 1, 1, NumOps.Zero), _kernels[first + i]);
            bias = Engine.TensorAdd(bias, _biases[first + i]);
        }

        T share = NumOps.FromDouble(1.0 / _numKernels);
        return _numKernels == 1 ? (kernel, bias) : (Engine.TensorMultiplyScalar(kernel, share), Engine.TensorMultiplyScalar(bias, share));
    }

    private Tensor<T> Convolve(Tensor<T> grid, Tensor<T> kernel, Tensor<T> bias)
    {
        var y = Engine.Conv2D(grid, kernel, 1, _numKernels - 1, 1);
        return Engine.TensorAdd(y, Engine.TensorBroadcastTo(Engine.Reshape(bias, new[] { 1, bias.Shape[0], 1, 1 }), y._shape));
    }

    // GELU in its exact form, x/2 · (1 + erf(x/√2)).
    private Tensor<T> Gelu(Tensor<T> x) => Engine.TensorMultiply(
        Engine.TensorMultiplyScalar(x, NumOps.FromDouble(0.5)),
        Engine.TensorAddScalar(Engine.TensorErf(Engine.TensorMultiplyScalar(x, NumOps.FromDouble(1.0 / Math.Sqrt(2.0)))), NumOps.One));

    /// <summary>
    /// Each sample's amplitude at each frequency, averaged over the channels: <c>[batch, frequencies]</c>. Gradients flow
    /// through it; where an amplitude is 0 its gradient is 0.
    /// </summary>
    private Tensor<T> Amplitudes(Tensor<T> x, int[] frequencies)
    {
        int batch = x.Shape[0], time = x.Shape[1];
        var (cosine, sine) = Basis(time, frequencies);
        var channels = Engine.Reshape(Engine.TensorPermute(x, new[] { 0, 2, 1 }), new[] { batch * _modelDimension, time });
        var real = Engine.TensorMatMul(channels, cosine.Cast<T>());
        var imaginary = Engine.TensorMatMul(channels, sine.Cast<T>());
        var power = Engine.TensorAdd(Engine.TensorMultiply(real, real), Engine.TensorMultiply(imaginary, imaginary));

        // The square root has no slope at 0, so take it at 1 there and subtract the 1 again.
        Tensor<T> zeros;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            zeros = Engine.TensorEquals(power, NumOps.Zero);
        var amplitude = Engine.TensorSubtract(Engine.TensorSqrt(Engine.TensorAdd(power, zeros)), zeros);
        return Engine.ReduceMean(Engine.Reshape(amplitude, new[] { batch, _modelDimension, frequencies.Length }), new[] { 1 }, keepDims: false);
    }

    /// <summary>
    /// The <paramref name="k"/> frequencies with the largest amplitude over the batch and the channels, strongest first. The
    /// constant part does not count.
    /// </summary>
    /// <param name="x">The series, <c>[batch, time, channels]</c>.</param>
    /// <param name="k">How many frequencies to return, at most half the time steps.</param>
    internal static int[] TopFrequencies(Tensor<T> x, int k)
    {
        int batch = x.Shape[0], time = x.Shape[1], channels = x.Shape[2], bins = time / 2;
        if (k < 1 || k > bins)
            throw new ArgumentOutOfRangeException(nameof(k), $"TopK must be between 1 and {bins} for a series of {time} steps.");

        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<double>();
        using var noGradT = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var (cosine, sine) = Basis(time, Enumerable.Range(1, bins).ToArray());
        var rows = engine.Reshape(
            engine.TensorPermute(x.Contiguous().Cast<double>(), new[] { 0, 2, 1 }), new[] { batch * channels, time });
        var real = engine.TensorMatMul(rows, cosine);
        var imaginary = engine.TensorMatMul(rows, sine);
        double[] amplitude = engine.ReduceMean(
            engine.TensorSqrt(engine.TensorAdd(engine.TensorMultiply(real, real), engine.TensorMultiply(imaginary, imaginary))),
            new[] { 0 }, keepDims: false).ToArray();
        return Enumerable.Range(1, bins).OrderByDescending(f => amplitude[f - 1]).ThenBy(f => f).Take(k).ToArray();
    }

    /// <summary>The Fourier basis: column j holds the cosine and the sine of frequency j at each time step.</summary>
    private static (Tensor<double> Cosine, Tensor<double> Sine) Basis(int time, int[] frequencies)
    {
        var turnCosine = new double[time];
        var turnSine = new double[time];
        for (int m = 0; m < time; m++)
        {
            turnCosine[m] = Math.Cos(2.0 * Math.PI * m / time);
            turnSine[m] = Math.Sin(2.0 * Math.PI * m / time);
        }

        int count = frequencies.Length;
        var cosine = new double[time * count];
        var sine = new double[time * count];
        for (int t = 0; t < time; t++)
        {
            for (int j = 0; j < count; j++)
            {
                int turn = (int)((long)frequencies[j] * t % time);
                cosine[t * count + j] = turnCosine[turn];
                sine[t * count + j] = turnSine[turn];
            }
        }

        return (new Tensor<double>(cosine, new[] { time, count }), new Tensor<double>(sine, new[] { time, count }));
    }

    public override void ResetState()
    {
    }

    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["ModelDimension"] = _modelDimension.ToString(culture);
        metadata["HiddenDimension"] = _hiddenDimension.ToString(culture);
        metadata["TopK"] = _topK.ToString(culture);
        metadata["NumKernels"] = _numKernels.ToString(culture);
        return metadata;
    }

    /// <summary>The weights and biases by the reference's names, for loading and comparing them.</summary>
    internal IEnumerable<(string Name, Tensor<T> Tensor)> NamedTensors()
    {
        for (int i = 0; i < _kernels.Count; i++)
        {
            string name = $"conv.{(i < _numKernels ? 0 : 2)}.kernels.{i % _numKernels}";
            yield return (name + ".weight", _kernels[i]);
            yield return (name + ".bias", _biases[i]);
        }
    }
}
