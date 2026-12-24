using System.Text;
using AiDotNet.Attributes;
using AiDotNet.Classification.Linear;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Helpers;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

using AiDotNet.Models.Parameters;
namespace AiDotNet.Classification.TimeSeries;

/// <summary>
/// Implements ROCKET (Random Convolutional Kernel Transform) for time series classification.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> ROCKET is a highly efficient and accurate time series classifier
/// that uses thousands of random convolutional kernels to extract features. Despite using random
/// kernels (no training), it achieves state-of-the-art accuracy while being orders of magnitude
/// faster than other methods.</para>
///
/// <para><b>How ROCKET works:</b>
/// <list type="number">
/// <item>Generate thousands of random convolutional kernels with varying lengths, dilations, and weights</item>
/// <item>Apply each kernel to the input time series to produce an output array</item>
/// <item>Extract two features from each kernel output: max value and proportion of positive values (PPV)</item>
/// <item>Use these features with a simple linear classifier (e.g., Ridge regression)</item>
/// </list>
/// </para>
///
/// <para><b>Why ROCKET is so effective:</b>
/// <list type="bullet">
/// <item>Random kernels + large quantity = covers diverse patterns</item>
/// <item>PPV captures frequency of pattern occurrence</item>
/// <item>Max value captures pattern strength</item>
/// <item>Dilation handles different time scales</item>
/// </list>
/// </para>
///
/// <para><b>Reference:</b> Dempster et al., "ROCKET: Exceptionally fast and accurate time series classification
/// using random convolutional kernels" (2020)</para>
/// </remarks>
/// <example>
/// <code>
/// // Create ROCKET classifier with short kernel lengths matching the data
/// var options = new RocketOptions&lt;double&gt; { KernelLengths = new[] { 3, 5 } };
///
/// // Prepare time series data: rows are samples, columns are time steps
/// // Series length must be >= max kernel length
/// var features = new Matrix&lt;double&gt;(4, 8);
/// // Class 0: low-amplitude oscillation
/// features[0, 0] = 1.0; features[0, 1] = 1.2; features[0, 2] = 1.5; features[0, 3] = 1.3;
/// features[0, 4] = 1.1; features[0, 5] = 1.4; features[0, 6] = 1.2; features[0, 7] = 1.0;
/// features[1, 0] = 1.1; features[1, 1] = 1.3; features[1, 2] = 1.4; features[1, 3] = 1.2;
/// features[1, 4] = 1.0; features[1, 5] = 1.3; features[1, 6] = 1.1; features[1, 7] = 1.2;
/// // Class 1: high-amplitude trend
/// features[2, 0] = 2.0; features[2, 1] = 2.5; features[2, 2] = 2.3; features[2, 3] = 2.8;
/// features[2, 4] = 3.0; features[2, 5] = 3.2; features[2, 6] = 3.5; features[2, 7] = 3.8;
/// features[3, 0] = 2.1; features[3, 1] = 2.4; features[3, 2] = 2.6; features[3, 3] = 2.9;
/// features[3, 4] = 3.1; features[3, 5] = 3.3; features[3, 6] = 3.4; features[3, 7] = 3.7;
/// var labels = new Vector&lt;double&gt;(new double[] { 0, 0, 1, 1 });
///
/// // Train: extract max and PPV features from random kernels and fit classifier
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new RocketClassifier&lt;double&gt;(options))
///     .Build(features, labels);
///
/// // Predict class for new time series
/// var newSample = new Matrix&lt;double&gt;(1, 8);
/// newSample[0, 0] = 1.0; newSample[0, 1] = 1.1; newSample[0, 2] = 1.3; newSample[0, 3] = 1.2;
/// newSample[0, 4] = 1.0; newSample[0, 5] = 1.2; newSample[0, 6] = 1.1; newSample[0, 7] = 1.0;
/// var predictions = result.Predict(newSample);
/// // Result is available in the returned value
/// </code>
/// </example>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelCategory(ModelCategory.Linear)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Vector<>))]
[ResearchPaper("ROCKET: Exceptionally fast and accurate time series classification using random convolutional kernels", "https://arxiv.org/abs/1910.13051", Year = 2020, Authors = "Angus Dempster, Francois Petitjean, Geoffrey I. Webb")]
public partial class RocketClassifier<T> : ClassifierBase<T>, ITimeSeriesClassifier<T>,
    IParameterizable<T, Matrix<T>, Vector<T>>
{

    private readonly List<RocketKernel> _kernels;
    private readonly RocketOptions<T> _rocketOptions;
    private readonly Random _random;
    [Scratch]
    private RidgeClassifier<T>? _internalClassifier;

    [FittedParameter]
    private Vector<T>? _internalWeights;

    // The drawn kernels as flat tables: every kernel's weights in order, its bias, and its (length, dilation, padding).
    [FittedParameter]
    private double[]? _kernelWeightTable;
    [FittedParameter]
    private double[]? _kernelBiasTable;
    [FittedParameter]
    private int[]? _kernelShapeTable;

    /// <inheritdoc/>
    /// <remarks>
    /// A file of 0.237.1 or earlier carries its kernels but not their tables. Tables left from this instance's earlier fit
    /// must not stand in for them.
    /// </remarks>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.ResetWhenAbsent("RocketClassifier._kernelWeightTable", () => _kernelWeightTable = null);
        state.ResetWhenAbsent("RocketClassifier._kernelBiasTable", () => _kernelBiasTable = null);
        state.ResetWhenAbsent("RocketClassifier._kernelShapeTable", () => _kernelShapeTable = null);
    }

    /// <summary>
    /// Gets or sets the expected sequence length.
    /// </summary>
    public int SequenceLength { get; protected set; }

    /// <summary>
    /// Gets or sets the number of channels (variables) in the time series.
    /// </summary>
    public int NumChannels { get; protected set; }

    /// <summary>
    /// Gets whether this classifier supports variable-length sequences.
    /// </summary>
    public bool SupportsVariableLengths => false;

    /// <summary>The generated kernels (weights, dilation, bias, padding), in feature order.</summary>
    internal IReadOnlyList<(double[] Weights, int Dilation, double Bias, int Padding)> KernelSpecifications =>
        _kernels.Select(kernel => (kernel.Weights, kernel.Dilation, kernel.Bias, kernel.Padding)).ToList();

    /// <summary>
    /// Represents a single random convolutional kernel used in ROCKET.
    /// </summary>
    private class RocketKernel
    {
        public double[] Weights { get; }
        public int Length { get; }
        public int Dilation { get; }
        public double Bias { get; }
        public int Padding { get; }

        public RocketKernel(double[] weights, int dilation, double bias, int padding)
        {
            Weights = weights;
            Length = weights.Length;
            Dilation = dilation;
            Bias = bias;
            Padding = padding;
        }
    }

    /// <summary>
    /// Creates a new ROCKET classifier.
    /// </summary>
    /// <param name="options">Configuration options for ROCKET.</param>
    public RocketClassifier(RocketOptions<T>? options = null)
        : base(options ??= new RocketOptions<T>())
    {
        _rocketOptions = options;
        _kernels = new List<RocketKernel>(_rocketOptions.NumKernels);
        // RandomSeed, else the inherited ModelOptions.Seed every other classifier honors.
        int? seed = _rocketOptions.RandomSeed ?? _rocketOptions.Seed;
        _random = seed.HasValue
            ? RandomHelper.CreateSeededRandom(seed.Value)
            : RandomHelper.CreateSecureRandom();
    }

    /// <inheritdoc />

    /// <summary>
    /// Trains the ROCKET classifier on time series data.
    /// </summary>
    public void TrainOnSequences(Tensor<T> sequences, Vector<T> labels)
    {
        ValidateSequenceInput(sequences, labels);

        int numSamples = sequences.Shape[0];
        int seqLen = sequences.Shape[1];
        NumChannels = sequences.Shape.Length > 2 ? sequences.Shape[2] : 1;
        SequenceLength = seqLen;

        // Generate random kernels if not already done
        EnsureKernels();
        if (_kernels.Count == 0)
        {
            GenerateKernels(seqLen);
        }
        else if (_kernelShapeTable is null)
        {
            // A deliberate refit of an older model keeps its drawn kernels and uses the current training options.
            StoreKernelTables();
        }

        // Transform sequences using ROCKET kernels
        var transformedData = TransformSequences(sequences);

        // Train internal Ridge classifier
        _internalClassifier = new RidgeClassifier<T>(new LinearClassifierOptions<T>
        {
            Alpha = 1.0,
            FitIntercept = true
        });

        // For multi-class, use a simple approach - will need OneVsRest for > 2 classes
        ClassLabels = ExtractClassLabels(labels);
        NumClasses = ClassLabels.Length;
        NumFeatures = transformedData.Columns;

        FitHead(transformedData, labels);
    }

    /// <summary>
    /// Trains the classifier on a matrix whose rows are univariate time series [samples, sequence_length].
    /// </summary>
    /// <remarks>
    /// Each row is one series: it goes through the ROCKET transform and the ridge head, as sktime's
    /// <c>RocketClassifier</c> does with a 2-D panel. Before, the matrix was taken as already-transformed features and
    /// only the ridge head was fitted on the raw time steps.
    /// </remarks>
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        TrainOnSequences(new Tensor<T>(new[] { x.Rows, x.Columns }, x), y);
    }

    private void FitHead(Matrix<T> x, Vector<T> y)
    {
        NumFeatures = x.Columns;
        ClassLabels = ExtractClassLabels(y);
        NumClasses = ClassLabels.Length;
        TaskType = InferTaskType(y);

        // sktime's head: StandardScaler(with_mean=False) + RidgeClassifierCV(alphas=logspace(-3, 3, 10)), one
        // +1/-1 target column for two classes and one per class otherwise.
        _internalWeights = RidgeClassifierCv<T>.Fit(x, y, ClassLabels, RidgeClassifierCv<T>.DefaultAlphas);
    }

    /// <summary>
    /// Predicts class labels for time series sequences.
    /// </summary>
    public Vector<T> PredictSequences(Tensor<T> sequences)
    {
        ValidateSequenceInput(sequences, null);
        if (_internalWeights is null)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }

        // A legacy matrix head reads one weight per time step. A transformed head reads two per kernel per channel.
        EnsureKernels();
        if (NumFeatures != 2L * _kernels.Count * NumChannels)
        {
            return RidgeClassifierCv<T>.PredictTimeSteps(sequences, _internalWeights, ClassLabels ?? ClassIndexLabels(), NumFeatures);
        }

        var transformed = TransformSequences(sequences);
        return RidgeClassifierCv<T>.Predict(transformed, _internalWeights, ClassLabels ?? ClassIndexLabels(), NumFeatures);
    }

    /// <summary>
    /// Predicts class labels for a matrix whose rows are univariate time series [samples, sequence_length].
    /// </summary>
    public override Vector<T> Predict(Matrix<T> input)
    {
        return PredictSequences(new Tensor<T>(new[] { input.Rows, input.Columns }, input));
    }

    private Vector<T> ClassIndexLabels() => AiDotNetEngine.Current.TensorArange<T>(0, NumClasses, 1).ToVector();

    /// <summary>
    /// Predicts class probabilities for time series sequences.
    /// </summary>
    public Matrix<T> PredictSequenceProbabilities(Tensor<T> sequences)
    {
        ValidateSequenceInput(sequences, null);

        // Default implementation returns one-hot encoded predictions
        var predictions = PredictSequences(sequences);
        int numSamples = sequences.Shape[0];
        var engine = AiDotNetEngine.Current;
        var shape = new[] { numSamples, NumClasses };
        var classes = (ClassLabels ?? ClassIndexLabels()).AsTensor();
        var oneHot = engine.TensorEquals(
            engine.TensorBroadcastTo(engine.Reshape(predictions.AsTensor(), new[] { numSamples, 1 }), shape),
            engine.TensorBroadcastTo(engine.Reshape(classes, new[] { 1, NumClasses }), shape));
        var probabilities = oneHot.ToMatrix();

        return probabilities;
    }

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var copy = new RocketClassifier<T>(_rocketOptions);
        copy._internalWeights = parameters.Clone();
        copy.NumFeatures = NumFeatures;
        copy.NumClasses = NumClasses;
        copy.ClassLabels = ClassLabels?.Clone();
        copy.SequenceLength = SequenceLength;
        copy.NumChannels = NumChannels;
        copy._kernelWeightTable = _kernelWeightTable;
        copy._kernelBiasTable = _kernelBiasTable;
        copy._kernelShapeTable = _kernelShapeTable;

        // Copy kernels
        foreach (var kernel in _kernels)
        {
            copy._kernels.Add(new RocketKernel(
                (double[])kernel.Weights.Clone(),
                kernel.Dilation,
                kernel.Bias,
                kernel.Padding));
        }

        return copy;
    }



    /// <summary>
    /// Validates the input sequences.
    /// </summary>
    private void ValidateSequenceInput(Tensor<T> sequences, Vector<T>? labels)
    {
        if (sequences is null)
        {
            throw new ArgumentNullException(nameof(sequences));
        }

        if (sequences.Shape.Length < 2)
        {
            throw new ArgumentException("Sequences must be at least 2D [samples, sequence_length].", nameof(sequences));
        }

        int numSamples = sequences.Shape[0];
        int seqLen = sequences.Shape[1];

        if (numSamples == 0)
        {
            throw new ArgumentException("No samples provided.", nameof(sequences));
        }

        if (seqLen == 0)
        {
            throw new ArgumentException("Sequence length cannot be zero.", nameof(sequences));
        }

        if (labels is not null && labels.Length != numSamples)
        {
            throw new ArgumentException(
                $"Number of labels ({labels.Length}) must match number of samples ({numSamples}).",
                nameof(labels));
        }
    }

    /// <summary>
    /// Generates the random convolutional kernels.
    /// </summary>
    private void GenerateKernels(int sequenceLength)
    {
        _kernels.Clear();
        int[] kernelLengths = _rocketOptions.KernelLengths ?? [7, 9, 11];

        for (int i = 0; i < _rocketOptions.NumKernels; i++)
        {
            int length = kernelLengths[_random.Next(kernelLengths.Length)];

            var weights = new double[length];
            double sum = 0;
            for (int j = 0; j < length; j++)
            {
                double u1 = 1.0 - _random.NextDouble();
                double u2 = 1.0 - _random.NextDouble();
                weights[j] = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
                sum += weights[j];
            }

            double mean = sum / length;
            for (int j = 0; j < length; j++)
            {
                weights[j] -= mean;
            }

            // Dempster et al. 2020: dilation = floor(2^x), x ~ U(0, log2((l_input - 1) / (l_kernel - 1))), so the
            // dilations are spread exponentially; bias ~ U(-1, 1); and with probability 1/2 the series is
            // zero-padded by ((l_kernel - 1) * dilation) / 2 at each end so the kernel is centred on every point.
            double maxExponent = Math.Max(0.0, Math.Log((sequenceLength - 1.0) / (length - 1.0), 2.0));
            int dilation = Math.Max(1, (int)Math.Pow(2.0, _random.NextDouble() * maxExponent));
            double bias = _random.NextDouble() * 2 - 1;
            int padding = _random.Next(2) == 1 ? ((length - 1) * dilation) / 2 : 0;

            _kernels.Add(new RocketKernel(weights, dilation, bias, padding));
        }

        StoreKernelTables();
    }

    private void StoreKernelTables()
    {
        // The kernels are drawn once and are part of the fitted model: kept as flat tables the model state carries.
        _kernelWeightTable = _kernels.SelectMany(kernel => kernel.Weights).ToArray();
        _kernelBiasTable = _kernels.Select(kernel => kernel.Bias).ToArray();
        _kernelShapeTable = _kernels.SelectMany(kernel => new[] { kernel.Length, kernel.Dilation, kernel.Padding }).ToArray();
    }

    // Rebuilds the kernel list from the fitted tables of a restored model.
    private void EnsureKernels()
    {
        if (_kernels.Count > 0 || _kernelShapeTable is null || _kernelWeightTable is null || _kernelBiasTable is null)
        {
            return;
        }

        int offset = 0;
        for (int k = 0; k < _kernelBiasTable.Length; k++)
        {
            int length = _kernelShapeTable[3 * k];
            var weights = new double[length];
            Array.Copy(_kernelWeightTable, offset, weights, 0, length);
            offset += length;
            _kernels.Add(new RocketKernel(weights, _kernelShapeTable[(3 * k) + 1], _kernelBiasTable[k], _kernelShapeTable[(3 * k) + 2]));
        }
    }

    /// <summary>
    /// Transforms sequences into feature vectors using ROCKET kernels.
    /// </summary>
    internal Matrix<T> TransformSequences(Tensor<T> sequences)
    {
        EnsureKernels();
        var engine = AiDotNetEngine.Current;
        int numSamples = sequences.Shape[0];
        int seqLen = sequences.Shape[1];
        int numChannels = sequences.Shape.Length > 2 ? sequences.Shape[2] : 1;
        int rows = numSamples * numChannels;
        int numKernels = _kernels.Count;

        // One univariate series per (sample, channel), channel-major within a sample: [rows, 1, seqLen].
        var series = numChannels > 1
            ? engine.Reshape(engine.TensorPermute(sequences, new[] { 0, 2, 1 }), new[] { rows, 1, seqLen })
            : engine.Reshape(sequences, new[] { rows, 1, seqLen });
        // Normalization and the flat kernel tables were introduced together. A legacy sequence head with
        // only the kernel list was fitted on raw values and must keep those units, including after a copy.
        if (_kernelShapeTable is not null && _rocketOptions.Normalize)
        {
            // Dempster et al. 2020 / sktime's Rocket(normalise=True): every series to zero mean and unit (population)
            // standard deviation, (x - mean) / (std + 1e-8), before the kernels see it.
            var seriesShape = new[] { rows, 1, seqLen };
            var seriesMean = engine.ReduceMean(series, new[] { 2 }, true);
            var centered = engine.TensorSubtract(series, engine.TensorBroadcastTo(seriesMean, seriesShape));
            var seriesStd = engine.TensorSqrt(engine.ReduceMean(engine.TensorMultiply(centered, centered), new[] { 2 }, true));
            // A constant series has std 0; where std + 1e-8 rounds to zero (Half) it divides by one instead, so the
            // centered zeros stay zeros as they do in the reference.
            var denominator = engine.TensorAddScalar(seriesStd, NumOps.FromDouble(1e-8));
            var ones = engine.TensorOnesLike(denominator);
            denominator = engine.TensorWhere(engine.TensorLessEqual(denominator, engine.TensorMultiplyScalar(ones, NumOps.Zero)), ones, denominator);
            series = engine.TensorDivide(centered, engine.TensorBroadcastTo(denominator, seriesShape));
        }

        // Each kernel yields max(W * x + b) and the proportion of positive values (PPV) over its output, taken as
        // sktime's _apply_kernel takes them: one pass per (series, kernel), the sum started at the bias and the zero
        // padding skipped by index, in double. As grouped engine convolutions (a Conv1D per length, dilation and
        // padding, then a tiled bias add, max, compare, cast and sum) a 10,000-kernel transform of a few hundred
        // series took tens of seconds: every group's output was materialized and copied six times, and the
        // convolution ran an im2col and a small GEMM per series.
        var values = ToDoubles(series);
        var kernels = _kernels.ToArray();
        var maxima = new double[rows * numKernels];
        var positives = new int[rows * numKernels];
        var lengths = new int[rows * numKernels];
        Parallel.For(0, rows, row => ApplyKernels(values, row, seqLen, kernels, maxima, positives, lengths));

        // [rows, kernels, 2] -> [samples, channels * kernels * 2]: channel, then kernel, then (max, PPV). The PPV is
        // counted in int and divided in T: a running 0/1 sum in a narrow T stops growing at 2048 (Half).
        var shape = new[] { rows, numKernels, 1 };
        var max = new Tensor<double>(maxima, shape).Cast<T>();
        var ppv = engine.TensorDivide(new Tensor<int>(positives, shape).Cast<T>(), new Tensor<int>(lengths, shape).Cast<T>());
        var stacked = engine.TensorConcatenate(new[] { max, ppv }, 2);
        return engine.Reshape(stacked, new[] { numSamples, numChannels * numKernels * 2 }).ToMatrix();
    }

    /// <summary>
    /// The tensor's values as doubles. A double tensor is copied as a block: Cast&lt;double&gt; on one converted
    /// element by element and took half of the transform.
    /// </summary>
    internal static double[] ToDoubles(Tensor<T> tensor)
        => tensor is Tensor<double> values ? values.ToArray() : tensor.Cast<double>().ToArray();

    /// <summary>
    /// Applies every kernel to series <paramref name="row"/> of the [rows, seqLen] <paramref name="values"/>:
    /// max(W * x + b) and the count of positive outputs, at [row, kernel] of the tables. A kernel with no output
    /// position keeps max 0 and PPV 0 (0 of 1).
    /// </summary>
    private static void ApplyKernels(
        double[] values, int row, int seqLen, RocketKernel[] kernels, double[] maxima, int[] positives, int[] lengths)
    {
        int seriesStart = row * seqLen;
        for (int k = 0; k < kernels.Length; k++)
        {
            var kernel = kernels[k];
            var weights = kernel.Weights;
            int length = kernel.Length;
            int dilation = kernel.Dilation;
            int padding = kernel.Padding;
            int outputLength = seqLen + (2 * padding) - ((length - 1) * dilation);
            int slot = (row * kernels.Length) + k;
            if (outputLength <= 0)
            {
                lengths[slot] = 1;
                continue;
            }

            double largest = double.NegativeInfinity;
            int above = 0;
            for (int i = 0; i < outputLength; i++)
            {
                double sum = kernel.Bias;
                int index = i - padding;
                for (int j = 0; j < length; j++)
                {
                    if (index > -1 && index < seqLen) sum += weights[j] * values[seriesStart + index];
                    index += dilation;
                }

                if (sum > largest) largest = sum;
                if (sum > 0) above++;
            }

            maxima[slot] = largest;
            positives[slot] = above;
            lengths[slot] = outputLength;
        }
    }
}

/// <summary>
/// Configuration options for ROCKET classifier.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
public class RocketOptions<T> : ClassifierOptions<T>
{
    /// <summary>
    /// Gets or sets the number of random kernels to generate.
    /// </summary>
    public int NumKernels { get; set; } = 10000;

    /// <summary>
    /// Gets or sets the kernel lengths to use.
    /// </summary>
    public int[]? KernelLengths { get; set; } = [7, 9, 11];

    /// <summary>
    /// Gets or sets the random seed for reproducibility; when null, the inherited <c>Seed</c> is used.
    /// </summary>
    public int? RandomSeed { get; set; }

    /// <summary>
    /// Gets or sets whether every series is normalized to zero mean and unit standard deviation before the kernels
    /// are applied.
    /// </summary>
    /// <remarks>
    /// <para>Dempster et al. (2020) and sktime's <c>Rocket(normalise=True)</c> normalize each series first, so a
    /// kernel's bias in U(-1, 1) is on the scale of the data.</para>
    /// <para>Default: true</para>
    /// </remarks>
    public bool Normalize { get; set; } = true;

    /// <summary>
    /// Validates the options.
    /// </summary>
    public virtual void Validate()
    {
        if (NumKernels < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(NumKernels),
                "Number of kernels must be at least 1.");
        }

        if (KernelLengths is not null && KernelLengths.Length == 0)
        {
            throw new ArgumentException("Kernel lengths cannot be empty.", nameof(KernelLengths));
        }

        if (KernelLengths is not null && KernelLengths.Any(l => l < 3))
        {
            throw new ArgumentException("Kernel lengths must be at least 3.", nameof(KernelLengths));
        }
    }
}
