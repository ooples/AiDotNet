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
/// Implements MiniRocket for time series classification.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> MiniRocket is a faster, simpler version of ROCKET that uses
/// deterministic kernels with fixed weights. It achieves similar accuracy to ROCKET while
/// being much faster and more memory efficient.</para>
///
/// <para><b>Key differences from ROCKET:</b>
/// <list type="bullet">
/// <item>Uses only PPV (proportion of positive values) features, not max values</item>
/// <item>Kernels have fixed weights from {-1, 2} (instead of random weights)</item>
/// <item>Uses a fixed set of 84 base kernels (instead of random kernels)</item>
/// <item>Biases are computed from quantiles of convolution outputs</item>
/// </list>
/// </para>
///
/// <para><b>How MiniRocket works:</b>
/// <list type="number">
/// <item>Define 84 deterministic kernel patterns using weights from {-1, 2}</item>
/// <item>For each kernel, compute convolution at multiple dilations</item>
/// <item>Compute bias values from quantiles of convolution outputs</item>
/// <item>Extract PPV features using each (kernel, dilation, bias) combination</item>
/// <item>Train a linear classifier on the extracted features</item>
/// </list>
/// </para>
///
/// <para><b>Reference:</b> Dempster et al., "MiniRocket: A Very Fast (Almost) Deterministic Transform
/// for Time Series Classification" (2021)</para>
/// </remarks>
/// <example>
/// <code>
/// // Create MiniRocket classifier with deterministic kernels for fast time series classification
/// var options = new MiniRocketOptions&lt;double&gt;();
///
/// // Prepare time series data: rows are samples, columns are time steps
/// var features = new Matrix&lt;double&gt;(4, 5);
/// features[0, 0] = 1.0; features[0, 1] = 1.2; features[0, 2] = 1.5; features[0, 3] = 1.3; features[0, 4] = 1.1;
/// features[1, 0] = 1.1; features[1, 1] = 1.3; features[1, 2] = 1.4; features[1, 3] = 1.2; features[1, 4] = 1.0;
/// features[2, 0] = 2.0; features[2, 1] = 2.5; features[2, 2] = 2.3; features[2, 3] = 2.8; features[2, 4] = 3.0;
/// features[3, 0] = 2.1; features[3, 1] = 2.4; features[3, 2] = 2.6; features[3, 3] = 2.9; features[3, 4] = 3.1;
/// var labels = new Vector&lt;double&gt;(new double[] { 0, 0, 1, 1 });
///
/// // Train: extract PPV features using fixed {-1, 2} kernels and fit classifier
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new MiniRocketClassifier&lt;double&gt;(options))
///     .Build(features, labels);
///
/// // Predict class for new time series
/// var newSample = new Matrix&lt;double&gt;(1, 5);
/// newSample[0, 0] = 1.0; newSample[0, 1] = 1.1; newSample[0, 2] = 1.3; newSample[0, 3] = 1.2; newSample[0, 4] = 1.0;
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
[ResearchPaper("MiniRocket: A Very Fast (Almost) Deterministic Transform for Time Series Classification", "https://arxiv.org/abs/2012.08791", Year = 2021, Authors = "Angus Dempster, Daniel F. Schmidt, Geoffrey I. Webb")]
public partial class MiniRocketClassifier<T> : ClassifierBase<T>, ITimeSeriesClassifier<T>,
    IParameterizable<T, Matrix<T>, Vector<T>>
{

    private readonly MiniRocketOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;
    private readonly Random _random;
    private int[]? _dilations;
    private int[]? _featuresPerDilation;
    // One [kernels, featuresPerDilation] bias table per dilation, fitted from training convolutions. A list, not an
    // array: the generated state registry carries List<Tensor<T>>, so a restored model keeps its fitted biases.
    [FittedParameter]
    private List<Tensor<T>>? _biases;
    [FittedParameter]
    private Vector<T>? _weights;
    // Multivariate input only (MiniRocketMultivariate, Dempster et al. 2021 Sec. 3.4): one [channels, kernels] 0/1
    // table per dilation marking the random channel subset each kernel sums its convolution over. Null for one channel.
    // A checkpoint saved before the subsets were persisted carries no entry for them; see Deserialize.
    [FittedParameter]
    private List<Tensor<T>>? _channelMasks;
    private bool _isFitted;

    private const int ChannelLayoutVersion = 1;

    /// <inheritdoc/>
    /// <remarks>
    /// Declares the checkpoint layout version. A checkpoint saved before the channel subsets were persisted (version 0)
    /// carries no entry for them. For a model fitted on one channel that is no loss: a single channel draws no
    /// subsets (every kernel reads channel 0, the univariate transform), so the migration installs exactly that and
    /// the model loads and predicts as it was saved. A model fitted on several channels cannot be recovered (its random
    /// subsets were never stored), so its load is refused with an <see cref="System.IO.InvalidDataException"/> asking
    /// for a refit, rather than restored as a model that refuses every multichannel input or reads channel 0 only.
    /// </remarks>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        // A checkpoint without the subsets entry provided no subsets: reset the field before anything else is
        // applied, so the migration judges the payload's subsets, never ones left from this instance's earlier fit.
        state.ResetWhenAbsent("MiniRocketClassifier._channelMasks", () => _channelMasks = null);
        state.DeclareLayoutVersion("MiniRocketClassifier.$channelLayout", ChannelLayoutVersion, MigrateChannelLayout);
    }

    // Runs after every other entry has been restored, and after a missing subsets entry has reset the field to null.
    // The structural check runs for every saved version, so a payload whose subsets entry is missing is caught
    // whatever version it declares, even when this instance held subsets from an earlier fit.
    private void MigrateChannelLayout(int savedLayout)
    {
        if (NumChannels <= 1)
        {
            // One channel: no subsets, never an instance's earlier multichannel ones.
            _channelMasks = null;
            return;
        }

        bool fitted = _dilations is not null;
        bool subsetsMatch = _channelMasks is not null && _dilations is not null
            && _channelMasks.Count == _dilations.Length
            && _channelMasks.TrueForAll(mask => mask.Shape.Length == 2 && mask.Shape[0] == NumChannels);
        if (fitted && !subsetsMatch)
        {
            // Unfit the model on the fields the prediction and transform guards check, so a failed load cannot
            // leave an instance that still predicts (from this or an earlier fit); refitting regenerates them all.
            _isFitted = false;
            _dilations = null;
            _featuresPerDilation = null;
            _biases = null;
            _weights = null;
            _channelMasks = null;
            throw new System.IO.InvalidDataException(
                $"This MiniRocket checkpoint (layout {savedLayout}) was fitted on {NumChannels} channels but does not " +
                "carry their random channel subsets (it was saved before they were stored), so they cannot be " +
                "restored. Refit the model and save it again.");
        }
    }

    /// <summary>
    /// Gets the expected sequence length.
    /// </summary>
    public int SequenceLength { get; private set; }

    /// <summary>
    /// Gets the number of channels (variables) in the time series.
    /// </summary>
    public int NumChannels { get; private set; }

    /// <summary>
    /// Gets whether this classifier supports variable-length sequences.
    /// </summary>
    public bool SupportsVariableLengths => false;

    // MiniRocket uses fixed kernel patterns from {-1, 2}
    // These are the 84 unique kernels of length 9 with 3 values equal to 2
    private static readonly int[][] KernelPatterns = GenerateKernelPatterns();

    private const int KernelLength = 9;

    // The 84 kernels as a fixed table of weights {-1, 2}: [kernels, 1, length] for the convolution.
    private static readonly Tensor<T> KernelWeights = new Tensor<int>(
        KernelPatterns.SelectMany(pattern => pattern).ToArray(), new[] { KernelPatterns.Length, 1, KernelLength }).Cast<T>();

    /// <summary>
    /// Creates a new MiniRocket classifier.
    /// </summary>
    /// <param name="options">Configuration options for MiniRocket.</param>
    public MiniRocketClassifier(MiniRocketOptions<T>? options = null)
        : base(options)
    {
        _options = options ?? new MiniRocketOptions<T>();
        _random = _options.Seed.HasValue
            ? RandomHelper.CreateSeededRandom(_options.Seed.Value)
            : RandomHelper.CreateSecureRandom();
    }

    /// <inheritdoc />

    /// <summary>
    /// Trains the MiniRocket classifier on time series sequences.
    /// </summary>
    public void TrainOnSequences(Tensor<T> sequences, Vector<T> labels)
    {
        ValidateSequenceInput(sequences, labels);

        // The fitted biases are engine results and outlive this call: renting them from the caller's TensorArena
        // would let the arena reissue them after Reset/Dispose.
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();

        int numSamples = sequences.Shape[0];
        int seqLen = sequences.Shape[1];
        NumChannels = sequences.Shape.Length > 2 ? sequences.Shape[2] : 1;
        SequenceLength = seqLen;

        // Dilations and the features each one carries
        GenerateKernelsAndDilations(seqLen);

        // Multivariate: the random channel subset of every (dilation, kernel) combination
        GenerateChannelCombinations(NumChannels);

        // Fit biases from training data
        FitBiases(sequences);

        // Transform sequences to features
        var features = Transform(sequences);

        // Train classifier
        ClassLabels = ExtractClassLabels(labels);
        NumClasses = ClassLabels.Length;
        NumFeatures = features.Columns;

        FitHead(features, labels);
        _isFitted = true;
    }

    /// <summary>
    /// Trains the classifier on a matrix whose rows are univariate time series [samples, sequence_length].
    /// </summary>
    /// <remarks>
    /// Each row is one series: it goes through the MiniRocket transform and the ridge head, as sktime's
    /// <c>RocketClassifier(rocket_transform='minirocket')</c> does with a 2-D panel. Before, the matrix was taken as
    /// already-transformed features and only the ridge head was fitted on the raw time steps.
    /// </remarks>
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        _isFitted = false;
        TrainOnSequences(new Tensor<T>(new[] { x.Rows, x.Columns }, x), y);
    }

    private void FitHead(Matrix<T> x, Vector<T> y)
    {
        NumFeatures = x.Columns;
        ClassLabels = ExtractClassLabels(y);
        NumClasses = ClassLabels.Length;
        TaskType = InferTaskType(y);

        // sktime's head: StandardScaler(with_mean=False) + RidgeClassifierCV(alphas=logspace(-3, 3, 10)).
        _weights = RidgeClassifierCv<T>.Fit(x, y, ClassLabels, RidgeClassifierCv<T>.DefaultAlphas);
    }

    /// <summary>
    /// Predicts class labels for time series sequences.
    /// </summary>
    public Vector<T> PredictSequences(Tensor<T> sequences)
    {
        ValidateSequenceInput(sequences, null);
        if (_weights is null)
        {
            throw new InvalidOperationException("Model must be trained before prediction.");
        }

        if (HeadReadsTimeSteps)
        {
            return RidgeClassifierCv<T>.PredictTimeSteps(sequences, _weights, ClassLabels ?? ClassIndexLabels(), NumFeatures);
        }

        var transformed = Transform(sequences);
        return RidgeClassifierCv<T>.Predict(transformed, _weights, ClassLabels ?? ClassIndexLabels(), NumFeatures);
    }

    // A model saved by 0.237.1 or earlier after Train(Matrix, Vector): its head has one weight per time step, not one per
    // feature of the transform.
    private bool HeadReadsTimeSteps => NumFeatures != KernelPatterns.Length * (_featuresPerDilation?.Sum() ?? 0);

    /// <summary>
    /// Predicts class probabilities for time series sequences.
    /// </summary>
    public Matrix<T> PredictSequenceProbabilities(Tensor<T> sequences)
    {
        ValidateSequenceInput(sequences, null);
        var predictions = PredictSequences(sequences);
        int numSamples = sequences.Shape[0];
        var engine = AiDotNetEngine.Current;
        var shape = new[] { numSamples, NumClasses };
        var classes = (ClassLabels ?? ClassIndexLabels()).AsTensor();
        var probabilities = engine.TensorEquals(
            engine.TensorBroadcastTo(engine.Reshape(predictions.AsTensor(), new[] { numSamples, 1 }), shape),
            engine.TensorBroadcastTo(engine.Reshape(classes, new[] { 1, NumClasses }), shape)).ToMatrix();

        return probabilities;
    }

    /// <summary>
    /// Predicts class labels for a matrix whose rows are univariate time series [samples, sequence_length].
    /// </summary>
    public override Vector<T> Predict(Matrix<T> input)
    {
        return PredictSequences(new Tensor<T>(new[] { input.Rows, input.Columns }, input));
    }

    private Vector<T> ClassIndexLabels() => AiDotNetEngine.Current.TensorArange<T>(0, NumClasses, 1).ToVector();

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var clone = new MiniRocketClassifier<T>(_options);
        clone.SetParameters(parameters);
        clone.ClassLabels = ClassLabels is not null ? new Vector<T>(ClassLabels.ToArray()) : null;
        clone.NumClasses = NumClasses;
        clone.NumFeatures = NumFeatures;
        clone.SequenceLength = SequenceLength;
        clone.NumChannels = NumChannels;
        clone._dilations = _dilations;
        clone._featuresPerDilation = _featuresPerDilation;
        clone._biases = _biases;
        clone._channelMasks = _channelMasks;
        clone._isFitted = _isFitted;
        return clone;
    }

    private static int[][] GenerateKernelPatterns()
    {
        // Generate all 84 combinations of placing 3 values of 2 in a length-9 kernel
        // The rest are -1
        var patterns = new List<int[]>();
        const int kernelLength = 9;

        // Generate all combinations of 3 positions from 9
        for (int i = 0; i < kernelLength - 2; i++)
        {
            for (int j = i + 1; j < kernelLength - 1; j++)
            {
                for (int k = j + 1; k < kernelLength; k++)
                {
                    var pattern = new int[kernelLength];
                    for (int p = 0; p < kernelLength; p++)
                    {
                        pattern[p] = -1;
                    }
                    pattern[i] = 2;
                    pattern[j] = 2;
                    pattern[k] = 2;
                    patterns.Add(pattern);
                }
            }
        }

        return patterns.ToArray();
    }

    /// <summary>The fitted dilations and the features each carries per kernel.</summary>
    internal (int[] Dilations, int[] FeaturesPerDilation) DilationPlan =>
        (_dilations ?? Array.Empty<int>(), _featuresPerDilation ?? Array.Empty<int>());

    /// <summary>The fitted [kernels, features per dilation] bias table of each dilation, in dilation order.</summary>
    internal IReadOnlyList<Tensor<T>> FittedBiases => _biases ?? new List<Tensor<T>>();

    /// <summary>
    /// MiniRocket's <c>_fit_dilations</c>: the features per kernel are shared over up to
    /// <see cref="MiniRocketOptions{T}.MaxDilationsPerKernel"/> exponentially spaced dilations
    /// <c>floor(2^x)</c>, <c>x</c> evenly spaced in <c>[0, log2((L - 1) / 8)]</c>; repeated dilations merge and
    /// carry proportionally more features, and the remainder goes round them one at a time.
    /// </summary>
    private void GenerateKernelsAndDilations(int inputLength)
    {
        int numKernels = KernelPatterns.Length;
        int featuresPerKernel = Math.Max(1, _options.NumFeatures / numKernels);
        int dilationCount = Math.Max(1, Math.Min(featuresPerKernel, _options.MaxDilationsPerKernel));
        double multiplier = featuresPerKernel / (double)dilationCount;
        double maxExponent = Math.Max(0.0, Math.Log((inputLength - 1) / (double)(KernelLength - 1), 2.0));

        var grouped = Enumerable.Range(0, dilationCount)
            .Select(i => (int)Math.Pow(2.0, dilationCount == 1 ? 0.0 : maxExponent * i / (dilationCount - 1)))
            .GroupBy(dilation => dilation)
            .OrderBy(group => group.Key)
            .ToArray();
        _dilations = grouped.Select(group => group.Key).ToArray();
        var perDilation = grouped.Select(group => (int)(group.Count() * multiplier)).ToArray();
        int remainder = featuresPerKernel - perDilation.Sum();
        for (int i = 0; remainder > 0; i = (i + 1) % perDilation.Length, remainder--)
        {
            perDilation[i]++;
        }

        _featuresPerDilation = perDilation;
    }

    /// <summary>
    /// MiniRocketMultivariate's channel combinations (sktime <c>_fit_multi</c>): every (dilation, kernel) combination,
    /// dilation-major, sums its convolution over <c>floor(2^u)</c> channels, <c>u ~ U(0, log2(min(C, 9) + 1))</c>,
    /// drawn without replacement. A univariate series has no combinations (and draws nothing, so its transform is
    /// MiniRocket's exactly).
    /// </summary>
    private void GenerateChannelCombinations(int numChannels)
    {
        if (_dilations is null)
        {
            throw new InvalidOperationException("Kernels and dilations must be generated first.");
        }

        if (numChannels <= 1)
        {
            _channelMasks = null;
            return;
        }

        int numKernels = KernelPatterns.Length;
        double maxExponent = Math.Log(Math.Min(numChannels, 9) + 1, 2.0);
        var masks = new List<Tensor<T>>(_dilations.Length);
        var order = new int[numChannels];
        for (int d = 0; d < _dilations.Length; d++)
        {
            var mask = new int[numChannels * numKernels];
            for (int k = 0; k < numKernels; k++)
            {
                int count = Math.Min(numChannels, Math.Max(1, (int)Math.Pow(2.0, _random.NextDouble() * maxExponent)));
                for (int c = 0; c < numChannels; c++) order[c] = c;
                // Partial Fisher-Yates: the first `count` entries are a uniform subset without replacement.
                for (int i = 0; i < count; i++)
                {
                    int j = i + _random.Next(numChannels - i);
                    (order[i], order[j]) = (order[j], order[i]);
                    mask[(order[i] * numKernels) + k] = 1;
                }
            }

            masks.Add(new Tensor<int>(mask, new[] { numChannels, numKernels }).Cast<T>());
        }

        _channelMasks = masks;
    }

    /// <summary>
    /// The series each kernel convolves at dilation index <paramref name="dilationIndex"/>, [samples, kernels, length]:
    /// the sum of the kernel's channel subset (a sum of per-channel convolutions with one kernel is the convolution of
    /// the summed channels, which is what MiniRocketMultivariate computes).
    /// </summary>
    private Tensor<T> CombinedSeries(Tensor<T> sequences, int dilationIndex)
    {
        if (_channelMasks is null)
        {
            throw new InvalidOperationException("Channel combinations must be generated first.");
        }

        var engine = AiDotNetEngine.Current;
        int numSamples = sequences.Shape[0];
        int seqLen = sequences.Shape[1];
        int numChannels = sequences.Shape[2];
        if (numChannels != _channelMasks[dilationIndex].Shape[0])
        {
            throw new ArgumentException($"Expected {_channelMasks[dilationIndex].Shape[0]} channels, got {numChannels}.");
        }

        // [samples * length, channels] @ [channels, kernels] -> [samples, length, kernels] -> [samples, kernels, length]
        var flat = engine.Reshape(sequences, new[] { numSamples * seqLen, numChannels });
        var summed = engine.TensorMatMul(flat, _channelMasks[dilationIndex]);
        return engine.TensorPermute(engine.Reshape(summed, new[] { numSamples, seqLen, KernelPatterns.Length }), new[] { 0, 2, 1 });
    }

    /// <summary>
    /// MiniRocket's <c>_fit_biases</c>: for each dilation and kernel, one training example drawn at random is
    /// convolved (zero-padded to its own length) and the kernel's biases are that output's quantiles at the
    /// next entries of the low-discrepancy sequence <c>frac(i * golden ratio)</c>.
    /// </summary>
    private void FitBiases(Tensor<T> sequences)
    {
        if (_dilations is null || _featuresPerDilation is null)
        {
            throw new InvalidOperationException("Kernels and dilations must be generated first.");
        }

        // The biases are fitted state: built under an active TensorArena they would live in scratch memory that
        // the arena reissues after Reset/Dispose, silently overwriting them.
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        var engine = AiDotNetEngine.Current;
        int numExamples = sequences.Shape[0];
        int seqLen = sequences.Shape[1];
        int numKernels = KernelPatterns.Length;
        bool multivariate = _channelMasks is not null;
        var series = multivariate ? sequences : UnivariateSeries(sequences);
        double goldenRatio = (Math.Sqrt(5.0) + 1.0) / 2.0;

        var biases = new List<Tensor<T>>(_dilations.Length);
        int quantileIndex = 0;
        for (int d = 0; d < _dilations.Length; d++)
        {
            int dilation = _dilations[d];
            int count = _featuresPerDilation[d];
            int padding = ((KernelLength - 1) * dilation) / 2;

            // One random example per kernel, drawn in kernel order.
            var examples = Enumerable.Range(0, numKernels).Select(_ => _random.Next(numExamples)).ToArray();
            var chosen = engine.TensorGather(series, new Tensor<int>(examples, new[] { numKernels }), 0);
            if (multivariate)
            {
                // Row k: the chosen example's channel subset of kernel k, summed ([kernels, length]).
                var maskT = engine.Reshape(engine.TensorPermute(
                    (_channelMasks ?? throw new InvalidOperationException("Channel combinations are missing."))[d],
                    new[] { 1, 0 }), new[] { numKernels, 1, sequences.Shape[2] });
                chosen = engine.ReduceSum(engine.TensorMultiply(chosen, engine.TensorBroadcastTo(maskT, chosen.Shape.ToArray())),
                    new[] { 2 }, false);
            }

            var (sorted, _) = engine.TensorSort(
                PerRowConvolution(chosen, engine.Reshape(KernelWeights, new[] { numKernels, KernelLength }), dilation, padding),
                1, false);
            int outputLength = sorted.Shape[1];

            // numpy's linear quantile: position q (L - 1) between its floor and ceiling. The quantiles are a fixed
            // sequence, so their positions and weights are a constant table converted to T once.
            var quantiles = Enumerable.Range(quantileIndex + 1, numKernels * count)
                .Select(i => (i * goldenRatio) % 1.0).ToArray();
            quantileIndex += numKernels * count;
            var positions = quantiles.Select(q => q * (outputLength - 1)).ToArray();
            var lower = positions.Select(p => (int)Math.Floor(p)).ToArray();
            var upper = lower.Select(i => Math.Min(i + 1, outputLength - 1)).ToArray();
            var fraction = new Tensor<double>(positions.Select((p, i) => p - lower[i]).ToArray(), new[] { numKernels, count }).Cast<T>();
            var low = engine.TensorTakeAlongDim(sorted, new Tensor<int>(lower, new[] { numKernels, count }), 1);
            var high = engine.TensorTakeAlongDim(sorted, new Tensor<int>(upper, new[] { numKernels, count }), 1);
            biases.Add(engine.TensorAdd(low, engine.TensorMultiply(engine.TensorSubtract(high, low), fraction)));
        }

        _biases = biases;
    }

    /// <summary>
    /// MiniRocket's transform: the proportion of each kernel's convolution output above each of its biases
    /// (PPV). Kernels alternate between the zero-padded output and the valid part (padding when
    /// <c>(dilation index + kernel index)</c> is even), so half the features see the series ends.
    /// </summary>
    internal Matrix<T> Transform(Tensor<T> sequences)
    {
        if (_dilations is null || _featuresPerDilation is null || _biases is null)
        {
            throw new InvalidOperationException("Model must be fitted before transform.");
        }

        var engine = AiDotNetEngine.Current;
        int numSamples = sequences.Shape[0];
        int seqLen = sequences.Shape[1];
        int numKernels = KernelPatterns.Length;
        bool multivariate = _channelMasks is not null;
        if (multivariate != (sequences.Shape.Length > 2 && sequences.Shape[2] > 1))
        {
            throw new ArgumentException($"The model was fitted on {NumChannels} channel(s); the input has a different count.");
        }

        var series = multivariate ? sequences : engine.Reshape(UnivariateSeries(sequences), new[] { numSamples, 1, seqLen });
        var tiledKernels = multivariate
            ? engine.Reshape(engine.TensorBroadcastTo(
                engine.Reshape(KernelWeights, new[] { 1, numKernels, KernelLength }), new[] { numSamples, numKernels, KernelLength }),
                new[] { numSamples * numKernels, KernelLength })
            : KernelWeights;

        var perDilation = new Tensor<T>[_dilations.Length];
        for (int d = 0; d < _dilations.Length; d++)
        {
            int dilation = _dilations[d];
            int count = _featuresPerDilation[d];
            int padding = ((KernelLength - 1) * dilation) / 2;
            // Univariate: every kernel on the one series. Multivariate: kernel k on its own channel-subset sum, one
            // (sample, kernel) row each, which flattens to the same [samples, kernels, length] layout.
            var output = multivariate
                ? PerRowConvolution(
                    engine.Reshape(CombinedSeries(sequences, d), new[] { numSamples * numKernels, seqLen }), tiledKernels,
                    dilation, padding)
                : engine.Conv1D(series, KernelWeights, 1, padding, dilation);
            int outputLength = multivariate ? output.Shape[1] : output.Shape[2];
            int validLength = outputLength - (2 * padding);

            // How many outputs lie above each bias, counted in place, over the whole output for the kernels that use
            // the padding and over the valid middle for the rest. Comparing every output with every bias as tensors
            // built a [samples, kernels, length, biases] cube of 0/1 values (with its broadcast inputs and int copy),
            // about 440 million elements per transform of a 175-series ArrowHead set, which took minutes per fit.
            bool hasValid = validLength > 0;
            var (fullCounts, validCounts) = CountAbove(
                RocketClassifier<T>.ToDoubles(output), RocketClassifier<T>.ToDoubles(_biases[d]),
                numSamples, numKernels, outputLength, count, padding, hasValid ? validLength : 0, d);
            var countShape = new[] { numSamples, numKernels, count };
            // Counted in int and divided in T: a running 0/1 sum in a narrow T stops growing at 2048 (Half).
            var full = engine.TensorDivideScalar(
                new Tensor<int>(fullCounts, countShape).Cast<T>(), NumOps.FromDouble(outputLength));
            var valid = hasValid
                ? engine.TensorDivideScalar(new Tensor<int>(validCounts, countShape).Cast<T>(), NumOps.FromDouble(validLength))
                : full;
            var usesPadding = engine.TensorBroadcastTo(PaddedKernelMask(d), countShape);
            perDilation[d] = engine.Reshape(engine.TensorWhere(usesPadding, full, valid), new[] { numSamples, numKernels * count });
        }

        // Dilation, then kernel, then bias: MiniRocket's feature order.
        return engine.TensorConcatenate(perDilation, 1).ToMatrix();
    }

    /// <summary>
    /// For every (sample, kernel) row of a [samples, kernels, length] convolution output and each of that kernel's
    /// biases, the number of outputs strictly above the bias: over the whole row for the kernels that use the padding
    /// at dilation index <paramref name="dilationIndex"/> (or when there is no valid part), and over the valid part
    /// <c>[padding, padding + validLength)</c> for the others. The count the kernel does not use stays 0.
    /// </summary>
    /// <param name="output">The convolution output, flattened.</param>
    /// <param name="biases">The [kernels, biasesPerKernel] biases, flattened.</param>
    /// <returns>The [samples, kernels, biasesPerKernel] counts over the full row and over the valid part.</returns>
    private static (int[] Full, int[] Valid) CountAbove(
        double[] output, double[] biases, int samples, int kernels, int length, int biasesPerKernel, int padding,
        int validLength, int dilationIndex)
    {
        var full = new int[samples * kernels * biasesPerKernel];
        var valid = new int[full.Length];
        Parallel.For(0, samples, s =>
        {
            for (int k = 0; k < kernels; k++)
            {
                bool usesPadding = (dilationIndex + k) % 2 == 0 || validLength <= 0;
                int rowStart = ((s * kernels) + k) * length;
                int from = usesPadding ? rowStart : rowStart + padding;
                int to = from + (usesPadding ? length : validLength);
                var counts = usesPadding ? full : valid;
                int outStart = ((s * kernels) + k) * biasesPerKernel;
                for (int b = 0; b < biasesPerKernel; b++)
                {
                    double bias = biases[(k * biasesPerKernel) + b];
                    int above = 0;
                    for (int t = from; t < to; t++)
                    {
                        if (output[t] > bias) above++;
                    }

                    counts[outStart + b] = above;
                }
            }
        });

        return (full, valid);
    }

    /// <summary>1 for the kernels that use the zero-padded output at dilation index <paramref name="dilationIndex"/>.</summary>
    private static Tensor<T> PaddedKernelMask(int dilationIndex)
    {
        int numKernels = KernelPatterns.Length;
        var flags = Enumerable.Range(0, numKernels).Select(k => (dilationIndex + k) % 2 == 0 ? 1 : 0).ToArray();
        return new Tensor<int>(flags, new[] { 1, numKernels, 1 }).Cast<T>();
    }

    /// <summary>The first channel of every series as [samples, length].</summary>
    private static Tensor<T> UnivariateSeries(Tensor<T> sequences)
    {
        int numSamples = sequences.Shape[0];
        int seqLen = sequences.Shape[1];
        if (sequences.Shape.Length == 2)
        {
            return sequences;
        }

        var engine = AiDotNetEngine.Current;
        var first = engine.TensorSlice(sequences, new[] { 0, 0, 0 }, new[] { numSamples, seqLen, 1 });
        return engine.Reshape(first, new[] { numSamples, seqLen });
    }

    /// <summary>
    /// Convolves row r of <paramref name="rows"/> with row r of <paramref name="weights"/> ([rows, 9]), zero-padded by
    /// <paramref name="padding"/> at each end.
    /// </summary>
    private static Tensor<T> PerRowConvolution(Tensor<T> rows, Tensor<T> weights, int dilation, int padding)
    {
        var engine = AiDotNetEngine.Current;
        int count = rows.Shape[0];
        int seqLen = rows.Shape[1];
        int outputLength = seqLen + (2 * padding) - ((KernelLength - 1) * dilation);
        var zeros = new Tensor<T>(new[] { count, padding });
        var padded = padding > 0 ? engine.TensorConcatenate(new[] { zeros, rows, zeros }, 1) : rows;
        var output = new Tensor<T>(new[] { count, outputLength });
        for (int tap = 0; tap < KernelLength; tap++)
        {
            var tapWeight = engine.TensorBroadcastTo(
                engine.TensorSlice(weights, new[] { 0, tap }, new[] { count, 1 }), new[] { count, outputLength });
            var shifted = engine.TensorSlice(padded, new[] { 0, tap * dilation }, new[] { count, outputLength });
            output = engine.TensorAdd(output, engine.TensorMultiply(tapWeight, shifted));
        }

        return output;
    }

    private void ValidateSequenceInput(Tensor<T> sequences, Vector<T>? labels)
    {
        if (sequences is null)
        {
            throw new ArgumentNullException(nameof(sequences));
        }

        if (sequences.Shape.Length < 2)
        {
            throw new ArgumentException("Sequences must be at least 2D [samples, sequence_length].");
        }

        if (_isFitted && sequences.Shape[1] != SequenceLength)
        {
            throw new ArgumentException($"Expected sequence length {SequenceLength}, got {sequences.Shape[1]}.");
        }

        if (labels is not null && labels.Length != sequences.Shape[0])
        {
            throw new ArgumentException("Number of labels must match number of samples.");
        }
    }
}
