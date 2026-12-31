using AiDotNet.Tensors.Engines;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.NeuralNetwork;

/// <summary>
/// Implements AnoGAN (Anomaly Detection with Generative Adversarial Networks).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> AnoGAN trains a GAN to generate normal data, then detects
/// anomalies by finding the latent code that best reconstructs a query point.
/// Points that cannot be well-reconstructed are anomalies.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Train a GAN (Generator + Discriminator) on normal data
/// 2. For anomaly scoring, find z that minimizes reconstruction error
/// 3. Anomaly score combines reconstruction loss and discriminator feature loss
/// </para>
/// <para>
/// <b>When to use:</b>
/// - Image anomaly detection
/// - When you have only normal examples for training
/// - High-dimensional data where reconstruction quality matters
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Latent dimensions: 64
/// - Hidden dimensions: 128
/// - Epochs: 100
/// - Learning rate: 0.0002
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// Reference: Schlegl, T., Seeböck, P., Waldstein, S. M., Schmidt-Erfurth, U., and Langs, G. (2017).
/// "Unsupervised Anomaly Detection with Generative Adversarial Networks." IPMI.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.GAN)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Unsupervised Anomaly Detection with Generative Adversarial Networks", "https://doi.org/10.1007/978-3-319-59050-9_12", Year = 2017, Authors = "Thomas Schlegl, Philipp Seeböck, Sebastian M. Waldstein, Ursula Schmidt-Erfurth, Georg Langs")]
public partial class AnoGANDetector<T> : AnomalyDetectorBase<T>
{
    private readonly int _latentDim;
    private readonly int _hiddenDim;
    private readonly int _epochs;
    private readonly double _learningRate;
    private readonly int _inferenceSteps;

    // Generator weights
    [AiDotNet.Attributes.TrainableParameter]
    private Matrix<T>? _genW1;
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T>? _genB1;
    [AiDotNet.Attributes.TrainableParameter]
    private Matrix<T>? _genW2;
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T>? _genB2;
    [AiDotNet.Attributes.TrainableParameter]
    private Matrix<T>? _genW3;
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T>? _genB3;

    // Discriminator weights
    [AiDotNet.Attributes.TrainableParameter]
    private Matrix<T>? _discW1;
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T>? _discB1;
    [AiDotNet.Attributes.TrainableParameter]
    private Matrix<T>? _discW2;
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T>? _discB2;
    [AiDotNet.Attributes.TrainableParameter]
    private Matrix<T>? _discW3;
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T>? _discB3;

    private int _inputDim;

    // Latent codes every query's search starts from (the score is the best over them)
    private const int LatentRestarts = 8;

    // Per-feature scaling into [-1, 1]: _dataMeans holds each feature's center (max + min) / 2 and _dataStds its
    // half-range (max - min) / 2 (the names are kept for saved models).
    [Buffer]
    private Vector<T>? _dataMeans;
    [Buffer]
    private Vector<T>? _dataStds;

    /// <summary>
    /// Gets the latent dimensions.
    /// </summary>
    public int LatentDim => _latentDim;

    /// <summary>
    /// Gets the hidden dimensions.
    /// </summary>
    public int HiddenDim => _hiddenDim;

    /// <summary>
    /// Creates a new AnoGAN anomaly detector.
    /// </summary>
    /// <param name="latentDim">Dimensions of latent space. Default is 64.</param>
    /// <param name="hiddenDim">Dimensions of hidden layers. Default is 128.</param>
    /// <param name="epochs">Number of training epochs. Default is 100.</param>
    /// <param name="learningRate">
    /// Learning rate of the Adam optimizer both networks train with (DCGAN's, Radford et al. 2016: beta1 0.5,
    /// beta2 0.999). Default is DCGAN's 0.0002.
    /// </param>
    /// <param name="inferenceSteps">
    /// Gradient steps of the latent search from each of the fixed restart codes during scoring. Default is 100.
    /// </param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    /// <param name="discriminationWeight">
    /// λ of the anomaly score (Schlegl et al. 2017, eq. 4-5): L(z) = (1 - λ) Σ|x - G(z)| + λ Σ|f(x) - f(G(z))|, the
    /// weight of the discrimination loss against the residual loss. Default is the paper's 0.1. Must be in [0, 1].
    /// </param>
    public AnoGANDetector(int latentDim = 64, int hiddenDim = 128, int epochs = 100,
        double learningRate = 0.0002, int inferenceSteps = 100,
        double contamination = 0.1, int randomSeed = 42, double discriminationWeight = 0.1)
        : base(contamination, randomSeed)
    {
        if (double.IsNaN(discriminationWeight) || discriminationWeight < 0 || discriminationWeight > 1)
        {
            throw new ArgumentOutOfRangeException(nameof(discriminationWeight),
                "The discrimination weight λ must be in [0, 1]. The paper uses 0.1.");
        }

        if (latentDim < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(latentDim),
                "Latent dimensions must be at least 1. Recommended is 64.");
        }

        if (hiddenDim < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(hiddenDim),
                "Hidden dimensions must be at least 1. Recommended is 128.");
        }

        if (epochs < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(epochs),
                "Epochs must be at least 1. Recommended is 100.");
        }

        if (inferenceSteps < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(inferenceSteps),
                "Inference steps must be at least 1. Recommended is 100.");
        }

        if (learningRate <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(learningRate),
                "Learning rate must be positive. Recommended is 0.0002.");
        }

        _latentDim = latentDim;
        _hiddenDim = hiddenDim;
        _epochs = epochs;
        _learningRate = learningRate;
        _inferenceSteps = inferenceSteps;
        _discriminationWeight = discriminationWeight;
    }

    /// <summary>
    /// Gets λ, the weight of the discrimination loss in the anomaly score (1 - λ weights the residual loss).
    /// </summary>
    public double DiscriminationWeight => _discriminationWeight;

    private readonly double _discriminationWeight;

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);
        _ = AnomalyTensorOps.ToFiniteDoubles(AnomalyTensorOps.ToTensor(X), nameof(X));

        int n = X.Rows;
        _inputDim = X.Columns;

        // Normalize data
        var (normalizedData, means, stds) = NormalizeData(X);
        _dataMeans = means;
        _dataStds = stds;

        // Initialize weights
        InitializeWeights();

        // Train GAN
        TrainGAN(normalizedData);

        // Calculate scores for training data
        var trainingScores = ScoreAnomaliesInternal(X);
        SetThresholdFromContamination(trainingScores);

        _isFitted = true;
    }

    private (Matrix<T> normalized, Vector<T> means, Vector<T> stds) NormalizeData(Matrix<T> data)
    {
        // Per-feature min-max scaling into the generator's tanh range [-1, 1], as DCGAN (which AnoGAN, Schlegl et al.
        // 2017, trains with) scales its data: (x - center) / halfRange with center = (max + min) / 2 and
        // halfRange = (max - min) / 2 (below 1e-10 replaced by 1). Standardizing instead put about a third of normal
        // values outside [-1, 1], where no latent code can reach them, so a normal row's score grew with its spread.
        var engine = Engine;
        var values = AnomalyTensorOps.ToTensor(data);
        var axis0 = new[] { 0 };
        var max = engine.ReduceMax(values, axis0, keepDims: false, out _);
        var min = engine.TensorNegate(engine.ReduceMax(engine.TensorNegate(values), axis0, keepDims: false, out _));
        var half = NumOps.FromDouble(0.5);
        var center = engine.TensorMultiplyScalar(engine.TensorAdd(max, min), half);
        var halfRange = engine.TensorMultiplyScalar(engine.TensorSubtract(max, min), half);
        var tiny = engine.TensorLessThan(halfRange, NumOps.FromDouble(1e-10));
        var scales = engine.TensorWhere(tiny, Tensor<T>.CreateOnes(new[] { data.Columns }), halfRange);
        var normalized = AnomalyTensorOps.DivideRow(AnomalyTensorOps.SubtractRow(values, center), scales);
        return (normalized.ToMatrix(), center.ToVector(), scales.ToVector());
    }

    /// <inheritdoc/>
    /// <remarks>Allocates the weights with the restored input width so the saved parameter values can be loaded into a fresh instance.</remarks>
    protected override void PrepareFittedShapesForRestore()
    {
        if (_inputDim > 0 && _genW1 is null)
        {
            InitializeWeights();
        }
    }

    private void InitializeWeights()
    {
        // Generator: z -> hidden1 -> hidden2 -> output
        double genScale1 = Math.Sqrt(2.0 / (_latentDim + _hiddenDim));
        double genScale2 = Math.Sqrt(2.0 / (_hiddenDim + _hiddenDim));
        double genScale3 = Math.Sqrt(2.0 / (_hiddenDim + _inputDim));

        _genW1 = InitializeMatrix(_latentDim, _hiddenDim, genScale1);
        _genB1 = new Vector<T>(_hiddenDim);
        _genW2 = InitializeMatrix(_hiddenDim, _hiddenDim, genScale2);
        _genB2 = new Vector<T>(_hiddenDim);
        _genW3 = InitializeMatrix(_hiddenDim, _inputDim, genScale3);
        _genB3 = new Vector<T>(_inputDim);

        // Discriminator: input -> hidden1 -> hidden2 -> 1
        double discScale1 = Math.Sqrt(2.0 / (_inputDim + _hiddenDim));
        double discScale2 = Math.Sqrt(2.0 / (_hiddenDim + _hiddenDim));
        double discScale3 = Math.Sqrt(2.0 / (_hiddenDim + 1));

        _discW1 = InitializeMatrix(_inputDim, _hiddenDim, discScale1);
        _discB1 = new Vector<T>(_hiddenDim);
        _discW2 = InitializeMatrix(_hiddenDim, _hiddenDim, discScale2);
        _discB2 = new Vector<T>(_hiddenDim);
        _discW3 = InitializeMatrix(_hiddenDim, 1, discScale3);
        _discB3 = new Vector<T>(1);
    }

    private Matrix<T> InitializeMatrix(int rows, int cols, double scale)
    {
        var matrix = new Matrix<T>(rows, cols);
        SeededNoiseTensors.WriteStandardNormal(matrix.AsWritableSpan(), _random, scale);
        return matrix;
    }

    private static readonly int[] Axis0 = { 0 };
    private static readonly int[] Axis1 = { 1 };

    private void TrainGAN(Matrix<T> data)
    {
        int n = data.Rows;
        int batchSize = Math.Min(32, n);
        var values = AnomalyTensorOps.ToTensor(data);
        var valuesSpan = values.AsSpan();
        T lr = NumOps.FromDouble(_learningRate);
        var w = LoadWeights();
        // DCGAN trains both networks with Adam; a plain gradient step at Adam's 0.0002 barely moved the weights.
        w.Moments = new AdamMoments();

        var discPair = new Tensor<T>(new[] { 2, _inputDim });
        var zRow = new Tensor<T>(new[] { 1, _latentDim });

        for (int epoch = 0; epoch < _epochs; epoch++)
        {
            var indices = Enumerable.Range(0, n).OrderBy(_ => _random.NextDouble()).ToArray();

            for (int batch = 0; batch < n; batch += batchSize)
            {
                int actualBatchSize = Math.Min(batchSize, n - batch);

                // Train Discriminator: one SGD step per sample (real row, then a fake row generated from a
                // fresh latent code). The generator does not change during this phase, so the fakes are
                // generated together from latent codes drawn in sample order.
                var (_, _, fakeBatch) = Generate(w, SampleLatent(actualBatchSize));
                var fakeSpan = fakeBatch.AsSpan();
                for (int b = 0; b < actualBatchSize; b++)
                {
                    var pairSpan = discPair.AsWritableSpan();
                    valuesSpan.Slice(indices[batch + b] * _inputDim, _inputDim).CopyTo(pairSpan.Slice(0, _inputDim));
                    fakeSpan.Slice(b * _inputDim, _inputDim).CopyTo(pairSpan.Slice(_inputDim, _inputDim));
                    UpdateDiscriminatorPair(w, discPair, lr);
                }

                // Train Generator: one SGD step per sample, latent codes drawn in sample order
                var latentBatch = SampleLatent(actualBatchSize);
                var latentSpan = latentBatch.AsSpan();
                for (int b = 0; b < actualBatchSize; b++)
                {
                    latentSpan.Slice(b * _latentDim, _latentDim).CopyTo(zRow.AsWritableSpan());
                    UpdateGenerator(w, zRow, lr);
                }
            }
        }

        StoreWeights(w);
    }

    // The generator and discriminator weights as tensors. Training and the latent search run on one such copy,
    // taken from the [TrainableParameter] matrices once per Fit or scoring call; training writes it back once at
    // the end. Converting every weight to and from a Matrix on every per-sample SGD step was most of Fit's time.
    private sealed class Weights
    {
        public Tensor<T> GenW1 = null!, GenB1 = null!, GenW2 = null!, GenB2 = null!, GenW3 = null!, GenB3 = null!;
        public Tensor<T> DiscW1 = null!, DiscB1 = null!, DiscW2 = null!, DiscB2 = null!, DiscW3 = null!, DiscB3 = null!;

        /// <summary>The optimizer state of a training run, or null for a plain gradient step.</summary>
        public AdamMoments? Moments;
    }

    // DCGAN's optimizer (Radford et al. 2016, sec. 4), which AnoGAN (Schlegl et al. 2017) trains its GAN with:
    // Adam with beta1 0.5 (instead of 0.9, which oscillated) and beta2 0.999.
    private const double AdamBeta1 = 0.5, AdamBeta2 = 0.999, AdamEpsilon = 1e-8;

    // Adam's first and second moments for each weight tensor, in the order GenW1..GenB3 (slots 0-5) then
    // DiscW1..DiscB3 (slots 6-11), and each network's step count (torch.optim.Adam keeps one per optimizer).
    private sealed class AdamMoments
    {
        public readonly Tensor<T>?[] First = new Tensor<T>?[12];
        public readonly Tensor<T>?[] Second = new Tensor<T>?[12];
        public int GeneratorSteps;
        public int DiscriminatorSteps;
    }

    private Weights LoadWeights()
    {
        if (_genW1 == null || _genB1 == null || _genW2 == null || _genB2 == null || _genW3 == null || _genB3 == null)
        {
            throw new InvalidOperationException("Generator weights not initialized.");
        }

        if (_discW1 == null || _discB1 == null || _discW2 == null || _discB2 == null || _discW3 == null || _discB3 == null)
        {
            throw new InvalidOperationException("Discriminator weights not initialized.");
        }

        return new Weights
        {
            GenW1 = Tensor<T>.FromMatrix(_genW1),
            GenB1 = _genB1.AsTensor(),
            GenW2 = Tensor<T>.FromMatrix(_genW2),
            GenB2 = _genB2.AsTensor(),
            GenW3 = Tensor<T>.FromMatrix(_genW3),
            GenB3 = _genB3.AsTensor(),
            DiscW1 = Tensor<T>.FromMatrix(_discW1),
            DiscB1 = _discB1.AsTensor(),
            DiscW2 = Tensor<T>.FromMatrix(_discW2),
            DiscB2 = _discB2.AsTensor(),
            DiscW3 = Tensor<T>.FromMatrix(_discW3),
            DiscB3 = _discB3.AsTensor(),
        };
    }

    private void StoreWeights(Weights w)
    {
        _genW1 = w.GenW1.ToMatrix(); _genB1 = w.GenB1.ToVector();
        _genW2 = w.GenW2.ToMatrix(); _genB2 = w.GenB2.ToVector();
        _genW3 = w.GenW3.ToMatrix(); _genB3 = w.GenB3.ToVector();
        _discW1 = w.DiscW1.ToMatrix(); _discB1 = w.DiscB1.ToVector();
        _discW2 = w.DiscW2.ToMatrix(); _discB2 = w.DiscB2.ToVector();
        _discW3 = w.DiscW3.ToMatrix(); _discB3 = w.DiscB3.ToVector();
    }

    // [rows, latentDim] standard normal latent codes from the model's shared random stream.
    private Tensor<T> SampleLatent(int rows) => SampleLatent(_random, rows);

    /// <summary>
    /// Draws a latent code from the standard normal using <paramref name="rng"/>.
    /// </summary>
    /// <remarks>
    /// Training draws from the model's shared <c>_random</c>, where advancing the stream across
    /// steps is the point. INFERENCE must not: Schlegl et al. (2017) start the latent search from a
    /// random z and refine it by backpropagation, so the restart is part of the algorithm, but a
    /// detector constructed with an explicit <c>randomSeed</c> promises reproducible scores. Drawing
    /// the query-time restart from the shared stream broke that promise silently -
    /// <c>Predict_ShouldBeDeterministic</c> and <c>Clone_ShouldProduceSameScores</c> both failed
    /// because a second call to the same model on the same input resumed the stream further along.
    /// </remarks>
    private Tensor<T> SampleLatent(Random rng, int rows)
    {
        // One latent code per row, drawn in row order (latent unit by latent unit within a row)
        var codes = new Tensor<T>[rows];
        for (int r = 0; r < rows; r++)
        {
            codes[r] = SampleLatent(rng).AsTensor();
        }

        return Engine.TensorStack(codes, 0);
    }

    /// <summary>
    /// Draws one latent code from the standard normal using <paramref name="rng"/>.
    /// </summary>
    private Vector<T> SampleLatent(Random rng)
    {
        var z = SeededNoiseTensors.StandardNormalVector<T>(_latentDim, rng);
        return z;
    }

    private const double LeakySlope = 0.2;
    private const double LatentLearningRate = 0.1;
    private const double LatentRegularization = 0.001;

    // Batched generator: h1 = LeakyReLU(z genW1 + genB1), h2 = LeakyReLU(h1 genW2 + genB2),
    // output = tanh(h2 genW3 + genB3).
    private (Tensor<T> h1, Tensor<T> h2, Tensor<T> output) Generate(Weights w, Tensor<T> z)
    {
        var engine = Engine;
        T leakyAlpha = NumOps.FromDouble(LeakySlope);
        var h1 = engine.LeakyReLU(Affine(z, w.GenW1, w.GenB1), leakyAlpha);
        var h2 = engine.LeakyReLU(Affine(h1, w.GenW2, w.GenB2), leakyAlpha);
        var output = engine.Tanh(Affine(h2, w.GenW3, w.GenB3));
        return (h1, h2, output);
    }

    // Batched discriminator: h1 = LeakyReLU(x discW1 + discB1), h2 = LeakyReLU(h1 discW2 + discB2) (the
    // features), output = sigmoid(h2 discW3 + discB3) = 1 / (1 + exp(-pre)), [rows, 1].
    private (Tensor<T> h1, Tensor<T> h2, Tensor<T> output) Discriminate(Weights w, Tensor<T> x)
    {
        var engine = Engine;
        T leakyAlpha = NumOps.FromDouble(LeakySlope);
        var h1 = engine.LeakyReLU(Affine(x, w.DiscW1, w.DiscB1), leakyAlpha);
        var h2 = engine.LeakyReLU(Affine(h1, w.DiscW2, w.DiscB2), leakyAlpha);
        var output = engine.TensorReciprocal(engine.TensorAddScalar(
            engine.TensorExp(engine.TensorNegate(Affine(h2, w.DiscW3, w.DiscB3))), NumOps.One));
        return (h1, h2, output);
    }

#if NET5_0_OR_GREATER
    private static Span<double> AsDoubleSpan(Span<T> span)
        => System.Runtime.InteropServices.MemoryMarshal.CreateSpan(
            ref System.Runtime.CompilerServices.Unsafe.As<T, double>(
                ref System.Runtime.InteropServices.MemoryMarshal.GetReference(span)),
            span.Length);

    private static ReadOnlySpan<double> AsReadOnlyDoubleSpan(ReadOnlySpan<T> span)
        => System.Runtime.InteropServices.MemoryMarshal.CreateReadOnlySpan(
            ref System.Runtime.CompilerServices.Unsafe.As<T, double>(
                ref System.Runtime.InteropServices.MemoryMarshal.GetReference(span)),
            span.Length);
#endif

    // input W + b (bias added in-place to each row of the freshly allocated MatMul output)
    [AiDotNet.Attributes.ScalarKernel("In-place row bias addition on freshly allocated MatMul output")]
    private Tensor<T> Affine(Tensor<T> input, Tensor<T> weights, Tensor<T> bias)
    {
        var result = Engine.TensorMatMul(input, weights);
        int rows = result.Shape[0];
        int cols = result.Shape[1];
        var dst = result.AsWritableSpan();
        var b = bias.AsSpan();
#if NET5_0_OR_GREATER
        if (typeof(T) == typeof(double))
        {
            var dstD = AsDoubleSpan(dst);
            var bD = AsReadOnlyDoubleSpan(b);
            for (int r = 0; r < rows; r++)
            {
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                    dstD[rowOff + c] += bD[c];
            }
            return result;
        }
#endif
        for (int r = 0; r < rows; r++)
        {
            int rowOff = r * cols;
            for (int c = 0; c < cols; c++)
                dst[rowOff + c] = NumOps.Add(dst[rowOff + c], b[c]);
        }
        return result;
    }

    // Fused in-place LeakyReLU derivative: grad *= (activation < 0 ? 0.2 : 1.0).
    [AiDotNet.Attributes.ScalarKernel("In-place fused LeakyReLU backward pass")]
    private Tensor<T> ApplyLeakySlopeInPlace(Tensor<T> grad, Tensor<T> activation)
    {
        var g = grad.AsWritableSpan();
        var a = activation.AsSpan();
#if NET5_0_OR_GREATER
        if (typeof(T) == typeof(double))
        {
            var gD = AsDoubleSpan(g);
            var aD = AsReadOnlyDoubleSpan(a);
            for (int i = 0; i < gD.Length; i++)
            {
                if (aD[i] < 0.0) gD[i] *= LeakySlope;
            }
            return grad;
        }
#endif
        T alpha = NumOps.FromDouble(LeakySlope);
        T zero = NumOps.Zero;
        for (int i = 0; i < g.Length; i++)
        {
            if (NumOps.LessThan(a[i], zero)) g[i] = NumOps.Multiply(g[i], alpha);
        }
        return grad;
    }

    // One in-place update of the weight tensor in a slot (see AdamMoments): Adam (torch.optim.Adam) when the weights carry
    // optimizer moments, as training's do, otherwise weights - lr * gradients.
    [AiDotNet.Attributes.ScalarKernel("In-place fused Adam/SGD parameter update")]
    private Tensor<T> Step(Weights w, int slot, int step, Tensor<T> weights, Tensor<T> gradients, T lr)
    {
        if (w.Moments is not { } moments)
        {
            var wSpan = weights.AsWritableSpan();
            var gSpan = gradients.AsSpan();
#if NET5_0_OR_GREATER
            if (typeof(T) == typeof(double))
            {
                double lrD = NumOps.ToDouble(lr);
                var wD = AsDoubleSpan(wSpan);
                var gD = AsReadOnlyDoubleSpan(gSpan);
                for (int i = 0; i < wD.Length; i++) wD[i] -= lrD * gD[i];
                return weights;
            }
#endif
            for (int i = 0; i < wSpan.Length; i++)
                wSpan[i] = NumOps.Subtract(wSpan[i], NumOps.Multiply(gSpan[i], lr));
            return weights;
        }

        var first = moments.First[slot];
        var second = moments.Second[slot];
        bool isFirstStep = first is null || second is null;
        if (isFirstStep)
        {
            first = new Tensor<T>(weights.Shape.ToArray());
            second = new Tensor<T>(weights.Shape.ToArray());
            moments.First[slot] = first;
            moments.Second[slot] = second;
        }

        double invFirstCorr = 1.0 / (1.0 - Math.Pow(AdamBeta1, step));
        double invSecondCorr = 1.0 / (1.0 - Math.Pow(AdamBeta2, step));
        double oneMinusB1 = 1.0 - AdamBeta1;
        double oneMinusB2 = 1.0 - AdamBeta2;
        double lrVal = NumOps.ToDouble(lr);

        var wS = weights.AsWritableSpan();
        var gS = gradients.AsSpan();
        var mS = first!.AsWritableSpan();
        var vS = second!.AsWritableSpan();

#if NET5_0_OR_GREATER
        if (typeof(T) == typeof(double))
        {
            var wD = AsDoubleSpan(wS);
            var gD = AsReadOnlyDoubleSpan(gS);
            var mD = AsDoubleSpan(mS);
            var vD = AsDoubleSpan(vS);
            for (int i = 0; i < wD.Length; i++)
            {
                double g = gD[i];
                double m = isFirstStep ? oneMinusB1 * g : AdamBeta1 * mD[i] + oneMinusB1 * g;
                double v = isFirstStep ? oneMinusB2 * g * g : AdamBeta2 * vD[i] + oneMinusB2 * g * g;
                mD[i] = m;
                vD[i] = v;
                double mHat = m * invFirstCorr;
                double vHat = v * invSecondCorr;
                wD[i] -= lrVal * (mHat / (Math.Sqrt(vHat) + AdamEpsilon));
            }
            return weights;
        }
#endif
        for (int i = 0; i < wS.Length; i++)
        {
            double g = NumOps.ToDouble(gS[i]);
            double m = isFirstStep ? oneMinusB1 * g : AdamBeta1 * NumOps.ToDouble(mS[i]) + oneMinusB1 * g;
            double v = isFirstStep ? oneMinusB2 * g * g : AdamBeta2 * NumOps.ToDouble(vS[i]) + oneMinusB2 * g * g;
            mS[i] = NumOps.FromDouble(m);
            vS[i] = NumOps.FromDouble(v);
            double mHat = m * invFirstCorr;
            double vHat = v * invSecondCorr;
            wS[i] = NumOps.FromDouble(NumOps.ToDouble(wS[i]) - lrVal * (mHat / (Math.Sqrt(vHat) + AdamEpsilon)));
        }

        return weights;
    }

    private void UpdateDiscriminator(Weights w, Tensor<T> realData, Tensor<T> fakeData, T lr)
    {
        var pair = Engine.TensorConcatenate(new[] { realData, fakeData }, 0);
        UpdateDiscriminatorPair(w, pair, lr);
    }

    private void UpdateDiscriminatorPair(Weights w, Tensor<T> pairData, T lr)
    {
        // Forward pass for [real; fake] in one batched call
        var (h1, h2, pairOut) = Discriminate(w, pairData);

        // Binary cross-entropy gradients: dRealOut = realOut - 1, dFakeOut = fakeOut
        var dOutSpan = pairOut.AsWritableSpan();
        dOutSpan[0] = NumOps.Subtract(dOutSpan[0], NumOps.One);

        BackpropDiscriminator(w, pairData, h1, h2, pairOut, lr);
    }

    // Gradients of the discriminator output (seed dOut, [rows, 1]) computed with the current weights,
    // then one optimizer step (Step) for every layer.
    private void BackpropDiscriminator(Weights w, Tensor<T> x, Tensor<T> h1, Tensor<T> h2, Tensor<T> dOut, T lr)
    {
        var engine = Engine;

        // === Phase 1: Compute ALL gradients using original weights ===
        var dH2 = ApplyLeakySlopeInPlace(engine.TensorMatMul(dOut, engine.TensorTranspose(w.DiscW3)), h2);
        var dH1 = ApplyLeakySlopeInPlace(engine.TensorMatMul(dH2, engine.TensorTranspose(w.DiscW2)), h1);

        // === Phase 2: Compute weight gradients and apply updates ===
        int step = w.Moments is { } moments ? ++moments.DiscriminatorSteps : 0;
        w.DiscW3 = Step(w, 10, step, w.DiscW3, engine.TensorMatMul(engine.TensorTranspose(h2), dOut), lr);
        w.DiscB3 = Step(w, 11, step, w.DiscB3, engine.ReduceSum(dOut, Axis0, false), lr);
        w.DiscW2 = Step(w, 8, step, w.DiscW2, engine.TensorMatMul(engine.TensorTranspose(h1), dH2), lr);
        w.DiscB2 = Step(w, 9, step, w.DiscB2, engine.ReduceSum(dH2, Axis0, false), lr);
        w.DiscW1 = Step(w, 6, step, w.DiscW1, engine.TensorMatMul(engine.TensorTranspose(x), dH1), lr);
        w.DiscB1 = Step(w, 7, step, w.DiscB1, engine.ReduceSum(dH1, Axis0, false), lr);
    }

    [AiDotNet.Attributes.ScalarKernel("In-place scalar subtract 1 on [1,1] generator output gradient")]
    private void UpdateGenerator(Weights w, Tensor<T> z, T lr)
    {
        // Forward pass through generator with cache
        var (h1, h2, fakeData) = Generate(w, z);

        // Forward pass through discriminator
        var (discH1, discH2, fakeOut) = Discriminate(w, fakeData);

        // Generator wants discriminator to output 1 for fake
        var dOutSpan = fakeOut.AsWritableSpan();
        for (int i = 0; i < dOutSpan.Length; i++)
            dOutSpan[i] = NumOps.Subtract(dOutSpan[i], NumOps.One);

        // Backprop through discriminator to get gradient w.r.t. fakeData
        var dFakeData = DiscriminatorInputGradient(w, discH1, discH2,
            Engine.TensorMatMul(fakeOut, Engine.TensorTranspose(w.DiscW3)));

        // Backprop through generator
        BackpropGenerator(w, z, h1, h2, fakeData, dFakeData, lr);
    }

    // Gradients of the generator output (seed dOutput through the tanh) computed with the current weights,
    // then one optimizer step (Step) for every layer.
    private void BackpropGenerator(Weights w, Tensor<T> z, Tensor<T> h1, Tensor<T> h2, Tensor<T> output, Tensor<T> dOutput, T lr)
    {
        var engine = Engine;

        // === Phase 1: Compute ALL gradients using original weights ===
        var dOutputPre = ApplyTanhGradientInPlace(output, dOutput);
        var dH2 = ApplyLeakySlopeInPlace(engine.TensorMatMul(dOutputPre, engine.TensorTranspose(w.GenW3)), h2);
        var dH1 = ApplyLeakySlopeInPlace(engine.TensorMatMul(dH2, engine.TensorTranspose(w.GenW2)), h1);

        // === Phase 2: Compute weight gradients and apply updates ===
        int step = w.Moments is { } moments ? ++moments.GeneratorSteps : 0;
        w.GenW3 = Step(w, 4, step, w.GenW3, engine.TensorMatMul(engine.TensorTranspose(h2), dOutputPre), lr);
        w.GenB3 = Step(w, 5, step, w.GenB3, engine.ReduceSum(dOutputPre, Axis0, false), lr);
        w.GenW2 = Step(w, 2, step, w.GenW2, engine.TensorMatMul(engine.TensorTranspose(h1), dH2), lr);
        w.GenB2 = Step(w, 3, step, w.GenB2, engine.ReduceSum(dH2, Axis0, false), lr);
        w.GenW1 = Step(w, 0, step, w.GenW1, engine.TensorMatMul(engine.TensorTranspose(z), dH1), lr);
        w.GenB1 = Step(w, 1, step, w.GenB1, engine.ReduceSum(dH1, Axis0, false), lr);
    }

    // Gradient through the tanh output layer in-place on dOutput: dOutput *= (1 - output^2).
    [AiDotNet.Attributes.ScalarKernel("In-place fused tanh backward pass")]
    private Tensor<T> ApplyTanhGradientInPlace(Tensor<T> output, Tensor<T> dOutput)
    {
        var o = output.AsSpan();
        var d = dOutput.AsWritableSpan();
#if NET5_0_OR_GREATER
        if (typeof(T) == typeof(double))
        {
            var oD = AsReadOnlyDoubleSpan(o);
            var dD = AsDoubleSpan(d);
            for (int i = 0; i < dD.Length; i++)
            {
                double v = oD[i];
                dD[i] *= 1.0 - v * v;
            }
            return dOutput;
        }
#endif
        T one = NumOps.One;
        for (int i = 0; i < d.Length; i++)
        {
            T v = o[i];
            d[i] = NumOps.Multiply(d[i], NumOps.Subtract(one, NumOps.Multiply(v, v)));
        }
        return dOutput;
    }

    /// <summary>
    /// Gradient of a loss w.r.t. the generator input z, given its gradient <paramref name="dOutput"/> w.r.t.
    /// the generator output: h1 = LeakyReLU(z·W1+b1), h2 = LeakyReLU(h1·W2+b2), out = tanh(h2·W3+b3).
    /// </summary>
    private Tensor<T> GeneratorInputGradient(Tensor<T> genW1T, Tensor<T> genW2T, Tensor<T> genW3T, Tensor<T> h1, Tensor<T> h2, Tensor<T> output, Tensor<T> dOutput)
    {
        var engine = Engine;
        var dPre3 = ApplyTanhGradientInPlace(output, dOutput);
        var dH2 = ApplyLeakySlopeInPlace(engine.TensorMatMul(dPre3, genW3T), h2);
        var dH1 = ApplyLeakySlopeInPlace(engine.TensorMatMul(dH2, genW2T), h1);
        return engine.TensorMatMul(dH1, genW1T);
    }

    /// <summary>
    /// Gradient w.r.t. the discriminator input, given the gradient <paramref name="dH2Seed"/> w.r.t. the
    /// post-activation features h2 (LeakyReLU derivatives on h2 and h1, then through W2 and W1).
    /// </summary>
    private Tensor<T> DiscriminatorInputGradient(Weights w, Tensor<T> h1, Tensor<T> h2, Tensor<T> dH2Seed)
        => DiscriminatorInputGradient(Engine.TensorTranspose(w.DiscW1), Engine.TensorTranspose(w.DiscW2), h1, h2, dH2Seed);

    private Tensor<T> DiscriminatorInputGradient(Tensor<T> discW1T, Tensor<T> discW2T, Tensor<T> h1, Tensor<T> h2, Tensor<T> dH2Seed)
    {
        var engine = Engine;
        var dH2 = ApplyLeakySlopeInPlace(dH2Seed, h2);
        var dH1 = ApplyLeakySlopeInPlace(engine.TensorMatMul(dH2, discW2T), h1);
        return engine.TensorMatMul(dH1, discW1T);
    }

    /// <inheritdoc/>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        return ScoreAnomaliesInternal(X);
    }

    private Vector<T> ScoreAnomaliesInternal(Matrix<T> X)
    {
        ValidateInput(X);
        _ = AnomalyTensorOps.ToFiniteDoubles(AnomalyTensorOps.ToTensor(X), nameof(X));

        if (X.Columns != _inputDim)
        {
            throw new ArgumentException(
                $"Input has {X.Columns} features but model was trained on {_inputDim} features.",
                nameof(X));
        }

        var dataMeans = _dataMeans;
        var dataStds = _dataStds;
        if (dataMeans == null || dataStds == null)
        {
            throw new InvalidOperationException("Model not properly fitted. Normalization parameters missing.");
        }

        var x = AnomalyTensorOps.DivideRow(
            AnomalyTensorOps.SubtractRow(AnomalyTensorOps.ToTensor(X), dataMeans.AsTensor()), dataStds.AsTensor());

        // The latent search starts every row from the same LatentRestarts codes, drawn from a scoring-local RNG
        // seeded with the model's seed (the shared _random, the training stream, is untouched). A row's score
        // therefore depends only on the row and the fitted model, not on its position in X or on the other
        // rows. Query rows are searched in bounded blocks so only [block, width] activations are live at once.
        var restarts = SampleLatent(RandomHelper.CreateSeededRandom(_randomSeed), LatentRestarts);
        var w = LoadWeights();
        long perRow = 4L * LatentRestarts * (_inputDim + _latentDim + _hiddenDim);
        return AnomalyTensorOps.MapRowBlocks(x, perRow, block => ScoreBlock(w, block, restarts)).ToVector();
    }

    // Latent search (Schlegl et al. 2017, section 2.2) for one block of normalized query rows from every restart code.
    // The search descends L(z) = (1 - λ) Σ|x - G(z)| + λ Σ|f(x) - f(G(z))| (eq. 3-4: the L1 residual and
    // discrimination losses), and the score is A(x) = L(z_Γ), the loss at the code the last step reaches (eq. 5). With
    // several restart codes the score is the restart whose final code fits best. The search used to descend squared L2
    // terms weighted 1 and 0.1 and to score with the lowest loss seen at any step.
    private Tensor<T> ScoreBlock(Weights w, Tensor<T> rows, Tensor<T> restarts)
    {
        var engine = Engine;
        int queries = rows.Shape[0];
        int restartCount = restarts.Shape[0];
        var x = engine.TensorRepeatInterleave(rows, restartCount, 0);
        var z = engine.TensorTile(restarts, new[] { queries, 1 });

        T residualWeight = NumOps.FromDouble(1.0 - _discriminationWeight);
        T discriminationWeight = NumOps.FromDouble(_discriminationWeight);

        // Pre-transpose fixed weights once for all inference steps.
        var discW1T = engine.TensorTranspose(w.DiscW1);
        var discW2T = engine.TensorTranspose(w.DiscW2);
        var genW1T = engine.TensorTranspose(w.GenW1);
        var genW2T = engine.TensorTranspose(w.GenW2);
        var genW3T = engine.TensorTranspose(w.GenW3);

        // Discriminator features of the real input are constant across steps (x is fixed).
        var (_, featReal, _) = Discriminate(w, x);
        var featRealSpan = featReal.AsSpan();
        var xSpan = x.AsSpan();
        double resW = 1.0 - _discriminationWeight;
        double discW = _discriminationWeight;
        var dFeatBuf = new Tensor<T>(featReal.Shape.ToArray());

        for (int step = 0; step < _inferenceSteps; step++)
        {
            // Forward with cached activations for the analytic backward pass.
            var (gH1, gH2, xGen) = Generate(w, z);
            var (discH1, featGen, _) = Discriminate(w, xGen);

            // Subgradient of L in ONE backward pass: d/dxGen of (1 - λ) Σ|xGen - x| is (1 - λ) sign(xGen - x), and the
            // discrimination term's (λ sign(featGen - featReal)) flows back through the discriminator's hidden
            // layers to xGen.
            FillWeightedSignDiff(featGen.AsSpan(), featRealSpan, discW, dFeatBuf.AsWritableSpan());
            var dxGen = DiscriminatorInputGradient(discW1T, discW2T, discH1, featGen, dFeatBuf);
            AddWeightedSignDiffInPlace(xGen.AsSpan(), xSpan, resW, dxGen.AsWritableSpan());

            // Backprop dxGen through the generator to obtain dL/dz.
            var dz = GeneratorInputGradient(genW1T, genW2T, genW3T, gH1, gH2, xGen, dxGen);

            // Gradient descent on z with L2 regularization in-place.
            UpdateLatentInPlace(z.AsWritableSpan(), dz.AsSpan(), LatentLearningRate, LatentRegularization);
        }

        // A(x) = L(z_Γ): the loss at the final code.
        var loss = AnomalyLoss(w, x, z, featReal, residualWeight, discriminationWeight);
        return engine.TensorAmin(engine.Reshape(loss, new[] { queries, restartCount }), Axis1, false);
    }

    [AiDotNet.Attributes.ScalarKernel("In-place fused L1 subgradient computation")]
    private void FillWeightedSignDiff(ReadOnlySpan<T> a, ReadOnlySpan<T> b, double weight, Span<T> dst)
    {
#if NET5_0_OR_GREATER
        if (typeof(T) == typeof(double))
        {
            var aD = AsReadOnlyDoubleSpan(a);
            var bD = AsReadOnlyDoubleSpan(b);
            var dD = AsDoubleSpan(dst);
            for (int i = 0; i < dD.Length; i++)
            {
                double diff = aD[i] - bD[i];
                dD[i] = diff > 0.0 ? weight : (diff < 0.0 ? -weight : 0.0);
            }
            return;
        }
#endif
        T wPos = NumOps.FromDouble(weight);
        T wNeg = NumOps.FromDouble(-weight);
        T zero = NumOps.Zero;
        for (int i = 0; i < dst.Length; i++)
        {
            T diff = NumOps.Subtract(a[i], b[i]);
            dst[i] = NumOps.GreaterThan(diff, zero) ? wPos : (NumOps.LessThan(diff, zero) ? wNeg : zero);
        }
    }

    [AiDotNet.Attributes.ScalarKernel("In-place fused L1 subgradient accumulation")]
    private void AddWeightedSignDiffInPlace(ReadOnlySpan<T> a, ReadOnlySpan<T> b, double weight, Span<T> dst)
    {
#if NET5_0_OR_GREATER
        if (typeof(T) == typeof(double))
        {
            var aD = AsReadOnlyDoubleSpan(a);
            var bD = AsReadOnlyDoubleSpan(b);
            var dD = AsDoubleSpan(dst);
            for (int i = 0; i < dD.Length; i++)
            {
                double diff = aD[i] - bD[i];
                if (diff > 0.0) dD[i] += weight;
                else if (diff < 0.0) dD[i] -= weight;
            }
            return;
        }
#endif
        T wPos = NumOps.FromDouble(weight);
        T zero = NumOps.Zero;
        for (int i = 0; i < dst.Length; i++)
        {
            T diff = NumOps.Subtract(a[i], b[i]);
            if (NumOps.GreaterThan(diff, zero)) dst[i] = NumOps.Add(dst[i], wPos);
            else if (NumOps.LessThan(diff, zero)) dst[i] = NumOps.Subtract(dst[i], wPos);
        }
    }

    [AiDotNet.Attributes.ScalarKernel("In-place fused latent gradient descent with L2 regularization")]
    private void UpdateLatentInPlace(Span<T> z, ReadOnlySpan<T> dz, double zLr, double reg)
    {
#if NET5_0_OR_GREATER
        if (typeof(T) == typeof(double))
        {
            var zD = AsDoubleSpan(z);
            var dzD = AsReadOnlyDoubleSpan(dz);
            double decay = 1.0 - zLr * reg;
            for (int i = 0; i < zD.Length; i++)
                zD[i] = zD[i] * decay - zLr * dzD[i];
            return;
        }
#endif
        T lrT = NumOps.FromDouble(zLr);
        T regT = NumOps.FromDouble(reg);
        for (int i = 0; i < z.Length; i++)
            z[i] = NumOps.Subtract(z[i], NumOps.Multiply(NumOps.Add(dz[i], NumOps.Multiply(z[i], regT)), lrT));
    }

    // (1 - λ) Σ|x - G(z)| + λ Σ|f(x) - f(G(z))| per row.
    private Tensor<T> AnomalyLoss(Weights w, Tensor<T> x, Tensor<T> z, Tensor<T> featReal, T residualWeight, T discriminationWeight)
    {
        var engine = Engine;
        var axis1 = new[] { 1 };
        var (_, _, xGen) = Generate(w, z);
        var (_, featGen, _) = Discriminate(w, xGen);
        var residual = engine.ReduceSum(engine.TensorAbs(engine.TensorSubtract(x, xGen)), axis1, false);
        var discrimination = engine.ReduceSum(engine.TensorAbs(engine.TensorSubtract(featReal, featGen)), axis1, false);
        return engine.TensorAdd(
            engine.TensorMultiplyScalar(residual, residualWeight),
            engine.TensorMultiplyScalar(discrimination, discriminationWeight));
    }
}
