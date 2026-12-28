using AiDotNet.Tensors.Engines;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.NeuralNetwork;

/// <summary>
/// Detects anomalies using Deep SVDD (Support Vector Data Description).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Deep SVDD trains a neural network to map normal data points close to
/// a hypersphere center in the output space. Anomalies are points that map far from this center.
/// It combines deep learning with the classic SVDD concept.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Pretrain the network as the encoder of an autoencoder (reconstruction loss)
/// 2. Fix the center at the mean output of the pretrained network (coordinates near 0 lifted to +-0.1)
/// 3. Train the network to minimize the mean squared distance of the training points to the center
/// 4. Anomaly score is the squared distance to the center
/// </para>
/// <para>
/// <b>When to use:</b>
/// - One-class classification with deep learning
/// - When you have only normal examples for training
/// - Complex, high-dimensional data
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Hidden dimensions: 64
/// - Output dimensions: 32
/// - Learning rate: 0.0001, a tenth of it for the last epochs (Ruff et al. 2018, Section 4.1)
/// - Epochs: 250 (150 + 100), after 350 (250 + 100) for the autoencoder (Ruff et al. 2018, Section 4.1)
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// Reference: Ruff, L., et al. (2018). "Deep One-Class Classification." ICML.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.SVM)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Deep One-Class Classification", "https://doi.org/10.48550/arXiv.1802.04365", Year = 2018, Authors = "Lukas Ruff, Robert A. Vandermeulen, Nico Görnitz, Lucas Deecke, Shoaib A. Siddiqui, Alexander Binder, Emmanuel Müller, Marius Kloft")]
public partial class DeepSVDDDetector<T> : AnomalyDetectorBase<T>
{
    /// <inheritdoc/>
    /// <remarks>Version 1: bias-free layers and a fixed, eps-lifted center (Ruff et al. 2018). Version 2: autoencoder
    /// pretraining, affine-free batch normalization, LeakyReLU and weight decay as in the reference implementation.</remarks>
    private protected override int ScoringVersion => 3;

    // Version 2 has the same network with another leaky ReLU slope, which the file then keeps.
    private protected override bool CanLoad(int savedVersion) => savedVersion == 2;

    private protected override Action<AiDotNet.Models.ModelStateRegistry<T>>? EarlierState => state =>
        state.ResetWhenAbsent("DeepSVDDDetector._leakySlope", () => _leakySlope = EarlierLeakySlope);

    /// <inheritdoc/>
    private protected override string? RetrainReason(int savedVersion) => savedVersion == 0
        ? "The network had bias terms and its centre was moved after training, so every point could map to the centre."
        : "The network was trained without the autoencoder pretraining, batch normalization and weight decay of the authors' program.";

    private readonly int _hiddenDim;
    private readonly int _outputDim;
    private readonly int _epochs;
    private readonly double _learningRate;

    // Network weights. The layers are bias-free: Ruff et al. (2018), Proposition 2, show that bias terms let the
    // network map every input to the center (zero weights, last bias = c), the trivial hypersphere-collapse
    // solution; pyod's DeepSVDD builds its layers with bias=False for the same reason.
    [AiDotNet.Attributes.TrainableParameter]
    private Matrix<T>? _w1;
    [AiDotNet.Attributes.TrainableParameter]
    private Matrix<T>? _w2;
    [AiDotNet.Attributes.TrainableParameter]
    private Matrix<T>? _w3;

    // Running statistics of the affine-free batch normalization after the two hidden layers
    [Buffer]
    private Vector<T>? _bnMean1;
    [Buffer]
    private Vector<T>? _bnVar1;
    [Buffer]
    private Vector<T>? _bnMean2;
    [Buffer]
    private Vector<T>? _bnVar2;

    // Hypersphere center
    [Buffer]
    private Vector<T>? _center;
    private int _inputDim;

    // Ruff et al. (2018), Section 4.1. Files up to version 2 were trained with 0.01.
    private const double LeakySlope = 0.1, EarlierLeakySlope = 0.01;
    private double _leakySlope = LeakySlope;

    // Normalization parameters
    [Buffer]
    private Vector<T>? _dataMeans;
    [Buffer]
    private Vector<T>? _dataStds;

    /// <summary>
    /// Gets the hidden layer dimensions.
    /// </summary>
    public int HiddenDim => _hiddenDim;

    /// <summary>
    /// Gets the output dimensions.
    /// </summary>
    public int OutputDim => _outputDim;

    /// <summary>
    /// Creates a new Deep SVDD anomaly detector.
    /// </summary>
    /// <param name="hiddenDim">Dimensions of hidden layers. Default is 64.</param>
    /// <param name="outputDim">Dimensions of output (representation). Default is 32.</param>
    /// <param name="epochs">Number of epochs on the one-class objective; the autoencoder trains 1.4 times as many before it. Default is 250.</param>
    /// <param name="learningRate">Adam's learning rate; the last two fifths of the epochs use a tenth of it. Default is 0.0001.</param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    public DeepSVDDDetector(int hiddenDim = 64, int outputDim = 32, int epochs = 250,
        double learningRate = 0.0001, double contamination = 0.1, int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        if (hiddenDim < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(hiddenDim),
                "HiddenDim must be at least 1. Recommended is 64.");
        }

        if (outputDim < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(outputDim),
                "OutputDim must be at least 1. Recommended is 32.");
        }

        if (epochs < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(epochs),
                "Epochs must be at least 1. Recommended is 250.");
        }

        if (learningRate <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(learningRate),
                "Learning rate must be positive. Recommended is 0.0001.");
        }

        _hiddenDim = hiddenDim;
        _outputDim = outputDim;
        _epochs = epochs;
        _learningRate = learningRate;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        BuildCancellation.ThrowIfRequested();
        _isFitted = false;
        _inputDim = X.Columns;
        _leakySlope = LeakySlope;

        // Normalize data and store normalization parameters
        var (normalizedData, means, stds) = NormalizeData(X);
        _dataMeans = means;
        _dataStds = stds;
        var values = AnomalyTensorOps.ToTensor(normalizedData);

        // Ruff et al. (2018), Section 4.1: pretrain the network as the encoder of an autoencoder, keep its weights,
        // then fix the center at the mean output of the pretrained network and train on the one-class objective.
        var encoder = new BiasFreeMlp(new[] { _inputDim, _hiddenDim, _hiddenDim, _outputDim }, _random, _leakySlope);
        var decoder = new BiasFreeMlp(new[] { _outputDim, _hiddenDim, _hiddenDim, _inputDim }, _random, _leakySlope);
        PretrainAutoencoder(encoder, decoder, values);
        _center = ComputeCenter(encoder.Forward(values, training: false));
        TrainOneClass(encoder, values, _center);
        StoreEncoder(encoder);

        // Calculate scores for training data to set threshold
        var trainingScores = ScoreAnomaliesInternal(X);
        SetThresholdFromContamination(trainingScores);

        _isFitted = true;
    }

    private (Matrix<T> normalized, Vector<T> means, Vector<T> stds) NormalizeData(Matrix<T> data)
    {
        // Per-feature mean and population std (std below 1e-10 replaced by 1), then (x - mean) / std
        var engine = Engine;
        var values = AnomalyTensorOps.ToTensor(data);
        var (std, mean) = engine.TensorStdMean(values, new[] { 0 }, 0, false);
        var tiny = engine.TensorLessThan(std, NumOps.FromDouble(1e-10));
        var stds = engine.TensorWhere(tiny, Tensor<T>.CreateOnes(new[] { data.Columns }), std);
        var normalized = AnomalyTensorOps.DivideRow(AnomalyTensorOps.SubtractRow(values, mean), stds);
        return (normalized.ToMatrix(), mean.ToVector(), stds.ToVector());
    }

    /// <inheritdoc/>
    /// <remarks>Allocates the weights with the restored input width so the saved parameter values can be loaded into a fresh instance.</remarks>
    protected override void PrepareFittedShapesForRestore()
    {
        if (_inputDim > 0 && _w1 is null)
        {
            StoreEncoder(new BiasFreeMlp(new[] { _inputDim, _hiddenDim, _hiddenDim, _outputDim }, _random, _leakySlope));
        }
    }

    // Copies the encoder's weights and batch-norm running statistics into the detector's persisted fields.
    private void StoreEncoder(BiasFreeMlp encoder)
    {
        _w1 = encoder.Weights[0].ToMatrix();
        _w2 = encoder.Weights[1].ToMatrix();
        _w3 = encoder.Weights[2].ToMatrix();
        _bnMean1 = encoder.RunningMeans[0].ToVector();
        _bnVar1 = encoder.RunningVars[0].ToVector();
        _bnMean2 = encoder.RunningMeans[1].ToVector();
        _bnVar2 = encoder.RunningVars[1].ToVector();
    }

    // Mean network output over the rows of data, with coordinates closer to 0 than eps = 0.1 moved to +-eps (Ruff et
    // al. 2018; Deep-SVDD-PyTorch init_center_c): a center coordinate at 0 is reachable by zero weights on a bias-free
    // network. Exact zeros go to +eps.
    internal static Vector<T> ComputeCenter(Tensor<T> outputs)
    {
        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        var center = engine.ReduceMean(outputs, new[] { 0 }, false);
        int dim = center.Length;
        T eps = numOps.FromDouble(0.1);
        var small = engine.TensorLessThan(engine.TensorAbs(center), eps);
        var negative = engine.TensorLessThan(center, numOps.Zero);
        var lifted = engine.TensorWhere(small,
            engine.TensorMultiplyScalar(Tensor<T>.CreateOnes(new[] { dim }), eps), center);
        lifted = engine.TensorWhere(engine.TensorMultiply(small, negative),
            engine.TensorMultiplyScalar(Tensor<T>.CreateOnes(new[] { dim }), numOps.Negate(eps)), lifted);
        return lifted.ToVector();
    }

    // Autoencoder pretraining on the squared reconstruction error (Ruff et al. 2018, Section 4.1: 250 + 100 epochs against
    // 150 + 100 for the one-class objective, so 7 for every 5).
    private void PretrainAutoencoder(BiasFreeMlp encoder, BiasFreeMlp decoder, Tensor<T> values)
    {
        var engine = Engine;
        int epochs = (int)Math.Min(int.MaxValue, _epochs * 7L / 5);
        RunEpochs(values, epochs, (int)(epochs * 5L / 7), (x, learningRate) =>
        {
            var reconstruction = decoder.Forward(encoder.Forward(x, training: true), training: true);
            var dReconstruction = engine.TensorMultiplyScalar(engine.TensorSubtract(reconstruction, x),
                NumOps.FromDouble(2.0 / x.Shape[0]));
            encoder.Backward(decoder.Backward(dReconstruction));
            decoder.Step(learningRate);
            encoder.Step(learningRate);
        });
    }

    // One-class Deep SVDD objective mean_i ||phi(x_i) - c||^2 + weight decay (Ruff et al. 2018, Eq. 4), 150 + 100 epochs.
    private void TrainOneClass(BiasFreeMlp encoder, Tensor<T> values, Vector<T> center)
    {
        var engine = Engine;
        encoder.RestartOptimizer();
        RunEpochs(values, _epochs, (int)(_epochs * 3L / 5), (x, learningRate) =>
        {
            var output = encoder.Forward(x, training: true);
            encoder.Backward(engine.TensorMultiplyScalar(
                AnomalyTensorOps.SubtractRow(output, center.AsTensor()), NumOps.FromDouble(2.0 / x.Shape[0])));
            encoder.Step(learningRate);
        });
    }

    // Shuffled mini-batches of 200; from the milestone on the learning rate is a tenth (Ruff et al. 2018, Section 4.1).
    private void RunEpochs(Tensor<T> values, int epochs, int milestone, Action<Tensor<T>, double> trainBatch)
    {
        int n = values.Shape[0];
        int batchSize = Math.Min(200, n);
        for (int epoch = 0; epoch < epochs; epoch++)
        {
            BuildCancellation.ThrowIfRequested();
            double learningRate = epoch < milestone ? _learningRate : _learningRate * 0.1;
            var indices = Enumerable.Range(0, n).OrderBy(_ => _random.NextDouble()).ToArray();
            for (int batch = 0; batch < n; batch += batchSize)
            {
                BuildCancellation.ThrowIfRequested();
                int actualBatchSize = Math.Min(batchSize, n - batch);
                var batchRows = new int[actualBatchSize];
                Array.Copy(indices, batch, batchRows, 0, actualBatchSize);
                trainBatch(AnomalyTensorOps.SelectRows(values, batchRows), learningRate);
            }
        }
    }

    // Scoring-time forward pass of the stored encoder (batch norm with its running statistics).
    private Tensor<T> Encode(Tensor<T> x)
    {
        if (_w1 == null || _w2 == null || _w3 == null || _bnMean1 == null || _bnVar1 == null
            || _bnMean2 == null || _bnVar2 == null)
        {
            throw new InvalidOperationException("Weights not initialized.");
        }

        var engine = Engine;
        var h1 = BiasFreeMlp.NormalizeActivate(engine.TensorMatMul(x, Tensor<T>.FromMatrix(_w1)),
            _bnMean1.AsTensor(), _bnVar1.AsTensor(), _leakySlope);
        var h2 = BiasFreeMlp.NormalizeActivate(engine.TensorMatMul(h1, Tensor<T>.FromMatrix(_w2)),
            _bnMean2.AsTensor(), _bnVar2.AsTensor(), _leakySlope);
        return engine.TensorMatMul(h2, Tensor<T>.FromMatrix(_w3));
    }

    /// <summary>
    /// The bias-free network of Ruff et al. (2018), Section 4.1: every hidden layer is x W, batch normalization without affine
    /// parameters (eps 1e-4 and momentum 0.1, as in the authors' Deep-SVDD-PyTorch), then a leaky ReLU; the output layer is
    /// linear. Uniform Glorot weights, trained with Adam and weight decay 1e-6.
    /// </summary>
    private sealed class BiasFreeMlp
    {
        private const double BatchNormEps = 1e-4;
        private const double Momentum = 0.1;
        private const double WeightDecay = 1e-6;

        private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();
        private static IEngine Eng => AiDotNetEngine.Current;

        private readonly double _leakySlope;
        private AdamUpdate<T> _adam;
        private readonly Tensor<T>[] _gradients;
        private readonly Tensor<T>[] _inputs;
        private readonly Tensor<T>[] _normalized;
        private readonly Tensor<T>[] _invStd;

        public Tensor<T>[] Weights { get; }
        public Tensor<T>[] RunningMeans { get; }
        public Tensor<T>[] RunningVars { get; }

        public BiasFreeMlp(int[] dims, Random random, double leakySlope)
        {
            int layers = dims.Length - 1;
            _leakySlope = leakySlope;
            _adam = new AdamUpdate<T>(layers, WeightDecay);
            Weights = new Tensor<T>[layers];
            RunningMeans = new Tensor<T>[layers - 1];
            RunningVars = new Tensor<T>[layers - 1];
            _gradients = new Tensor<T>[layers];
            _inputs = new Tensor<T>[layers];
            _normalized = new Tensor<T>[layers - 1];
            _invStd = new Tensor<T>[layers - 1];
            for (int k = 0; k < layers; k++)
            {
                double limit = Math.Sqrt(6.0 / (dims[k] + dims[k + 1]));
                Weights[k] = Eng.TensorUniform<T>(new[] { dims[k], dims[k + 1] }, -limit, limit, random.Next());
                if (k < layers - 1)
                {
                    RunningMeans[k] = new Tensor<T>(new[] { dims[k + 1] });
                    RunningVars[k] = Tensor<T>.CreateOnes(new[] { dims[k + 1] });
                }
            }
        }

        // (z - mean) / sqrt(var + eps), then LeakyReLU.
        public static Tensor<T> NormalizeActivate(Tensor<T> z, Tensor<T> mean, Tensor<T> variance,
            double leakySlope)
        {
            var invStd = Eng.TensorReciprocal(Eng.TensorSqrt(Eng.TensorAddScalar(variance, Ops.FromDouble(BatchNormEps))));
            return Eng.LeakyReLU(AnomalyTensorOps.MultiplyRow(AnomalyTensorOps.SubtractRow(z, mean), invStd),
                Ops.FromDouble(leakySlope));
        }

        public Tensor<T> Forward(Tensor<T> x, bool training)
        {
            var h = x;
            for (int k = 0; k < Weights.Length; k++)
            {
                _inputs[k] = h;
                var z = Eng.TensorMatMul(h, Weights[k]);
                if (k == Weights.Length - 1)
                {
                    return z;
                }

                Tensor<T> mean = RunningMeans[k];
                Tensor<T> variance = RunningVars[k];
                if (training)
                {
                    int rows = z.Shape[0];
                    mean = Eng.ReduceMean(z, new[] { 0 }, false);
                    variance = Eng.ReduceMean(Eng.TensorSquare(AnomalyTensorOps.SubtractRow(z, mean)), new[] { 0 }, false);
                    var unbiased = Eng.TensorMultiplyScalar(variance, Ops.FromDouble(rows > 1 ? rows / (rows - 1.0) : 1.0));
                    RunningMeans[k] = Blend(RunningMeans[k], mean);
                    RunningVars[k] = Blend(RunningVars[k], unbiased);
                }

                _invStd[k] = Eng.TensorReciprocal(Eng.TensorSqrt(Eng.TensorAddScalar(variance, Ops.FromDouble(BatchNormEps))));
                _normalized[k] = AnomalyTensorOps.MultiplyRow(AnomalyTensorOps.SubtractRow(z, mean), _invStd[k]);
                h = Eng.LeakyReLU(_normalized[k], Ops.FromDouble(_leakySlope));
            }

            return h;
        }

        // Back-propagates dOutput through a training-mode Forward, storing the weight gradients; returns dInput.
        public Tensor<T> Backward(Tensor<T> dOutput)
        {
            var d = dOutput;
            for (int k = Weights.Length - 1; k >= 0; k--)
            {
                if (k < Weights.Length - 1)
                {
                    var zn = _normalized[k];
                    var slope = Eng.TensorAddScalar(
                        Eng.TensorMultiplyScalar(Eng.TensorGreaterThan(zn, Ops.Zero), Ops.FromDouble(1 - _leakySlope)),
                        Ops.FromDouble(_leakySlope));
                    d = Eng.TensorMultiply(d, slope);

                    // Batch-norm backward: (d - mean(d) - zn * mean(d * zn)) / std
                    var meanD = Eng.ReduceMean(d, new[] { 0 }, false);
                    var meanDz = Eng.ReduceMean(Eng.TensorMultiply(d, zn), new[] { 0 }, false);
                    d = AnomalyTensorOps.MultiplyRow(
                        Eng.TensorSubtract(AnomalyTensorOps.SubtractRow(d, meanD), AnomalyTensorOps.MultiplyRow(zn, meanDz)),
                        _invStd[k]);
                }

                _gradients[k] = Eng.TensorMatMul(Eng.TensorTranspose(_inputs[k]), d);
                d = Eng.TensorMatMul(d, Eng.TensorTranspose(Weights[k]));
            }

            return d;
        }

        public void RestartOptimizer() => _adam = new AdamUpdate<T>(Weights.Length, WeightDecay);

        public void Step(double learningRate)
        {
            _adam.NextStep();
            for (int k = 0; k < Weights.Length; k++)
            {
                Weights[k] = _adam.Apply(k, Weights[k], _gradients[k], learningRate);
            }
        }

        private static Tensor<T> Blend(Tensor<T> running, Tensor<T> batch)
            => Eng.TensorAdd(Eng.TensorMultiplyScalar(running, Ops.FromDouble(1 - Momentum)),
                Eng.TensorMultiplyScalar(batch, Ops.FromDouble(Momentum)));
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

        if (X.Columns != _inputDim)
        {
            throw new ArgumentException(
                $"Input has {X.Columns} features, but model was fitted with {_inputDim} features.",
                nameof(X));
        }

        var dataMeans = _dataMeans;
        var dataStds = _dataStds;
        var center = _center;
        if (dataMeans == null || dataStds == null || center == null)
        {
            throw new InvalidOperationException("Model not properly fitted. Normalization parameters or center missing.");
        }

        // Squared distance of the (normalized) network output to the center
        var engine = Engine;
        var normalized = AnomalyTensorOps.DivideRow(
            AnomalyTensorOps.SubtractRow(AnomalyTensorOps.ToTensor(X), dataMeans.AsTensor()), dataStds.AsTensor());
        var output = Encode(normalized);
        return engine.ReduceSum(engine.TensorSquare(AnomalyTensorOps.SubtractRow(output, center.AsTensor())),
            new[] { 1 }, false).ToVector();
    }
}
