using AiDotNet.Tensors.Engines;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.NeuralNetwork;

/// <summary>
/// Implements DAGMM (Deep Autoencoding Gaussian Mixture Model) for anomaly detection.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> DAGMM combines an autoencoder with a Gaussian Mixture Model
/// in an end-to-end trainable architecture. The autoencoder learns compressed representations,
/// and the GMM learns the density of normal data in the latent space.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Compression network (autoencoder) learns latent representation
/// 2. Estimation network predicts GMM membership probabilities
/// 3. GMM models the distribution of latent codes + reconstruction features
/// 4. Anomaly score is the negative log-likelihood under the GMM
/// </para>
/// <para>
/// <b>When to use:</b>
/// - Complex multivariate data
/// - When you want to model multiple modes of normal behavior
/// - When reconstruction error alone is insufficient
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Latent dimensions: 2
/// - Hidden dimensions: 10
/// - Number of mixtures: 2
/// - Epochs: 10000
/// - Learning rate: 0.0001
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// The paper gives a network for each of its data sets. The defaults are those of Arrhythmia (Section 4.3), whose network has
/// one hidden layer like this one: the smallest data the paper trains on, and so the most epochs. On many thousands of rows fewer
/// epochs do; the paper uses 200 on the 494,021 rows of KDDCUP.
/// </para>
/// <para>
/// Reference: Zong, B., et al. (2018).
/// "Deep Autoencoding Gaussian Mixture Model for Unsupervised Anomaly Detection." ICLR.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Autoencoder)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.AnomalyDetection)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Deep Autoencoding Gaussian Mixture Model for Unsupervised Anomaly Detection",
    "https://openreview.net/forum?id=BJJLHbb0-",
    Year = 2018,
    Authors = "Bo Zong, Qi Song, Martin Renqiang Min, Wei Cheng, Cristian Lumezanu, Daeki Cho, Haifeng Chen")]
public partial class DAGMMDetector<T> : AnomalyDetectorBase<T>
{
    private const double DefaultLearningRate = 0.0001;
    private const int RowsPerMixtureDimension = 4;
    private const double MinimumCumulativeStepBudget = 1.0;
    private const double MaximumBoostedLearningRate = 0.005;
    private const double GradientClipLimit = 10.0;

    // Version 1 trains the paper's objective. Version 0 trained the autoencoder alone, by plain gradient descent, and its files
    // keep the representation and the energy they were fitted with.
    private protected override int ScoringVersion => 1;

    private protected override bool CanLoad(int savedVersion) => savedVersion == 0;

    private protected override Action<AiDotNet.Models.ModelStateRegistry<T>>? EarlierState => state =>
        state.ResetWhenAbsent("DAGMMDetector._followsPaper", () => _followsPaper = false);

    private bool _followsPaper = true;

    // Zong et al. (2018), Section 4.3 (Arrhythmia). Balanced mini-batches of target size 32 keep
    // mixture covariances well-conditioned while providing enough optimizer updates per epoch on small tables.
    private const int BatchSize = 32;
    private const double EnergyWeight = 0.1, CovarianceWeight = 0.005, KeepProbability = 0.5;

    // Added to the diagonal of every covariance, so that float can factor it.
    private const double CovarianceJitter = 1e-6;

    // Not readonly: a saved detector keeps its sizes
    private int _latentDim;
    private int _hiddenDim;
    private int _numMixtures;
    private readonly int _epochs;
    private readonly double _learningRate;

    // Encoder weights
    [AiDotNet.Attributes.TrainableParameter]
    private Matrix<T>? _encW1;
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T>? _encB1;
    [AiDotNet.Attributes.TrainableParameter]
    private Matrix<T>? _encW2;
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T>? _encB2;

    // Decoder weights
    [AiDotNet.Attributes.TrainableParameter]
    private Matrix<T>? _decW1;
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T>? _decB1;
    [AiDotNet.Attributes.TrainableParameter]
    private Matrix<T>? _decW2;
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T>? _decB2;

    // Estimation network weights
    [AiDotNet.Attributes.TrainableParameter]
    private Matrix<T>? _estW1;
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T>? _estB1;
    [AiDotNet.Attributes.TrainableParameter]
    private Matrix<T>? _estW2;
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T>? _estB2;

    // GMM parameters
    private Tensor<T>? _phi; // Mixture weights [numMixtures]
    private Tensor<T>? _mu; // Means [numMixtures, zDim]
    private Tensor<T>? _sigma; // Covariances [numMixtures, zDim, zDim]

    private int _inputDim;
    private int _zDim; // latent + reconstruction features

    // Normalization parameters
    [Buffer]
    private Vector<T>? _dataMeans;
    [Buffer]
    private Vector<T>? _dataStds;

    /// <summary>
    /// Gets the latent dimensions.
    /// </summary>
    public int LatentDim => _latentDim;

    /// <summary>
    /// Gets the number of GMM components.
    /// </summary>
    public int NumMixtures => _numMixtures;

    /// <summary>
    /// Creates a new DAGMM anomaly detector.
    /// </summary>
    /// <param name="latentDim">Dimensions of latent space. Default is 2.</param>
    /// <param name="hiddenDim">Dimensions of hidden layers. Default is 10.</param>
    /// <param name="numMixtures">Number of GMM components. Default is 2.</param>
    /// <param name="epochs">Number of training epochs. Default is 10000.</param>
    /// <param name="learningRate">Learning rate. The default (0.0001) is boosted for short training schedules.
    /// Other values are used as supplied.</param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    public DAGMMDetector(int latentDim = 2, int hiddenDim = 10, int numMixtures = 2,
        int epochs = 10000, double learningRate = DefaultLearningRate,
        double contamination = 0.1, int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        if (latentDim < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(latentDim),
                "Latent dimensions must be at least 1. Recommended is 2.");
        }

        if (hiddenDim < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(hiddenDim),
                "Hidden dimensions must be at least 1. Recommended is 10.");
        }

        if (numMixtures < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(numMixtures),
                "Number of mixtures must be at least 1. Recommended is 2.");
        }

        if (epochs < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(epochs),
                "Epochs must be at least 1. Recommended is 10000.");
        }

        if (learningRate <= 0 || double.IsNaN(learningRate) || double.IsInfinity(learningRate))
        {
            throw new ArgumentOutOfRangeException(nameof(learningRate),
                "Learning rate must be a positive, finite number. Recommended is 0.0001.");
        }

        _latentDim = latentDim;
        _hiddenDim = hiddenDim;
        _numMixtures = numMixtures;
        _epochs = epochs;
        _learningRate = learningRate;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        // Fitting is not a training step of the caller: the fitted mixture outlives the call, and an engine result
        // rented from the caller's TensorArena would be reissued after Reset/Dispose (as CausalDiscoveryBase does).
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        ValidateInput(X);

        _followsPaper = true;
        _inputDim = X.Columns;
        _zDim = _latentDim + 2; // latent + euclidean distance + cosine similarity

        // Normalize data
        var (normalizedData, means, stds) = NormalizeData(X);
        _dataMeans = means;
        _dataStds = stds;

        // Initialize weights
        InitializeWeights();

        // Train
        Train(normalizedData);

        // Calculate scores for training data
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
        if (_inputDim > 0 && _encW1 is null)
        {
            InitializeWeights();
        }
    }

    // A file of version 0 does not state its sizes, and the defaults were others. The means give two of them, and every hidden
    // unit adds the same number of weights.
    private protected override void PrepareForParameters(int count)
    {
        if (_mu is not { } means || means.Shape.Length != 2 || _inputDim < 1 || _encW1 is not { } w1 || _encB1 is not { } b1
            || _encW2 is not { } w2 || _encB2 is not { } b2 || _decW1 is not { } w3 || _decB1 is not { } b3 || _decW2 is not { } w4
            || _decB2 is not { } b4 || _estW1 is not { } w5 || _estB1 is not { } b5 || _estW2 is not { } w6 || _estB2 is not { } b6)
        {
            return;
        }

        int mixtures = means.Shape[0];
        int latent = means.Shape[1] - 2;
        if (latent < 1 || (mixtures == _numMixtures && latent == _latentDim && count == ParameterCount)) return;
        long weights = new[] { w1, w2, w3, w4, w5, w6 }.Sum(w => (long)w.Rows * w.Columns) + new[] { b1, b2, b3, b4, b5, b6 }.Sum(v => (long)v.Length);
        long others = ParameterCount - weights;
        long perUnit = 2L * _inputDim + 2L * latent + _zDim + mixtures + 3;
        long hidden = count - others - _inputDim - latent - mixtures;
        if (hidden < perUnit || hidden % perUnit != 0) return;
        (_numMixtures, _latentDim, _hiddenDim) = (mixtures, latent, (int)(hidden / perUnit));
        InitializeWeights();
    }

    private void InitializeWeights()
    {
        double scale1 = Math.Sqrt(2.0 / (_inputDim + _hiddenDim));
        double scale2 = Math.Sqrt(2.0 / (_hiddenDim + _latentDim));
        double scale3 = Math.Sqrt(2.0 / (_latentDim + _hiddenDim));
        double scale4 = Math.Sqrt(2.0 / (_hiddenDim + _inputDim));
        double scale5 = Math.Sqrt(2.0 / (_zDim + _hiddenDim));
        double scale6 = Math.Sqrt(2.0 / (_hiddenDim + _numMixtures));

        // Encoder
        _encW1 = InitializeMatrix(_inputDim, _hiddenDim, scale1);
        _encB1 = new Vector<T>(_hiddenDim);
        _encW2 = InitializeMatrix(_hiddenDim, _latentDim, scale2);
        _encB2 = new Vector<T>(_latentDim);

        // Decoder
        _decW1 = InitializeMatrix(_latentDim, _hiddenDim, scale3);
        _decB1 = new Vector<T>(_hiddenDim);
        _decW2 = InitializeMatrix(_hiddenDim, _inputDim, scale4);
        _decB2 = new Vector<T>(_inputDim);

        // Estimation network
        _estW1 = InitializeMatrix(_zDim, _hiddenDim, scale5);
        _estB1 = new Vector<T>(_hiddenDim);
        _estW2 = InitializeMatrix(_hiddenDim, _numMixtures, scale6);
        _estB2 = new Vector<T>(_numMixtures);
    }

    private Matrix<T> InitializeMatrix(int rows, int cols, double scale)
    {
        var matrix = new Matrix<T>(rows, cols);
        SeededNoiseTensors.WriteStandardNormal(matrix.AsWritableSpan(), _random, scale);
        return matrix;
    }

    private void Train(Matrix<T> data)
    {
        int n = data.Rows;
        int minBatch = Math.Max(BatchSize, RowsPerMixtureDimension * _zDim * _numMixtures);
        int numBatches = Math.Max(1, n / minBatch);
        long totalSteps = (long)_epochs * numBatches;
        // When a caller requests far fewer epochs than the paper's 10,000-epoch schedule at lr=1e-4,
        // ensure Adam still has enough cumulative step budget (~1.0) to move out of initialization.
        // At default (10,000 epochs, lr=1e-4), totalSteps * _learningRate >= 1.0 so effectiveLr == _learningRate.
        double effectiveLr = _learningRate == DefaultLearningRate && totalSteps > 0 && totalSteps * _learningRate < MinimumCumulativeStepBudget
            ? Math.Max(_learningRate, Math.Min(MaximumBoostedLearningRate, MinimumCumulativeStepBudget / totalSteps))
            : _learningRate;
        var values = AnomalyTensorOps.ToTensor(data);
        var adam = new AdamUpdate<T>(12);

        for (int epoch = 0; epoch < _epochs; epoch++)
        {
            var indices = Enumerable.Range(0, n).OrderBy(_ => _random.NextDouble()).ToArray();
            for (int b = 0; b < numBatches; b++)
            {
                BuildCancellation.ThrowIfRequested();
                int batchStart = (int)((long)b * n / numBatches);
                int batchEnd = (int)((long)(b + 1) * n / numBatches);
                var batchRows = new int[batchEnd - batchStart];
                Array.Copy(indices, batchStart, batchRows, 0, batchRows.Length);
                TrainStep(AnomalyTensorOps.SelectRows(values, batchRows), adam, effectiveLr);
            }
        }

        // The mixture that scores is the one of all training rows (Section 3.3)
        var fitted = Forward(values);
        (_phi, _mu, _sigma) = EstimateMixture(fitted.Zc, fitted.Gamma);
    }

    // One Adam step on the paper's objective for a batch of N rows (Zong et al. 2018, Eq. 7):
    // mean ||x - x'||^2 + 0.1 mean E(z) + 0.005 sum_kj 1 / sigma_kjj, with phi, mu and sigma of the batch (Eq. 5).
    private void TrainStep(Tensor<T> x, AdamUpdate<T> adam, double stepLr)
    {
        var engine = Engine;
        int rows = x.Shape[0];
        var axis0 = new[] { 0 };
        var axis1 = new[] { 1 };
        Tensor<T> Scale(Tensor<T> values, double factor) => engine.TensorMultiplyScalar(values, NumOps.FromDouble(factor));
        Tensor<T> Gradient(Tensor<T> input, Tensor<T> output) => engine.TensorMatMul(engine.TensorTranspose(input), output);
        Tensor<T> Back(Tensor<T> output, Matrix<T> weights)
            => engine.TensorMatMul(output, engine.TensorTranspose(Tensor<T>.FromMatrix(weights)));

        var kept = engine.TensorLessThan(
            engine.TensorUniform<T>(new[] { rows, _hiddenDim }, 0.0, 1.0, _random.Next()), NumOps.FromDouble(KeepProbability));
        var dropout = Scale(kept, 1 / KeepProbability);
        var forward = Forward(x, dropout);
        var (dZc, dGamma) = MixtureGradients(forward.Zc, forward.Gamma);

        // Estimation network: softmax, dropout, tanh
        var dLogits = engine.TensorMultiply(forward.Gamma, AnomalyTensorOps.SubtractColumn(dGamma,
            engine.ReduceSum(engine.TensorMultiply(forward.Gamma, dGamma), axis1, false)));
        var dEstH = engine.TensorMultiply(engine.TensorMultiply(Back(dLogits, _estW2!), dropout), TanhDerivative(forward.EstH));
        dZc = engine.TensorAdd(dZc, Back(dEstH, _estW1!));

        // zc = [code, ||x - x'|| / ||x||, cos(x, x')]
        var dCode = engine.TensorSlice(dZc, new[] { 0, 0 }, new[] { rows, _latentDim });
        var dDistance = engine.Reshape(engine.TensorSlice(dZc, new[] { 0, _latentDim }, new[] { rows, 1 }), new[] { rows });
        var dCosine = engine.Reshape(engine.TensorSlice(dZc, new[] { 0, _latentDim + 1 }, new[] { rows, 1 }), new[] { rows });
        T tiny = NumOps.FromDouble(1e-10);
        Tensor<T> Norm(Tensor<T> values)
            => engine.TensorClampMin(engine.TensorSqrt(engine.ReduceSum(engine.TensorSquare(values), axis1, false)), tiny);
        var error = engine.TensorSubtract(forward.XRecon, x);
        var normX = Norm(x);
        var normRecon = Norm(forward.XRecon);
        var norms = engine.TensorMultiply(normX, normRecon);
        var cosine = engine.TensorDivide(engine.ReduceSum(engine.TensorMultiply(x, forward.XRecon), axis1, false), norms);
        var dXRecon = engine.TensorAdd(Scale(error, 2.0 / rows),
            AnomalyTensorOps.MultiplyColumn(error, engine.TensorDivide(dDistance, engine.TensorMultiply(Norm(error), normX))));
        dXRecon = engine.TensorAdd(dXRecon, AnomalyTensorOps.MultiplyColumn(x, engine.TensorDivide(dCosine, norms)));
        dXRecon = engine.TensorSubtract(dXRecon, AnomalyTensorOps.MultiplyColumn(forward.XRecon,
            engine.TensorDivide(engine.TensorMultiply(dCosine, cosine), engine.TensorSquare(normRecon))));

        // Decoder and encoder: one tanh layer each, linear code and output
        var dDecH = engine.TensorMultiply(Back(dXRecon, _decW2!), TanhDerivative(forward.DecH));
        dCode = engine.TensorAdd(dCode, Back(dDecH, _decW1!));
        var dEncH = engine.TensorMultiply(Back(dCode, _encW2!), TanhDerivative(forward.EncH));

        adam.NextStep();
        int weight = 0;
        T gradClip = NumOps.FromDouble(GradientClipLimit);
        T negGradClip = NumOps.FromDouble(-GradientClipLimit);
        Tensor<T> Clip(Tensor<T> grad) => engine.TensorMax(engine.TensorMin(grad, gradClip), negGradClip);
        void Update(ref Matrix<T>? weights, ref Vector<T>? bias, Tensor<T> input, Tensor<T> dOutput)
        {
            if (weights is null || bias is null)
            {
                throw new InvalidOperationException("Weights not initialized.");
            }

            weights = adam.Apply(weight++, Tensor<T>.FromMatrix(weights), Clip(Gradient(input, dOutput)), stepLr).ToMatrix();
            bias = adam.Apply(weight++, bias.AsTensor(), Clip(engine.ReduceSum(dOutput, axis0, false)), stepLr).ToVector();
        }

        Update(ref _encW1, ref _encB1, x, dEncH);
        Update(ref _encW2, ref _encB2, forward.EncH, dCode);
        Update(ref _decW1, ref _decB1, forward.Z, dDecH);
        Update(ref _decW2, ref _decB2, forward.DecH, dXRecon);
        Update(ref _estW1, ref _estB1, forward.Zc, dEstH);
        Update(ref _estW2, ref _estB2, engine.TensorMultiply(forward.EstH, dropout), dLogits);
    }

    // Gradients of 0.1 mean E(z) + 0.005 sum_kj 1 / sigma_kjj by zc and gamma, where E(z) = -log sum_k phi_k N(z | mu_k, sigma_k)
    // and phi, mu and sigma are themselves functions of zc and gamma. With r the responsibilities, d = z - mu_k,
    // w = sigma_k^-1 d and S_k = sum_i gamma_ik: dE/dphi_k = -r / phi_k, dE/dmu_k = -r w, dE/dz = r w,
    // dE/dsigma_k = r (sigma_k^-1 - w w^T) / 2, dmu_k/dgamma_ik = d / S_k, dsigma_k/dgamma_ik = (d d^T - sigma_k) / S_k.
    internal static (Tensor<T> ByZc, Tensor<T> ByGamma) MixtureGradients(Tensor<T> zc, Tensor<T> gamma)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int rows = zc.Shape[0], width = zc.Shape[1], components = gamma.Shape[1];
        var axis0 = new[] { 0 };
        var axis1 = new[] { 1 };
        Tensor<T> Scale(Tensor<T> values, double factor) => engine.TensorMultiplyScalar(values, ops.FromDouble(factor));
        Tensor<T> Column(Tensor<T> values, int k)
            => engine.Reshape(engine.TensorSlice(values, new[] { 0, k }, new[] { rows, 1 }), new[] { rows });
        double Sum(Tensor<T> values) => ops.ToDouble(engine.TensorSum(values));

        var (phi, mu, sigma) = EstimateMixture(zc, gamma);
        var identity = engine.TensorEye<T>(width);
        var diffs = new Tensor<T>[components];
        var solved = new Tensor<T>[components];
        var inverses = new Tensor<T>[components];
        var covariances = new Tensor<T>[components];
        var logs = new Tensor<T>[components];
        for (int k = 0; k < components; k++)
        {
            covariances[k] = engine.Reshape(engine.TensorSlice(sigma, new[] { k, 0, 0 }, new[] { 1, width, width }), new[] { width, width });
            diffs[k] = AnomalyTensorOps.SubtractRow(zc,
                engine.Reshape(engine.TensorSlice(mu, new[] { k, 0 }, new[] { 1, width }), new[] { width }));
            var (factor, info) = LinalgDispatch<T>.CholeskyEx(covariances[k]);
            if (info.ToArray()[0] != 0)
            {
                throw new InvalidOperationException("DAGMM training diverged: a mixture covariance is not positive definite. Use a smaller learning rate.");
            }

            var inverseFactor = LinalgDispatch<T>.SolveTriangular(factor, identity, false);
            inverses[k] = engine.TensorMatMul(engine.TensorTranspose(inverseFactor), inverseFactor);
            solved[k] = engine.TensorMatMul(diffs[k], inverses[k]);
            double logDeterminant = 2 * Sum(engine.TensorLog(LinalgDispatch<T>.Diagonal(factor)));
            var distance = engine.ReduceSum(engine.TensorMultiply(solved[k], diffs[k]), axis1, false);
            logs[k] = engine.Reshape(engine.TensorAddScalar(Scale(distance, -0.5), ops.FromDouble(-0.5 * logDeterminant)), new[] { rows, 1 });
        }

        var logWeights = engine.TensorLog(engine.TensorMax(phi, ops.FromDouble(1e-30)));
        var responsibilities = engine.TensorSoftmax(
            engine.TensorAdd(engine.Concat(logs, 1), AnomalyTensorOps.BroadcastRow(logWeights, rows)), 1);
        var byZc = Tensor<T>.CreateZeros(new[] { rows, width });
        var byGamma = new Tensor<T>[components];
        double scale = EnergyWeight / rows;
        for (int k = 0; k < components; k++)
        {
            var r = Column(responsibilities, k);
            double total = Sum(r);
            var share = Column(gamma, k);
            double size = Math.Max(Sum(share), 1e-10);
            var weighted = AnomalyTensorOps.MultiplyColumn(solved[k], r);
            var byMu = Scale(engine.ReduceSum(weighted, axis0, false), -scale);
            var bySigma = engine.TensorSubtract(Scale(inverses[k], 0.5 * scale * total),
                Scale(engine.TensorMatMul(engine.TensorTranspose(weighted), solved[k]), 0.5 * scale));
            var diagonal = LinalgDispatch<T>.Diagonal(covariances[k]);
            bySigma = engine.TensorSubtract(bySigma, AnomalyTensorOps.MultiplyRow(identity,
                Scale(engine.TensorReciprocal(engine.TensorSquare(diagonal)), CovarianceWeight)));

            var diffBySigma = engine.TensorMatMul(diffs[k], bySigma);
            var spread = engine.TensorSubtract(covariances[k], Scale(identity, CovarianceJitter));
            double constant = -scale * total / size - Sum(engine.TensorMultiply(bySigma, spread)) / size;
            var projected = engine.Reshape(engine.TensorMatMul(diffs[k], engine.Reshape(byMu, new[] { width, 1 })), new[] { rows });
            var quadratic = engine.ReduceSum(engine.TensorMultiply(diffBySigma, diffs[k]), axis1, false);
            byGamma[k] = engine.Reshape(engine.TensorAddScalar(
                Scale(engine.TensorAdd(projected, quadratic), 1 / size), ops.FromDouble(constant)), new[] { rows, 1 });

            var throughMixture = engine.TensorAdd(AnomalyTensorOps.BroadcastRow(byMu, rows), Scale(diffBySigma, 2));
            byZc = engine.TensorAdd(byZc, engine.TensorAdd(Scale(weighted, scale),
                AnomalyTensorOps.MultiplyColumn(throughMixture, Scale(share, 1 / size))));
        }

        return (byZc, engine.Concat(byGamma, 1));
    }

    // Tanh derivative from the activation: 1 - h^2.
    private Tensor<T> TanhDerivative(Tensor<T> activation)
        => Engine.ScalarMinusTensor(NumOps.One, Engine.TensorSquare(activation));

    // input W + b (bias broadcast over the rows)
    private Tensor<T> Affine(Tensor<T> input, Matrix<T> weights, Vector<T> bias)
        => Engine.TensorAdd(Engine.TensorMatMul(input, Tensor<T>.FromMatrix(weights)),
            AnomalyTensorOps.BroadcastRow(bias.AsTensor(), input.Shape[0]));

    // Activations of a batched forward pass.
    private sealed class ForwardResult
    {
        public required Tensor<T> X { get; init; }
        public required Tensor<T> EncH { get; init; }
        public required Tensor<T> Z { get; init; }
        public required Tensor<T> DecH { get; init; }
        public required Tensor<T> XRecon { get; init; }
        public required Tensor<T> Zc { get; init; }
        public required Tensor<T> EstH { get; init; }
        public required Tensor<T> Gamma { get; init; }
    }

    // Batched forward pass. Encoder: encH = tanh(x encW1 + encB1), z = encH encW2 + encB2. Decoder:
    // decH = tanh(z decW1 + decB1), xRecon = decH decW2 + decB2 (no activation). zc = [z, ||x - xRecon|| / ||x||,
    // cos(x, xRecon)] (cosine 0 unless both norms exceed 1e-10). Estimation: estH = tanh(zc estW1 + estB1),
    // gamma = softmax(dropout(estH) estW2 + estB2). Files of version 0 have z = tanh(...) and the distance not divided by ||x||.
    private ForwardResult Forward(Tensor<T> x, Tensor<T>? dropout = null)
    {
        var encW1 = _encW1;
        var encB1 = _encB1;
        var encW2 = _encW2;
        var encB2 = _encB2;
        var decW1 = _decW1;
        var decB1 = _decB1;
        var decW2 = _decW2;
        var decB2 = _decB2;
        var estW1 = _estW1;
        var estB1 = _estB1;
        var estW2 = _estW2;
        var estB2 = _estB2;

        if (encW1 == null || encB1 == null || encW2 == null || encB2 == null ||
            decW1 == null || decB1 == null || decW2 == null || decB2 == null ||
            estW1 == null || estB1 == null || estW2 == null || estB2 == null)
        {
            throw new InvalidOperationException("Weights not initialized.");
        }

        var engine = Engine;
        int rows = x.Shape[0];
        var axis1 = new[] { 1 };
        var encH = engine.Tanh(Affine(x, encW1, encB1));
        var z = Affine(encH, encW2, encB2);
        if (!_followsPaper) z = engine.Tanh(z);
        var decH = engine.Tanh(Affine(z, decW1, decB1));
        var xRecon = Affine(decH, decW2, decB2);

        // Reconstruction features
        var eucDist = engine.TensorSqrt(engine.ReduceSum(engine.TensorSquare(engine.TensorSubtract(x, xRecon)), axis1, false));
        var dotProduct = engine.ReduceSum(engine.TensorMultiply(x, xRecon), axis1, false);
        var normX = engine.TensorSqrt(engine.ReduceSum(engine.TensorSquare(x), axis1, false));
        var normRecon = engine.TensorSqrt(engine.ReduceSum(engine.TensorSquare(xRecon), axis1, false));
        T epsNorm = NumOps.FromDouble(1e-10);
        if (_followsPaper) eucDist = engine.TensorDivide(eucDist, engine.TensorClampMin(normX, epsNorm));
        var valid = engine.TensorMultiply(engine.TensorGreaterThan(normX, epsNorm), engine.TensorGreaterThan(normRecon, epsNorm));
        var ones = Tensor<T>.CreateOnes(new[] { rows });
        var cosSim = engine.TensorWhere(valid,
            engine.TensorDivide(dotProduct, engine.TensorWhere(valid, engine.TensorMultiply(normX, normRecon), ones)),
            Tensor<T>.CreateZeros(new[] { rows }));

        // Concatenate z with reconstruction features
        var zc = engine.Concat(new[]
        {
            z, engine.Reshape(eucDist, new[] { rows, 1 }), engine.Reshape(cosSim, new[] { rows, 1 })
        }, 1);

        var estH = engine.Tanh(Affine(zc, estW1, estB1));
        var gamma = engine.TensorSoftmax(
            Affine(dropout is null ? estH : engine.TensorMultiply(estH, dropout), estW2, estB2), 1);

        return new ForwardResult
        {
            X = x,
            EncH = encH,
            Z = z,
            DecH = decH,
            XRecon = xRecon,
            Zc = zc,
            EstH = estH,
            Gamma = gamma
        };
    }

    // phi_k = mean gamma_k, mu_k = sum gamma_k zc / sum gamma_k, sigma_k = sum gamma_k (zc - mu_k)(zc - mu_k)^T / sum gamma_k
    // (Zong et al. 2018, Eq. 5), plus the jitter on the diagonal; a component without members gets mean 0 and the identity.
    private static (Tensor<T> Phi, Tensor<T> Mu, Tensor<T> Sigma) EstimateMixture(Tensor<T> allZ, Tensor<T> allGamma)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        int n = allZ.Shape[0], d = allZ.Shape[1], k = allGamma.Shape[1];

        var sumGamma = engine.ReduceSum(allGamma, new[] { 0 }, false);
        var phi = engine.TensorDivideScalar(sumGamma, ops.FromDouble(n));

        var positive = engine.TensorGreaterThan(sumGamma, ops.Zero);
        var safeSum = engine.TensorWhere(positive, sumGamma, Tensor<T>.CreateOnes(new[] { k }));
        var weighted = AnomalyTensorOps.DivideColumn(engine.TensorMatMul(engine.TensorTranspose(allGamma), allZ), safeSum);
        var mu = engine.TensorWhere(AnomalyTensorOps.BroadcastColumn(positive, d), weighted, Tensor<T>.CreateZeros(new[] { k, d }));

        // diffs[c, i, :] = zc_i - mu_c; covariance = (gamma-weighted diffs)^T diffs / sum gamma
        var diffs = engine.TensorSubtract(
            engine.TensorBroadcastTo(engine.Reshape(allZ, new[] { 1, n, d }), new[] { k, n, d }),
            engine.TensorBroadcastTo(engine.Reshape(mu, new[] { k, 1, d }), new[] { k, n, d }));
        var gammaWeights = engine.TensorBroadcastTo(
            engine.Reshape(engine.TensorTranspose(allGamma), new[] { k, n, 1 }), new[] { k, n, d });
        var scatter = engine.TensorBatchMatMul(engine.TensorSwapAxes(engine.TensorMultiply(diffs, gammaWeights), 1, 2), diffs);
        var covariance = engine.TensorDivide(scatter,
            engine.TensorBroadcastTo(engine.Reshape(safeSum, new[] { k, 1, 1 }), new[] { k, d, d }));
        var identity = engine.TensorBroadcastTo(engine.Reshape(engine.TensorEye<T>(d), new[] { 1, d, d }), new[] { k, d, d });
        covariance = engine.TensorWhere(
            engine.TensorBroadcastTo(engine.Reshape(positive, new[] { k, 1, 1 }), new[] { k, d, d }), covariance, identity);

        return (phi, mu, engine.TensorAdd(covariance, engine.TensorMultiplyScalar(identity, ops.FromDouble(CovarianceJitter))));
    }

    // log N(zc_i | mu_k, sigma_k) for every row and component ([rows, numMixtures]): log|sigma| and the
    // Mahalanobis distance from the Cholesky factor (forward substitution), or, when sigma_k is not
    // positive definite, from the diagonal of sigma_k plus 1e-10.
    private Tensor<T> ComponentLogDensities(Tensor<T> zc)
    {
        var mu = _mu;
        var sigma = _sigma;
        if (mu == null || sigma == null)
        {
            throw new InvalidOperationException("GMM parameters not initialized.");
        }

        var engine = Engine;
        int rows = zc.Shape[0];
        var axis0 = new[] { 0 };
        var axis1 = new[] { 1 };
        var componentRows = new int[1];
        var logDets = new Tensor<T>[_numMixtures];
        var mahalanobis = new Tensor<T>[_numMixtures];
        T varianceFloor = NumOps.FromDouble(1e-10);

        for (int c = 0; c < _numMixtures; c++)
        {
            componentRows[0] = c;
            var sigmaK = engine.Reshape(AnomalyTensorOps.SelectRows(engine.Reshape(sigma, new[] { _numMixtures, _zDim * _zDim }),
                componentRows), new[] { _zDim, _zDim });
            var diff = AnomalyTensorOps.SubtractRow(zc,
                engine.Reshape(AnomalyTensorOps.SelectRows(mu, componentRows), new[] { _zDim }));

            var (factor, info) = LinalgDispatch<T>.CholeskyEx(sigmaK);
            Tensor<T> mahal;
            if (info.ToArray()[0] == 0)
            {
                // Log determinant from Cholesky: log|sigma| = 2 * sum(log(L_ii)); Mahalanobis = ||L^-1 (z - mu)||^2
                // via forward substitution
                var logDiagonal = engine.TensorLog(LinalgDispatch<T>.Diagonal(factor));
                logDets[c] = engine.ReduceSum(engine.TensorAdd(logDiagonal, logDiagonal), axis0, true);
                var y = LinalgDispatch<T>.SolveTriangular(factor, engine.TensorTranspose(diff), false);
                mahal = engine.ReduceSum(engine.TensorSquare(y), axis0, false);
            }
            else
            {
                // Diagonal fallback
                var variances = engine.TensorAddScalar(LinalgDispatch<T>.Diagonal(sigmaK), varianceFloor);
                logDets[c] = engine.ReduceSum(engine.TensorLog(variances), axis0, true);
                mahal = engine.ReduceSum(AnomalyTensorOps.DivideRow(engine.TensorSquare(diff), variances), axis1, false);
            }

            mahalanobis[c] = engine.Reshape(mahal, new[] { rows, 1 });
        }

        // -0.5 * (zDim * log(2 pi) + log|sigma_k| + mahalanobis)
        var logDet = engine.TensorAddScalar(engine.Concat(logDets, 0), NumOps.FromDouble(_zDim * Math.Log(2 * Math.PI)));
        return engine.TensorMultiplyScalar(
            engine.TensorAdd(engine.Concat(mahalanobis, 1), AnomalyTensorOps.BroadcastRow(logDet, rows)), NumOps.FromDouble(-0.5));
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
                $"Input has {X.Columns} features but model was trained with {_inputDim} features.",
                nameof(X));
        }

        var dataMeans = _dataMeans;
        var dataStds = _dataStds;
        if (dataMeans == null || dataStds == null)
        {
            throw new InvalidOperationException("Model not properly fitted. Normalization parameters missing.");
        }

        // Energy (anomaly score) of the normalized rows: -log(sum_k phi_k N(zc | mu_k, sigma_k)) (Zong et al. 2018, Eq. 6)
        var phi = _phi ?? throw new InvalidOperationException("GMM parameters not initialized.");
        var engine = Engine;
        var normalized = AnomalyTensorOps.DivideRow(
            AnomalyTensorOps.SubtractRow(AnomalyTensorOps.ToTensor(X), dataMeans.AsTensor()), dataStds.AsTensor());
        var forward = Forward(normalized);
        int rows = X.Rows;
        var weighted = engine.TensorAdd(ComponentLogDensities(forward.Zc),
            AnomalyTensorOps.BroadcastRow(engine.TensorLog(phi), rows));
        if (_followsPaper) return engine.TensorNegate(engine.TensorLogSumExp(weighted, 1, false)).ToVector();

        // Files of version 0 add 1e-10 to the density
        var floor = Tensor<T>.CreateDefault(new[] { rows, 1 }, NumOps.FromDouble(Math.Log(1e-10)));
        var logTotal = engine.TensorLogSumExp(engine.Concat(new[] { weighted, floor }, 1), 1, false);
        return engine.TensorNegate(logTotal).ToVector();
    }
}
