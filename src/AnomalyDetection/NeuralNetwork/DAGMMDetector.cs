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
/// 4. All parts are trained together on the reconstruction error and the energy
/// 5. The anomaly score is the energy, the negative log-likelihood under the GMM
/// </para>
/// <para>
/// <b>When to use:</b>
/// - Complex multivariate data
/// - When you want to model multiple modes of normal behavior
/// - When reconstruction error alone is insufficient
/// </para>
/// <para>
/// The layer sizes and training settings are those of the paper for its KDD Cup data; it uses others for its other data sets,
/// so tune them to yours. With few rows, the default of 200 epochs at a learning rate of 0.0001 is a short training.
/// The paper does not say how weights start; here they start as in PyTorch. There is no official code to compare with.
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
    private static readonly int[] DefaultHiddenSizes = { 60, 30, 10 };
    private static readonly int[] DefaultEstimationSizes = { 10 };

    /// <inheritdoc/>
    /// <remarks>Version 1: the energy trains all parts together, as in the paper (before, it did not train the encoder).</remarks>
    private protected override int ScoringVersion => 1;

    private readonly int _latentDim;
    private readonly int[] _hiddenSizes;
    private readonly int[] _estimationSizes;
    private readonly int _numMixtures;
    private readonly int _epochs;
    private readonly double _learningRate;
    private readonly int _batchSize;
    private readonly double _energyWeight;
    private readonly double _covariancePenalty;
    private readonly ActivationFunction _activation;
    private readonly double _dropoutRate;
    private readonly double _weightDecay;
    private readonly bool _standardize;
    private readonly double _covarianceRegularization;

    // All weights, in the order of MixtureNetwork
    [TrainableParameter]
    private Vector<T>? _weights;
    // The mixture of the training rows: shares, means and covariances, one component after the other
    [Buffer]
    private Vector<T>? _shares;
    [Buffer]
    private Vector<T>? _means;
    [Buffer]
    private Vector<T>? _covariances;
    // What standardizes a row: training means and standard deviations, or zeros and ones
    [Buffer]
    private Vector<T>? _dataMeans;
    [Buffer]
    private Vector<T>? _dataStds;
    private int _inputDim;

    /// <summary>
    /// Gets the latent space dimensions.
    /// </summary>
    public int LatentDim => _latentDim;

    /// <summary>
    /// Gets the number of Gaussian mixtures.
    /// </summary>
    public int NumMixtures => _numMixtures;

    /// <summary>Gets the units of the encoder's hidden layers; the decoder mirrors them.</summary>
    public IReadOnlyList<int> HiddenSizes => Array.AsReadOnly(_hiddenSizes);

    /// <summary>Gets the units of the estimation network's hidden layers.</summary>
    public IReadOnlyList<int> EstimationSizes => Array.AsReadOnly(_estimationSizes);

    /// <summary>Gets the weight of the energy in the objective.</summary>
    public double EnergyWeight => _energyWeight;

    /// <summary>Gets the weight of the penalty on small variances in the objective.</summary>
    public double CovariancePenalty => _covariancePenalty;

    /// <summary>
    /// Creates a new DAGMM anomaly detector.
    /// </summary>
    /// <param name="latentDim">Dimensions of the latent space. Default is 1, the paper's for KDD Cup (section 4.3).</param>
    /// <param name="hiddenSizes">Units of the encoder's hidden layers. Null (the default) means 60, 30 and 10 (section 4.3, KDD Cup). The decoder mirrors them.</param>
    /// <param name="estimationSizes">Units of the estimation network's hidden layers. Null (the default) means one layer of 10 (section 4.3).</param>
    /// <param name="numMixtures">Number of Gaussian mixtures. Default is 4 (section 4.3, KDD Cup).</param>
    /// <param name="epochs">Passes over the training rows. Default is 200 (section 4.3, KDD Cup).</param>
    /// <param name="learningRate">Adam's learning rate. Default is 0.0001 (section 4.3).</param>
    /// <param name="batchSize">
    /// Rows per training step. Default is 1024 (section 4.3, KDD Cup). An incomplete last batch is left out, unless it is the
    /// only one: a mixture of a handful of rows would mislead the training. The paper doesn't mention such batches.
    /// </param>
    /// <param name="contamination">Expected proportion of anomalies, which sets the threshold as in section 4.4. Default is 0.1 (10%), this library's; the paper takes each data set's known share.</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    /// <param name="energyWeight">Weight of the energy in the objective, 0 or more. Default is 0.1 (section 3.4).</param>
    /// <param name="covariancePenalty">Weight of the penalty on small variances, 0 or more. Default is 0.005 (section 3.4).</param>
    /// <param name="activation">Activation of all hidden layers. Default is tanh (section 4.3). Softmax is not supported.</param>
    /// <param name="dropoutRate">Share of the estimation network's hidden units dropped during training, from 0 to below 1. Default is 0.5 (section 4.3).</param>
    /// <param name="weightDecay">Adam's weight decay (an L2 penalty). Default is 0; the paper has none.</param>
    /// <param name="standardize">Whether to scale every column to mean 0 and standard deviation 1 first. Default is true, this library's choice; the paper doesn't say how it scales.</param>
    /// <param name="covarianceRegularization">
    /// Added to the diagonal of every covariance to keep it invertible; more than 0. Default is 1e-6. Not from the paper, which
    /// relies on the penalty alone.
    /// </param>
    /// <exception cref="ArgumentOutOfRangeException">A size, count, weight or rate is outside its range.</exception>
    public DAGMMDetector(int latentDim = 1, int[]? hiddenSizes = null, int[]? estimationSizes = null, int numMixtures = 4,
        int epochs = 200, double learningRate = 0.0001, int batchSize = 1024, double contamination = 0.1, int randomSeed = 42,
        double energyWeight = 0.1, double covariancePenalty = 0.005, ActivationFunction activation = ActivationFunction.Tanh,
        double dropoutRate = 0.5, double weightDecay = 0.0, bool standardize = true, double covarianceRegularization = 1e-6)
        : base(contamination, randomSeed)
    {
        if (latentDim < 1) throw new ArgumentOutOfRangeException(nameof(latentDim), "The latent space needs at least 1 dimension.");
        if (numMixtures < 1) throw new ArgumentOutOfRangeException(nameof(numMixtures), "At least 1 mixture is needed.");
        _hiddenSizes = NeuralOptions.Sizes(hiddenSizes, DefaultHiddenSizes, nameof(hiddenSizes));
        _estimationSizes = NeuralOptions.Sizes(estimationSizes, DefaultEstimationSizes, nameof(estimationSizes));
        NeuralOptions.Training(epochs, learningRate, batchSize, dropoutRate, weightDecay);
        NeuralOptions.Elementwise(activation, nameof(activation));
        if (!(energyWeight >= 0.0 && energyWeight <= double.MaxValue))
        {
            throw new ArgumentOutOfRangeException(nameof(energyWeight), "The weight of the energy must be 0 or more.");
        }

        if (!(covariancePenalty >= 0.0 && covariancePenalty <= double.MaxValue))
        {
            throw new ArgumentOutOfRangeException(nameof(covariancePenalty), "The weight of the penalty must be 0 or more.");
        }

        if (!(covarianceRegularization > 0.0 && covarianceRegularization <= double.MaxValue))
        {
            throw new ArgumentOutOfRangeException(nameof(covarianceRegularization), "The regularization must be more than 0.");
        }

        _latentDim = latentDim;
        _numMixtures = numMixtures;
        _epochs = epochs;
        _learningRate = learningRate;
        _batchSize = batchSize;
        _energyWeight = energyWeight;
        _covariancePenalty = covariancePenalty;
        _activation = activation;
        _dropoutRate = dropoutRate;
        _weightDecay = weightDecay;
        _standardize = standardize;
        _covarianceRegularization = covarianceRegularization;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);
        var rows = NeuralOptions.FiniteRows(X);
        _inputDim = X.Columns;
        (_dataMeans, _dataStds) = NeuralOptions.Scaling(rows, _standardize);
        var input = NeuralOptions.Scale(rows, _dataMeans, _dataStds);
        var network = MixtureNetwork<T>.Create(Blocks(), _random);
        foreach (var batch in NeuralOptions.Batches(X.Rows, _batchSize, _epochs, _random))
        {
            network.Train(AnomalyTensorOps.SelectRows(input, batch), _random, _energyWeight, _covariancePenalty,
                _covarianceRegularization, _learningRate, _weightDecay);
        }

        // The mixture of all training rows, without dropout
        double[] features = network.Features(input);
        var mixture = MixtureEnergy.Fit(features, network.Memberships(features), _numMixtures, _covarianceRegularization);
        _weights = network.Parameters;
        _shares = AnomalyTensorOps.FromDoubles<T>(mixture.Shares, mixture.Shares.Length).ToVector();
        _means = AnomalyTensorOps.FromDoubles<T>(mixture.Means, mixture.Means.Length).ToVector();
        _covariances = AnomalyTensorOps.FromDoubles<T>(mixture.Covariances, mixture.Covariances.Length).ToVector();
        SetThresholdFromContamination(Score(rows));
        _isFitted = true;
    }

    /// <inheritdoc/>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        ValidateInput(X);
        if (X.Columns != _inputDim)
        {
            throw new ArgumentException($"Input has {X.Columns} features, but model was fitted with {_inputDim} features.", nameof(X));
        }

        return Score(NeuralOptions.FiniteRows(X));
    }

    private Vector<T> Score(Tensor<T> rows)
    {
        if (_weights is not { } weights || _shares is not { } shares || _means is not { } means || _covariances is not { } covariances)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        double[] features = MixtureNetwork<T>.Restore(Blocks(), weights).Features(NeuralOptions.Scale(rows, _dataMeans, _dataStds));
        var mixture = new MixtureEnergy(AnomalyTensorOps.ToDoubles(shares.AsTensor()), AnomalyTensorOps.ToDoubles(means.AsTensor()),
            AnomalyTensorOps.ToDoubles(covariances.AsTensor()));
        double[] energies = mixture.Energies(features);
        return AnomalyTensorOps.FromDoubles<T>(energies, energies.Length).ToVector();
    }

    private DenseBlock[][] Blocks()
        => MixtureNetwork<T>.Blocks(_inputDim, _hiddenSizes, _latentDim, _estimationSizes, _numMixtures, _activation, _dropoutRate);

    /// <inheritdoc/>
    /// <remarks>Allocates the weights with the restored input width, so that saved values can be loaded into a fresh instance.</remarks>
    protected override void PrepareFittedShapesForRestore()
    {
        if (_inputDim > 0 && _weights is null) _weights = new Vector<T>(Blocks().Sum(part => part.Sum(b => b.ParameterCount)));
    }
}
