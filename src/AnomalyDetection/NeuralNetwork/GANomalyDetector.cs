using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.NeuralNetwork;

/// <summary>
/// Detects anomalies with GANomaly: rows are encoded, reconstructed and encoded again, and a row whose two codes differ is an
/// anomaly.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> An encoder squeezes a row into a few numbers, the code. A decoder rebuilds the row from it, and a second
/// encoder squeezes the rebuilt row again. Trained on normal rows, all three work well for normal rows, and the two codes agree.
/// For an anomaly they don't. While training, a fourth network, the discriminator, tries to tell rebuilt rows from real ones,
/// which pushes the others to rebuild rows well.
/// </para>
/// <para>
/// Training minimizes the paper's equation 4: the difference between the discriminator's features of real and rebuilt rows, the
/// absolute difference between the rows, and the difference between the codes, with the weights 1, 50 and 1.
/// </para>
/// <para>
/// The paper works on images with convolutions; here every layer is fully connected. The activations and the places of batch
/// normalization are the paper's, but a rebuilt row is not squeezed between -1 and 1 as an image is. The layer sizes and the
/// number of epochs are this library's, because the paper's fit images. The authors' program also rescales the scores of a test
/// set to lie between 0 and 1; this class doesn't, so that a row's score does not depend on the other rows.
/// </para>
/// <para>
/// Reference: Akcay, S., Atapour-Abarghouei, A., and Breckon, T. P. (2018).
/// "GANomaly: Semi-Supervised Anomaly Detection via Adversarial Training." ACCV.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.GAN)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("GANomaly: Semi-Supervised Anomaly Detection via Adversarial Training", "https://doi.org/10.1007/978-3-030-20893-6_39", Year = 2018, Authors = "Samet Akcay, Amir Atapour-Abarghouei, Toby P. Breckon")]
public partial class GANomalyDetector<T> : AnomalyDetectorBase<T>
{
    private static readonly int[] DefaultHiddenSizes = { 64 };

    private readonly int _latentDim;
    private readonly int[] _hiddenSizes;
    private readonly int _epochs;
    private readonly double _learningRate;
    private readonly double _adversarialWeight;
    private readonly double _contextualWeight;
    private readonly double _encoderWeight;
    private readonly GANomalyVariant _variant;
    private readonly int _batchSize;
    private readonly bool _batchNormalization;
    private readonly double _leakySlope;
    private readonly double _firstMomentDecay;
    private readonly ActivationFunction _outputActivation;
    private readonly bool _standardize;

    // All weights and running statistics, in the order of ReencodingNetwork
    [TrainableParameter]
    private Vector<T>? _weights;
    [Buffer]
    private Vector<T>? _runningStatistics;
    // What standardizes a row: training means and standard deviations, or zeros and ones
    [Buffer]
    private Vector<T>? _dataMeans;
    [Buffer]
    private Vector<T>? _dataStds;
    private int _inputDim;

    /// <summary>
    /// Gets the latent dimensions.
    /// </summary>
    public int LatentDim => _latentDim;

    /// <summary>Gets the units of the encoders' and the discriminator's hidden layers; the decoder mirrors them.</summary>
    public IReadOnlyList<int> HiddenSizes => Array.AsReadOnly(_hiddenSizes);

    /// <summary>Gets which settings are used where the paper and the authors' program differ.</summary>
    public GANomalyVariant Variant => _variant;

    /// <summary>Gets Adam's learning rate.</summary>
    public double LearningRate => _learningRate;

    /// <summary>
    /// Creates a new GANomaly anomaly detector.
    /// </summary>
    /// <param name="latentDim">Dimensions of the latent space. Default is 32.</param>
    /// <param name="hiddenSizes">
    /// Units of the hidden layers of the encoders and the discriminator. Null (the default) means one layer of 64. The decoder
    /// mirrors them.
    /// </param>
    /// <param name="epochs">
    /// Passes over the training rows. Default is 100. The paper uses 15 to 25 for tens of thousands of images.
    /// </param>
    /// <param name="learningRate">Adam's learning rate. Null (the default) means the variant's: 0.002 or 0.0002.</param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    /// <param name="adversarialWeight">Weight of the difference in the discriminator's features. Default is 1 (paper).</param>
    /// <param name="contextualWeight">Weight of the absolute difference between a row and its reconstruction. Default is 50 (paper).</param>
    /// <param name="encoderWeight">Weight of the difference between the two codes. Default is 1 (paper).</param>
    /// <param name="variant">
    /// Whether to follow the paper (the default) or its authors' program where they differ: the learning rate, the distance
    /// between the codes that is the score, and restarting a perfect discriminator.
    /// </param>
    /// <param name="batchSize">
    /// Rows per training step. Default is 64 (the authors' program). An incomplete last batch is left out, as there, unless it is
    /// the only one.
    /// </param>
    /// <param name="batchNormalization">
    /// Whether the hidden layers normalize their batch, except the first of the encoders and the discriminator. Default is true
    /// (paper).
    /// </param>
    /// <param name="leakySlope">Slope of the leaky ReLU for negative values, from 0 to 1. Default is 0.2 (the authors' program).</param>
    /// <param name="firstMomentDecay">Adam's first decay rate, from 0 to below 1. Default is 0.5 (paper).</param>
    /// <param name="outputActivation">Activation of the rebuilt rows. Default is the identity. The paper's tanh suits data within -1 and 1.</param>
    /// <param name="standardize">Whether to scale every column to mean 0 and standard deviation 1 first. Default is true.</param>
    /// <exception cref="ArgumentOutOfRangeException">A size, count, weight or rate is outside its range.</exception>
    public GANomalyDetector(int latentDim = 32, int[]? hiddenSizes = null, int epochs = 100, double? learningRate = null,
        double contamination = 0.1, int randomSeed = 42, double adversarialWeight = 1, double contextualWeight = 50,
        double encoderWeight = 1, GANomalyVariant variant = GANomalyVariant.Paper, int batchSize = 64, bool batchNormalization = true,
        double leakySlope = 0.2, double firstMomentDecay = 0.5, ActivationFunction outputActivation = ActivationFunction.Identity,
        bool standardize = true)
        : base(contamination, randomSeed)
    {
        if (latentDim < 1) throw new ArgumentOutOfRangeException(nameof(latentDim), "The latent space needs at least 1 dimension.");
        if (variant is not (GANomalyVariant.Paper or GANomalyVariant.AuthorsCode))
        {
            throw new ArgumentOutOfRangeException(nameof(variant), variant, "Unknown variant.");
        }

        _hiddenSizes = NeuralOptions.Sizes(hiddenSizes, DefaultHiddenSizes, nameof(hiddenSizes));
        _learningRate = learningRate ?? (variant == GANomalyVariant.Paper ? 0.002 : 0.0002);
        NeuralOptions.Training(epochs, _learningRate, batchSize, 0.0, 0.0);
        NeuralOptions.Elementwise(outputActivation, nameof(outputActivation));
        LossWeight(adversarialWeight, nameof(adversarialWeight));
        LossWeight(contextualWeight, nameof(contextualWeight));
        LossWeight(encoderWeight, nameof(encoderWeight));
        if (!(leakySlope >= 0.0 && leakySlope <= 1.0)) throw new ArgumentOutOfRangeException(nameof(leakySlope), "The slope must be from 0 to 1.");
        if (!(firstMomentDecay >= 0.0 && firstMomentDecay < 1.0))
        {
            throw new ArgumentOutOfRangeException(nameof(firstMomentDecay), "Adam's decay rate must be from 0 to below 1.");
        }

        _latentDim = latentDim;
        _epochs = epochs;
        _adversarialWeight = adversarialWeight;
        _contextualWeight = contextualWeight;
        _encoderWeight = encoderWeight;
        _variant = variant;
        _batchSize = batchSize;
        _batchNormalization = batchNormalization;
        _leakySlope = leakySlope;
        _firstMomentDecay = firstMomentDecay;
        _outputActivation = outputActivation;
        _standardize = standardize;
    }

    private static void LossWeight(double weight, string name)
    {
        if (!(weight >= 0.0 && weight <= double.MaxValue)) throw new ArgumentOutOfRangeException(name, "The weight of a loss must be 0 or more.");
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);
        var rows = NeuralOptions.FiniteRows(X);
        if (_batchNormalization && Math.Min(X.Rows, _batchSize) < 2)
        {
            throw new ArgumentException("Batch normalization needs batches of at least 2 rows. Turn it off to train on one row.", nameof(X));
        }

        _inputDim = X.Columns;
        (_dataMeans, _dataStds) = NeuralOptions.Scaling(rows, _standardize);
        var input = NeuralOptions.Scale(rows, _dataMeans, _dataStds);
        var network = ReencodingNetwork<T>.Create(Blocks(), _random);
        foreach (var batch in NeuralOptions.Batches(X.Rows, _batchSize, _epochs, _random))
        {
            network.Train(AnomalyTensorOps.SelectRows(input, batch), _random, _adversarialWeight, _contextualWeight, _encoderWeight,
                _learningRate, _firstMomentDecay, _variant == GANomalyVariant.AuthorsCode);
        }

        _weights = network.Parameters;
        _runningStatistics = network.Statistics;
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
        if (_weights is not { } weights) throw new InvalidOperationException("Model not properly fitted.");
        var network = ReencodingNetwork<T>.Restore(Blocks(), weights, _runningStatistics ?? new Vector<T>(0));
        var differences = network.CodeDifferences(NeuralOptions.Scale(rows, _dataMeans, _dataStds));
        var engine = AiDotNetEngine.Current;
        var axis = new[] { 1 };
        return (_variant == GANomalyVariant.Paper
            ? engine.ReduceSum(engine.TensorAbs(differences), axis, false)
            : engine.ReduceMean(engine.TensorSquare(differences), axis, false)).ToVector();
    }

    private DenseBlock[][] Blocks() => ReencodingNetwork<T>.Blocks(_inputDim, _hiddenSizes, _latentDim, _outputActivation, _leakySlope,
        _batchNormalization);

    /// <inheritdoc/>
    /// <remarks>Allocates the weights with the restored input width, so that saved values can be loaded into a fresh instance.</remarks>
    protected override void PrepareFittedShapesForRestore()
    {
        if (_inputDim > 0 && _weights is null) _weights = new Vector<T>(Blocks().Sum(part => part.Sum(b => b.ParameterCount)));
    }
}
