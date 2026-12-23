using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.NeuralNetwork;

/// <summary>
/// Detects anomalies with AnoGAN: a generative adversarial network learns to make rows like the training rows, and a row that
/// it cannot reproduce is an anomaly.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Two networks train against each other. The generator turns random numbers, the code, into made-up
/// rows, and the discriminator tells made-up rows from real ones. In the end the generator makes rows that look like the
/// training data. To score a row, the detector searches the code whose made-up row comes closest to it. Normal rows have such
/// a code; anomalies don't, so a large remaining difference means an anomaly.
/// </para>
/// <para>
/// The score follows the paper: (1 - λ) times the summed absolute difference between the row and the generated one, plus λ
/// times the summed absolute difference between what a hidden layer of the discriminator answers for the two. The search runs
/// from several starting codes and keeps the best, because a single one can get stuck.
/// </para>
/// <para>
/// The paper works on images with convolutions. For tables, the layers and training settings are those of PyOD's AnoGAN. PyOD
/// scores differently: it keeps training the networks while it scores the training rows, and compares every new row with one
/// fixed generated row. This class follows the paper there, so its scores are not PyOD's.
/// </para>
/// <para>
/// Scoring takes a search per row, so it is slow compared with other detectors. Fewer inference steps or restarts speed it up.
/// </para>
/// <para>
/// Reference: Schlegl, T., Seeböck, P., Waldstein, S. M., Schmidt-Erfurth, U., and Langs, G. (2017).
/// "Unsupervised Anomaly Detection with Generative Adversarial Networks to Guide Marker Discovery." IPMI.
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
    // Rows searched at a time, which bounds the memory of scoring
    private const int SearchRows = 1024;

    private static readonly int[] DefaultGeneratorSizes = { 20, 10, 3, 10, 20 };
    private static readonly int[] DefaultDiscriminatorSizes = { 20, 10, 5 };

    private readonly int _latentDim;
    private readonly int[] _generatorSizes;
    private readonly int[] _discriminatorSizes;
    private readonly int _epochs;
    private readonly double _learningRate;
    private readonly int _inferenceSteps;
    private readonly double _discriminationWeight;
    private readonly int _batchSize;
    private readonly double _inferenceLearningRate;
    private readonly double _dropoutRate;
    private readonly ActivationFunction _activation;
    private readonly ActivationFunction _outputActivation;
    private readonly double _realLabel;
    private readonly double _firstMomentDecay;
    private readonly int _featureLayer;
    private readonly int _restarts;
    private readonly bool _standardize;

    // All weights, the generator's first
    [TrainableParameter]
    private Vector<T>? _weights;
    // The codes every search starts from, one after the other
    [Buffer]
    private Vector<T>? _startCodes;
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

    /// <summary>Gets the units of the generator's hidden layers.</summary>
    public IReadOnlyList<int> GeneratorSizes => Array.AsReadOnly(_generatorSizes);

    /// <summary>Gets the units of the discriminator's hidden layers.</summary>
    public IReadOnlyList<int> DiscriminatorSizes => Array.AsReadOnly(_discriminatorSizes);

    /// <summary>
    /// Gets λ, the weight of the discrimination loss in the anomaly score (1 - λ weights the residual loss).
    /// </summary>
    public double DiscriminationWeight => _discriminationWeight;

    /// <summary>Gets the steps of the search for a row's code.</summary>
    public int InferenceSteps => _inferenceSteps;

    /// <summary>Gets the number of codes every search starts from.</summary>
    public int Restarts => _restarts;

    /// <summary>Gets the discriminator's hidden layer, counted from 1, that describes a row for the score.</summary>
    public int FeatureLayer => _featureLayer;

    /// <summary>
    /// Creates a new AnoGAN anomaly detector.
    /// </summary>
    /// <param name="latentDim">Numbers in a code, the generator's input. Default is 2 (PyOD).</param>
    /// <param name="generatorSizes">Units of the generator's hidden layers. Null (the default) means 20, 10, 3, 10 and 20 (PyOD).</param>
    /// <param name="discriminatorSizes">Units of the discriminator's hidden layers. Null (the default) means 20, 10 and 5 (PyOD).</param>
    /// <param name="epochs">Passes over the training rows. Default is 500 (PyOD).</param>
    /// <param name="learningRate">Adam's learning rate for both networks. Default is 0.001 (PyOD).</param>
    /// <param name="inferenceSteps">Steps of the search for a row's code. Default is the paper's 500. PyOD uses 20.</param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    /// <param name="discriminationWeight">
    /// λ of the anomaly score, from 0 to 1: the weight of the difference in the discriminator's features against the difference
    /// between the rows. Default is the paper's 0.1.
    /// </param>
    /// <param name="batchSize">Rows per training step. Default is 32 (PyOD). An incomplete last batch is used too.</param>
    /// <param name="inferenceLearningRate">Adam's learning rate for the code during the search. Default is 0.01 (PyOD).</param>
    /// <param name="dropoutRate">
    /// Share of inputs and hidden units dropped during training, from 0 to below 1. Default is 0.2 (PyOD). As there, the units
    /// before the last layer of each network are kept.
    /// </param>
    /// <param name="activation">Activation of the hidden layers. Default is tanh (PyOD). Softmax is not supported.</param>
    /// <param name="outputActivation">Activation of the generated rows. Default is the identity (PyOD). Softmax is not supported.</param>
    /// <param name="realLabel">
    /// What the discriminator learns to answer for real rows, above 0 and at most 1. Default is 0.9 (PyOD); less than 1 keeps it
    /// from becoming too certain for the generator to learn from.
    /// </param>
    /// <param name="firstMomentDecay">
    /// Adam's first decay rate in training, from 0 to below 1. Default is 0.9 (PyOD). Image networks often use 0.5.
    /// </param>
    /// <param name="featureLayer">
    /// The discriminator's hidden layer, counted from 1, whose output describes a row for the score. Null (the default) means the
    /// last one. The paper only asks for an intermediate layer.
    /// </param>
    /// <param name="restarts">Codes every search starts from. Default is 8, this library's; the paper and PyOD use 1.</param>
    /// <param name="standardize">
    /// Whether to scale every column to mean 0 and standard deviation 1 first. Default is true; PyOD's is false, with which
    /// columns of large values hide the others.
    /// </param>
    /// <exception cref="ArgumentOutOfRangeException">A size, count, weight or rate is outside its range.</exception>
    public AnoGANDetector(int latentDim = 2, int[]? generatorSizes = null, int[]? discriminatorSizes = null, int epochs = 500,
        double learningRate = 0.001, int inferenceSteps = 500, double contamination = 0.1, int randomSeed = 42,
        double discriminationWeight = 0.1, int batchSize = 32, double inferenceLearningRate = 0.01, double dropoutRate = 0.2,
        ActivationFunction activation = ActivationFunction.Tanh, ActivationFunction outputActivation = ActivationFunction.Identity,
        double realLabel = 0.9, double firstMomentDecay = 0.9, int? featureLayer = null, int restarts = 8, bool standardize = true)
        : base(contamination, randomSeed)
    {
        if (latentDim < 1) throw new ArgumentOutOfRangeException(nameof(latentDim), "A code needs at least 1 number.");
        _generatorSizes = NeuralOptions.Sizes(generatorSizes, DefaultGeneratorSizes, nameof(generatorSizes));
        _discriminatorSizes = NeuralOptions.Sizes(discriminatorSizes, DefaultDiscriminatorSizes, nameof(discriminatorSizes));
        NeuralOptions.Training(epochs, learningRate, batchSize, dropoutRate, 0.0);
        NeuralOptions.Elementwise(activation, nameof(activation));
        NeuralOptions.Elementwise(outputActivation, nameof(outputActivation));
        if (inferenceSteps < 1) throw new ArgumentOutOfRangeException(nameof(inferenceSteps), "The search needs at least 1 step.");
        if (!(discriminationWeight >= 0.0 && discriminationWeight <= 1.0))
        {
            throw new ArgumentOutOfRangeException(nameof(discriminationWeight), "The weight must be from 0 to 1. The paper uses 0.1.");
        }

        if (!(inferenceLearningRate > 0.0 && inferenceLearningRate <= double.MaxValue))
        {
            throw new ArgumentOutOfRangeException(nameof(inferenceLearningRate), "The learning rate of the search must be more than 0.");
        }

        if (!(realLabel > 0.0 && realLabel <= 1.0))
        {
            throw new ArgumentOutOfRangeException(nameof(realLabel), "The label of real rows must be above 0 and at most 1.");
        }

        if (!(firstMomentDecay >= 0.0 && firstMomentDecay < 1.0))
        {
            throw new ArgumentOutOfRangeException(nameof(firstMomentDecay), "Adam's decay rate must be from 0 to below 1.");
        }

        if (featureLayer < 1 || featureLayer > _discriminatorSizes.Length)
        {
            throw new ArgumentOutOfRangeException(nameof(featureLayer),
                $"The feature layer must be from 1 to {_discriminatorSizes.Length}, the discriminator's hidden layers.");
        }

        if (restarts < 1) throw new ArgumentOutOfRangeException(nameof(restarts), "The search needs at least 1 starting code.");
        _latentDim = latentDim;
        _epochs = epochs;
        _learningRate = learningRate;
        _inferenceSteps = inferenceSteps;
        _discriminationWeight = discriminationWeight;
        _batchSize = batchSize;
        _inferenceLearningRate = inferenceLearningRate;
        _dropoutRate = dropoutRate;
        _activation = activation;
        _outputActivation = outputActivation;
        _realLabel = realLabel;
        _firstMomentDecay = firstMomentDecay;
        _featureLayer = featureLayer ?? _discriminatorSizes.Length;
        _restarts = restarts;
        _standardize = standardize;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);
        var rows = NeuralOptions.FiniteRows(X);
        _inputDim = X.Columns;
        (_dataMeans, _dataStds) = NeuralOptions.Scaling(rows, _standardize);
        var input = NeuralOptions.Scale(rows, _dataMeans, _dataStds);
        var network = AdversarialNetwork<T>.Create(Blocks(), _dropoutRate, _random);
        foreach (var batch in NeuralOptions.Batches(X.Rows, _batchSize, _epochs, _random, keepIncomplete: true))
        {
            network.Train(AnomalyTensorOps.SelectRows(input, batch), Codes(batch.Length), _random, _realLabel, _learningRate,
                _firstMomentDecay);
        }

        _weights = network.Parameters;
        _startCodes = Codes(_restarts).ToVector();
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
        if (_weights is not { } weights || _startCodes is not { } codes) throw new InvalidOperationException("Model not properly fitted.");
        var network = AdversarialNetwork<T>.Restore(Blocks(), weights);
        var input = NeuralOptions.Scale(rows, _dataMeans, _dataStds);
        double[] starts = AnomalyTensorOps.ToDoubles(codes.AsTensor());
        int count = rows.Shape[0];
        var scores = new double[count];
        for (int start = 0; start < count; start += SearchRows)
        {
            int[] part = Enumerable.Range(start, Math.Min(SearchRows, count - start)).ToArray();
            network.Search(AnomalyTensorOps.SelectRows(input, part), starts, _inferenceSteps, _inferenceLearningRate,
                _discriminationWeight, _featureLayer).CopyTo(scores, start);
        }

        return AnomalyTensorOps.FromDoubles<T>(scores, count).ToVector();
    }

    // Uniform between 0 and 1, as in PyOD; the paper only says uniform
    private Tensor<T> Codes(int count)
    {
        var codes = new double[count * _latentDim];
        for (int i = 0; i < codes.Length; i++) codes[i] = _random.NextDouble();
        return AnomalyTensorOps.FromDoubles<T>(codes, count, _latentDim);
    }

    private DenseBlock[][] Blocks() => AdversarialNetwork<T>.Blocks(_inputDim, _latentDim, _generatorSizes, _discriminatorSizes,
        _activation, _outputActivation, _dropoutRate);

    /// <inheritdoc/>
    /// <remarks>Allocates the weights with the restored input width, so that saved values can be loaded into a fresh instance.</remarks>
    protected override void PrepareFittedShapesForRestore()
    {
        if (_inputDim > 0 && _weights is null) _weights = new Vector<T>(Blocks().Sum(part => part.Sum(b => b.ParameterCount)));
    }
}
