using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Validation;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>Pretrains an encoder in a few chained calls.</summary>
/// <typeparam name="T">The numeric type used for computations (typically float or double).</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Without <see cref="WithMethod"/> it uses <see cref="SimCLR{T}"/>.</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Optimization)]
[ModelTask(ModelTask.Embedding)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("A Simple Framework for Contrastive Learning of Visual Representations", "https://arxiv.org/abs/2002.05709", Year = 2020, Authors = "Ting Chen, Simon Kornblith, Mohammad Norouzi, Geoffrey Hinton")]
public class SelfSupervisedLearningPretrainingPipeline<T>
{
    private readonly INeuralNetwork<T> _encoder;
    private readonly int _encoderOutputDim;
    private readonly SelfSupervisedLearningConfig<T> _config = new();

    /// <summary>Raised after every epoch, with its number, the number of all epochs and its mean loss.</summary>
    public event Action<int, int, T>? OnProgress;

    /// <summary>Creates the pipeline.</summary>
    /// <param name="encoder">The network that learns.</param>
    /// <param name="encoderOutputDim">The width of its output.</param>
    public SelfSupervisedLearningPretrainingPipeline(INeuralNetwork<T> encoder, int encoderOutputDim)
    {
        Guard.NotNull(encoder);
        Guard.Positive(encoderOutputDim);
        _encoder = encoder;
        _encoderOutputDim = encoderOutputDim;
    }

    /// <summary>Chooses the method.</summary>
    /// <param name="method">A method made for the encoder of this pipeline.</param>
    public SelfSupervisedLearningPretrainingPipeline<T> WithMethod(ISelfSupervisedLearningMethod<T> method)
    {
        Guard.NotNull(method);
        if (!ReferenceEquals(method.GetEncoder(), _encoder))
            throw new ArgumentException("The method trains another encoder than this pipeline.", nameof(method));
        _config.Method = method;
        return this;
    }

    /// <summary>Changes the settings.</summary>
    /// <param name="configure">Receives the settings.</param>
    public SelfSupervisedLearningPretrainingPipeline<T> WithConfig(Action<SelfSupervisedLearningConfig<T>> configure)
    {
        Guard.NotNull(configure);
        configure(_config);
        return this;
    }

    /// <summary>Pretrains on samples held in one tensor.</summary>
    /// <param name="data">The samples, <c>[samples, ...]</c>.</param>
    /// <param name="evaluation">Labelled data for the evaluations, or null.</param>
    public SelfSupervisedLearningResult<T> Train(Tensor<T> data, SelfSupervisedLearningEvaluationData<T>? evaluation = null)
        => CreateSession().Train(data, evaluation);

    /// <summary>Pretrains on batches a loader makes.</summary>
    /// <param name="dataLoader">Returns the batches of an epoch.</param>
    /// <param name="evaluation">Labelled data for the evaluations, or null.</param>
    public SelfSupervisedLearningResult<T> Train(Func<IEnumerable<Tensor<T>>> dataLoader, SelfSupervisedLearningEvaluationData<T>? evaluation = null)
        => CreateSession().Train(dataLoader, evaluation);

    private SelfSupervisedLearningSession<T> CreateSession()
    {
        var method = _config.Method ?? new SimCLR<T>(_encoder, _encoderOutputDim, _config);
        var session = new SelfSupervisedLearningSession<T>(method, _config);
        int epochs = _config.PretrainingEpochs ?? (method as SelfSupervisedLearningMethodBase<T>)?.PlannedEpochs ?? 100;
        session.OnEpochEnd += (epoch, loss) => OnProgress?.Invoke(epoch, epochs, loss);
        return session;
    }
}
