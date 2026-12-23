using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.LossFunctions;

namespace AiDotNet.Models.Options;

/// <summary>
/// Options for DLinear (Zeng et al. 2023): the forecast is a linear map of a window's trend plus a linear map of the rest.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>The defaults are those of the authors' code, cure-lab/LTSF-Linear.</para>
/// <para><b>For Beginners:</b> Start by choosing how much history the model reads (<see cref="LookbackWindow"/>) and how far
/// ahead it forecasts (<see cref="ForecastHorizon"/>). The number of series comes from the model's architecture.</para>
/// </remarks>
public class DLinearOptions<T> : ModelOptions
{
    /// <summary>Creates the options with the authors' defaults.</summary>
    public DLinearOptions()
    {
    }

    /// <summary>Copies another set of options.</summary>
    /// <param name="other">The options to copy.</param>
    public DLinearOptions(DLinearOptions<T> other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));
        Seed = other.Seed;
        LookbackWindow = other.LookbackWindow;
        ForecastHorizon = other.ForecastHorizon;
        MovingAverageKernel = other.MovingAverageKernel;
        Individual = other.Individual;
        InitialWeights = other.InitialWeights;
        LossFunction = other.LossFunction;
        LearningRate = other.LearningRate;
        Epochs = other.Epochs;
        BatchSize = other.BatchSize;
        GradientClipNorm = other.GradientClipNorm;
    }

    /// <summary>Gets or sets how many past steps the model reads.</summary>
    /// <value>96 by default. The paper's best results use 336.</value>
    [PaperDefault(96, Source = "cure-lab/LTSF-Linear run_longExp.py, --seq_len")]
    public int LookbackWindow { get; set; } = 96;

    /// <summary>Gets or sets how many steps one forecast covers.</summary>
    /// <value>96 by default.</value>
    [PaperDefault(96, Source = "cure-lab/LTSF-Linear run_longExp.py, --pred_len")]
    public int ForecastHorizon { get; set; } = 96;

    /// <summary>Gets or sets the length of the moving average that is the trend of a window.</summary>
    /// <value>25 steps by default. It must be odd; 1 leaves the whole window to the trend.</value>
    [PaperDefault(25, Source = "cure-lab/LTSF-Linear models/DLinear.py: kernel_size = 25")]
    public int MovingAverageKernel { get; set; } = 25;

    /// <summary>Gets or sets whether every series has weights of its own.</summary>
    /// <value>False by default: all series share the same weights.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Shared weights learn from all series together. Turn this on when your series behave very
    /// differently, for example when only some of them have a daily cycle.</para>
    /// </remarks>
    [PaperDefault(false, Source = "cure-lab/LTSF-Linear run_longExp.py, --individual")]
    public bool Individual { get; set; }

    /// <summary>Gets or sets the weights training starts from.</summary>
    /// <value><see cref="LinearForecasterInitialization.Uniform"/> by default, as in the authors' experiments.</value>
    [PaperDefault(LinearForecasterInitialization.Uniform, Source = "cure-lab/LTSF-Linear models/DLinear.py: nn.Linear")]
    public LinearForecasterInitialization InitialWeights { get; set; } = LinearForecasterInitialization.Uniform;

    /// <summary>Gets or sets the training loss.</summary>
    /// <value>Null (the default) is the mean squared error.</value>
    public ILossFunction<T>? LossFunction { get; set; }

    /// <summary>Gets or sets the learning rate of the first epoch. The default schedule halves it after every epoch.</summary>
    /// <value>1e-4 by default. The authors' scripts raise it for some datasets.</value>
    [PaperDefault(1e-4, Source = "cure-lab/LTSF-Linear run_longExp.py, --learning_rate")]
    public double LearningRate { get; set; } = 1e-4;

    /// <summary>Gets or sets how often training goes through the data.</summary>
    /// <value>10 by default.</value>
    [PaperDefault(10, Source = "cure-lab/LTSF-Linear run_longExp.py, --train_epochs")]
    public int Epochs { get; set; } = 10;

    /// <summary>Gets or sets the number of windows per training step.</summary>
    /// <value>32 by default.</value>
    [PaperDefault(32, Source = "cure-lab/LTSF-Linear run_longExp.py, --batch_size")]
    public int BatchSize { get; set; } = 32;

    /// <summary>Gets or sets the largest norm of the gradients of a step; larger ones are scaled down to it.</summary>
    /// <value>0 (the default) means no clipping, as in the reference trainer. Negative values and NaN are refused.</value>
    public double GradientClipNorm { get; set; }

    /// <summary>Checks the options.</summary>
    /// <returns>What is wrong with them; empty when they can be used.</returns>
    public List<string> Validate()
    {
        var errors = new List<string>();
        if (LookbackWindow < 1) errors.Add("LookbackWindow must be at least 1.");
        if (ForecastHorizon < 1) errors.Add("ForecastHorizon must be at least 1.");
        if (MovingAverageKernel < 1 || MovingAverageKernel % 2 == 0) errors.Add("MovingAverageKernel must be odd and at least 1.");
        if (InitialWeights is not (LinearForecasterInitialization.Uniform or LinearForecasterInitialization.Average))
            errors.Add("InitialWeights must be Uniform or Average.");
        if (!(LearningRate > 0)) errors.Add("LearningRate must be positive.");
        if (Epochs < 1 || BatchSize < 1) errors.Add("Epochs and BatchSize must be at least 1.");
        if (!(GradientClipNorm >= 0)) errors.Add("GradientClipNorm must be 0 (no clipping) or a positive number.");
        return errors;
    }
}
