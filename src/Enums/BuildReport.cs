namespace AiDotNet.Enums;

/// <summary>
/// The reports and audits a build can make next to training. None of them changes the model.
/// </summary>
[Flags]
public enum BuildReport
{
    /// <summary>No report.</summary>
    None = 0,

    /// <summary>The configured regression, classification, distance and similarity metrics on the test partition.</summary>
    Metrics = 1,

    /// <summary>The evaluation of a clustering model.</summary>
    ClusteringEvaluation = 2,

    /// <summary>The financial evaluation of a forecasting model.</summary>
    FinancialEvaluation = 4,

    /// <summary>The drift report of the configured drift detector.</summary>
    Drift = 8,

    /// <summary>The samples picked by the configured active-learning strategy.</summary>
    ActiveLearning = 16,

    /// <summary>The samples picked by the configured query strategy.</summary>
    QueryStrategy = 32,

    /// <summary>The size and accuracy report of the configured compression strategy.</summary>
    ModelCompression = 64,

    /// <summary>The report of the configured time-series decomposition.</summary>
    TimeSeriesDecomposition = 128,

    /// <summary>The faithfulness report of the configured model explainer.</summary>
    Explanation = 256,

    /// <summary>The report of the configured adversarial attacks.</summary>
    AdversarialRobustness = 512,

    /// <summary>The report of the configured certified defense.</summary>
    CertifiedRobustness = 1024,

    /// <summary>How well earlier tasks are kept in continual learning.</summary>
    ContinualRetention = 2048,

    /// <summary>The loss attribution of the profiling configuration.</summary>
    LossAttribution = 4096,

    /// <summary>How well a quantized model keeps the original's behaviour.</summary>
    QuantizationRetention = 8192,

    /// <summary>The training monitor's check for issues.</summary>
    TrainingMonitorCheck = 16384,

    /// <summary>The link from the data version to the experiment run, and the hyperparameter record.</summary>
    ExperimentRecord = 32768,

    /// <summary>Every report.</summary>
    All = 65535,
}
