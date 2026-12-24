namespace AiDotNet.Enums;

/// <summary>The loss that histogram gradient boosting regression reduces.</summary>
public enum HistGradientBoostingLoss
{
    /// <summary>Squared error; predicts the mean.</summary>
    SquaredError,

    /// <summary>Absolute error; predicts the median and is not thrown off by outliers.</summary>
    AbsoluteError,

    /// <summary>Gamma deviance, for positive targets whose spread grows with their size, such as claim amounts.</summary>
    Gamma,

    /// <summary>Poisson deviance, for counts; the targets must not be negative.</summary>
    Poisson,

    /// <summary>Quantile loss; predicts the quantile given in the options.</summary>
    Quantile,
}
