namespace AiDotNet.Enums;

/// <summary>How the number of lags of a vector autoregression is chosen, from 1 up to a maximum.</summary>
public enum LagSelectionCriterion
{
    /// <summary>The Bayesian information criterion, which prefers few lags.</summary>
    Bic = 0,

    /// <summary>Akaike's information criterion, which allows more lags.</summary>
    Aic = 1,

    /// <summary>The Hannan-Quinn criterion, between the other two.</summary>
    HannanQuinn = 2,

    /// <summary>Akaike's final prediction error.</summary>
    FinalPredictionError = 3,

    /// <summary>No choice: the maximum is used.</summary>
    None = 4
}
