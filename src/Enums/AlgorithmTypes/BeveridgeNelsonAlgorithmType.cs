namespace AiDotNet.Enums.AlgorithmTypes;

/// <summary>
/// Represents different algorithm types for Beveridge-Nelson decomposition of time series data.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Beveridge-Nelson decomposition is a technique used in economics and finance to separate 
/// time series data (like stock prices or GDP over time) into two main components:
/// 
/// 1. Permanent Component (Trend) - The long-lasting changes that persist indefinitely
/// 2. Temporary Component (Cycle) - The short-term fluctuations that eventually fade away
/// 
/// Unlike other decomposition methods that might look at regular patterns (like seasonality), 
/// Beveridge-Nelson focuses on distinguishing between changes that will have lasting effects 
/// versus those that will eventually reverse.
/// 
/// For example, when analyzing a company's stock price:
/// - A permanent component might be fundamental improvements in the company's business model
/// - A temporary component might be short-term market excitement that will eventually subside
/// 
/// This enum lists different algorithmic approaches to performing this type of decomposition.
/// </para>
/// </remarks>
public enum BeveridgeNelsonAlgorithmType
{
    /// <summary>
    /// An autoregression of the changes of the series, fitted by least squares; BIC chooses the number of lags.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> The next change is estimated from the last few changes. This needs no settings.</para>
    /// </remarks>
    Standard,

    /// <summary>
    /// An ARIMA model with the settings you choose, fitted by exact maximum likelihood.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This model can also learn from its past surprises, which often needs fewer numbers than a long
    /// autoregression.</para>
    /// </remarks>
    ARIMA,

    /// <summary>
    /// An autoregression of the changes of several series together.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Other series can tell where the main one is heading, for example unemployment for output.</para>
    /// </remarks>
    Multivariate
}
