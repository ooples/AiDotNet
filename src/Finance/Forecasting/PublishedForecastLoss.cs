using AiDotNet.LossFunctions;

namespace AiDotNet.Finance.Forecasting;

/// <summary>
/// The default loss of a forecaster that trains with its paper's own objective: it marks that the caller chose no loss.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// A forecaster declares its published objective while its loss is this type, and trains its point forecast with any
/// other loss. The type travels with the model's loss, so a clone keeps the choice and
/// <c>SetLossFunction</c> changes it. Called directly, it is the mean squared error of the point forecast.
/// </remarks>
internal sealed class PublishedForecastLoss<T> : MeanSquaredErrorLoss<T>
{
}
