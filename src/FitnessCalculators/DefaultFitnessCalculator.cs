namespace AiDotNet.FitnessCalculators;

/// <summary>
/// The fitness calculator of options whose user chose none, told apart by its type from an R-squared calculator that
/// was chosen. An optimizer then scores a neural network by its validation loss; any other model is scored by R-squared.
/// </summary>
internal sealed class DefaultFitnessCalculator<T, TInput, TOutput> : RSquaredFitnessCalculator<T, TInput, TOutput>
{
}
