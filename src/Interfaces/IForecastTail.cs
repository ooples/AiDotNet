namespace AiDotNet.Interfaces;

/// <summary>
/// A tail of a sampled forecast written by the user: the values beyond the outermost quantile level a model was trained
/// on. Set it on <see cref="AiDotNet.Models.Options.ForecastTailOptions.CustomTail"/>.
/// </summary>
/// <remarks>
/// A saved model stores the class name of a custom tail and not the object, so set it again after loading. Clones of a
/// model share the instance, so it must be safe to use from several models at once.
/// </remarks>
public interface IForecastTail
{
    /// <summary>The forecast at one level beyond the model's own.</summary>
    /// <param name="level">The level asked for: below the first of <paramref name="levels"/> or above the last.</param>
    /// <param name="levels">The model's levels, ascending.</param>
    /// <param name="values">The model's forecast at each level, ascending, in the units of the series.</param>
    /// <returns>
    /// A finite value, at most the first of <paramref name="values"/> for a level below, at least the last for one above.
    /// </returns>
    double Quantile(double level, IReadOnlyList<double> levels, IReadOnlyList<double> values);
}
