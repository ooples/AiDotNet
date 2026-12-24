using AiDotNet.Interfaces;

namespace AiDotNet.Kernels;

/// <summary>
/// A kernel with settings that belong to columns of the data, such as one length scale per feature, or that wraps kernels
/// that may have them.
/// </summary>
/// <typeparam name="T">The numeric type of the kernel inputs.</typeparam>
/// <remarks>
/// Implement this alongside <see cref="IKernelFunction{T}"/> when the kernel has settings indexed by input column.
/// A kernel independent of the original columns can implement <see cref="IKernelFunction{T}"/> alone.
/// </remarks>
public interface IColumnKernel<T>
{
    /// <summary>
    /// The same kernel for data that holds only some of the columns.
    /// </summary>
    /// <param name="active">The columns that are left, in the order the data has them.</param>
    /// <param name="inputFeatures">The number of columns of the full data, or 0 when it is not known.</param>
    /// <returns>A kernel for the selected input, leaving the original kernel unchanged.</returns>
    /// <exception cref="NotSupportedException">This kernel cannot represent the requested subset.</exception>
    IKernelFunction<T> SelectColumns(int[] active, int inputFeatures);
}

/// <summary>Maps the settings of a kernel, which are written for the full data, to the selected columns.</summary>
internal static class KernelColumnSelection
{
    /// <summary>The kernel to use on data cut to <paramref name="active"/>.</summary>
    public static IKernelFunction<T> SelectColumns<T>(this IKernelFunction<T> kernel, int[] active, int inputFeatures)
    {
        if (kernel is not IColumnKernel<T> withSettings) return kernel;
        if (active.Length == inputFeatures && active.SequenceEqual(Enumerable.Range(0, inputFeatures))) return kernel;
        return withSettings.SelectColumns((int[])active.Clone(), inputFeatures);
    }

    /// <summary>Checks that a kernel has settings for every column of the full data.</summary>
    public static void RequireFullWidth(object kernel, int settings, int[] active, int inputFeatures)
    {
        bool fits = inputFeatures > 0
            ? settings == inputFeatures
            : settings > active.Max() && settings != active.Length;
        if (fits) return;
        string width = inputFeatures > 0 ? inputFeatures.ToString() : "more than " + active.Max();
        throw new ArgumentException(
            $"{kernel.GetType().Name} has settings for {settings} features, but the full data has {width}. Give it settings " +
            $"for every column of the full data, not for the {active.Length} selected ones: the model picks those it uses.");
    }

    /// <summary>
    /// Cuts a group of columns: the places it now has in the data, and which of its own members are left.
    /// </summary>
    public static (int[] Columns, int[] Members) SelectGroup(object kernel, int[] group, int[] active, int inputFeatures)
    {
        if (inputFeatures > 0 && group.Any(column => column < 0 || column >= inputFeatures))
        {
            throw new ArgumentException(
                $"{kernel.GetType().Name} names a feature the data does not have: it has features 0 to {inputFeatures - 1}.");
        }

        int[] members = Enumerable.Range(0, group.Length).Where(k => Array.IndexOf(active, group[k]) >= 0).ToArray();
        return (Array.ConvertAll(members, k => Array.IndexOf(active, group[k])), members);
    }

    /// <summary>The error for a kernel that is left without any column.</summary>
    public static ArgumentException NothingLeft(object kernel)
        => new($"None of the features that {kernel.GetType().Name} uses is selected.");
}
