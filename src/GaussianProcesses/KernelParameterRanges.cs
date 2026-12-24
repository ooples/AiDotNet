using AiDotNet.Interfaces;
using AiDotNet.Kernels;
using AiDotNet.Models.Options;

namespace AiDotNet.GaussianProcesses;

/// <summary>Combines the parameters of a kernel with what the options say about them.</summary>
internal static class KernelParameterRanges
{
    /// <summary>
    /// The parameters of <paramref name="kernel"/> with the bounds to train them in; IsTrainable says which are learned.
    /// </summary>
    /// <exception cref="ArgumentException">A setting doesn't fit the kernel; the message names the parameter.</exception>
    internal static KernelParameter[] Of<T>(IKernelFunction<T> kernel, GaussianProcessOptions<T> options)
    {
        options.Validate();
        IReadOnlyList<KernelParameter> parameters = (kernel as ITrainableKernel<T>)?.Parameters ?? Array.Empty<KernelParameter>();
        foreach (string name in options.KernelParameters.Keys)
        {
            int count = parameters.Count(parameter => parameter.Name == name);
            if (count == 1) continue;
            string names = parameters.Count == 0 ? "It has none that can be set." : "It has " + string.Join(", ", parameters.Select(p => p.Name)) + ".";
            throw new ArgumentException(count == 0
                ? $"The kernel {kernel.GetType().Name} has no parameter {name}. {names}"
                : $"The kernel {kernel.GetType().Name} has {count} parameters {name}, so the setting is ambiguous.");
        }

        return parameters.Select(parameter => options.KernelParameters.TryGetValue(parameter.Name, out KernelParameterSettings? settings)
            ? With(parameter, settings, options.OptimizeKernel)
            : new KernelParameter(parameter.Name, parameter.Value, parameter.LowerBound, parameter.UpperBound,
                parameter.IsTrainable && options.OptimizeKernel)).ToArray();
    }

    private static KernelParameter With(KernelParameter parameter, KernelParameterSettings settings, bool optimize)
    {
        string name = parameter.Name;
        if (settings.Fixed == false && !optimize)
            throw new ArgumentException($"The kernel parameter {name} is to be learned (Fixed = false), but OptimizeKernel is false.");
        bool hasBounds = settings.LowerBound is not null || settings.UpperBound is not null;
        if (hasBounds && settings.Fixed is null && !parameter.IsTrainable)
            throw new ArgumentException($"The kernel parameter {name} has bounds but isn't learned by default. Set Fixed to false to learn it.");

        bool learned = optimize && !(settings.Fixed ?? !parameter.IsTrainable);
        if (settings.Prior is not null && !learned)
        {
            throw new ArgumentException($"The prior of the kernel parameter {name} has no effect because the parameter isn't learned. "
                + (optimize ? "Set Fixed to false to learn it, or remove the prior." : "Set OptimizeKernel to true, or remove the prior."));
        }

        double lower = settings.LowerBound ?? parameter.LowerBound, upper = settings.UpperBound ?? parameter.UpperBound;
        if (lower >= upper)
            throw new ArgumentException($"The kernel parameter {name} has the lower bound {lower}, which isn't below its upper bound {upper}. Set both.");
        if (parameter.Value < lower || parameter.Value > upper)
            throw new ArgumentException($"The kernel parameter {name} starts at {parameter.Value}, outside its bounds {lower} and {upper}.");
        if (settings.Prior is not null && !ParameterPriors.Allows(settings.Prior, parameter.Value))
            throw new ArgumentException($"The kernel parameter {name} starts at {parameter.Value}, where its prior has no finite density above 0.");
        return new KernelParameter(name, parameter.Value, lower, upper, learned);
    }
}
