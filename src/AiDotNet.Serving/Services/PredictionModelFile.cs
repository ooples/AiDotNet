using AiDotNet.Helpers;
using AiDotNet.Serving.Models;

namespace AiDotNet.Serving.Services;

internal static class PredictionModelFile
{
    internal static IServableModel<T> Register<T>(IModelRepository repository, string name, string path, ILogger logger)
    {
        // A serving-side load is an internal persistence operation, as in the startup generation loader.
        using var scope = ModelPersistenceGuard.InternalOperation();
        var model = ServableModelWrapper<T>.LoadServable(path, name);
        if (model.LoadNotice is { } notice) logger.LogWarning("Model '{Name}': {Notice}", name, notice);
        if (!repository.LoadModel(name, model, path))
        {
            (model as IDisposable)?.Dispose();
            throw new InvalidOperationException($"A model with name '{name}' already exists");
        }
        logger.LogDebug("Model '{Name}' registered with {InputDim} input dimensions and {OutputDim} output dimensions",
            name, model.InputDimension, model.OutputDimension);
        return model;
    }
}
