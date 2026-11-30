using AiDotNet.Helpers;
using AiDotNet.Models.Results;
using AiDotNet.Serving.Models;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Serving.Services;

internal static class PredictionModelFile
{
    internal static IServableModel<T> Register<T>(IModelRepository repository, string name, string path, ILogger logger)
    {
        // A serving-side load is an internal persistence operation, as in the startup generation loader.
        using var scope = ModelPersistenceGuard.InternalOperation();
        var model = ModelLoader.IsSelfDescribing(path)
            ? ServableModelWrapper<T>.LoadServable(path, name)
            : LoadFacadeResult<T>(name, path);
        if (!repository.LoadModel(name, model, path))
        {
            (model as IDisposable)?.Dispose();
            throw new InvalidOperationException($"A model with name '{name}' already exists");
        }
        logger.LogDebug("Model '{Name}' registered with {InputDim} input dimensions and {OutputDim} output dimensions",
            name, model.InputDimension, model.OutputDimension);
        return model;
    }

    private static IServableModel<T> LoadFacadeResult<T>(string name, string path)
    {
        var result = new AiModelResult<T, Matrix<T>, Vector<T>>();
        result.LoadFromFile(path);
        var metadata = result.GetModelMetadata();
        int inputs = Math.Max(1, metadata.FeatureCount);
        // This facade's Matrix -> Vector prediction returns one value per row. A forecasting
        // model may also publish a horizon or a variable count under OutputDimension.
        Vector<T> PredictRows(Matrix<T> rows)
        {
            var values = result.Predict(rows);
            if (values.Length != rows.Rows)
                throw new InvalidOperationException($"Model '{name}' returned {values.Length} values for {rows.Rows} rows.");
            return values;
        }

        return new ServableModelWrapper<T>(name, inputs, 1,
            input => PredictRows(Matrix<T>.FromRows(input)),
            batch => Matrix<T>.FromColumns(PredictRows(batch)));
    }
}
