using System.IO;
using System.Text;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Helpers;

/// <summary>
/// Opens every kind of file a trained model has been saved to: a complete result, plain or encrypted; a result as JSON
/// from an earlier version; and a file that holds only the model. The caller has checked the licence.
/// </summary>
internal static class ModelResultLoader
{
    /// <summary>Tells the user that a file can't say whether predictions need more than it holds.</summary>
    internal const string ModelOnlyNotice =
        "This file was saved by an earlier version, which didn't store the preprocessing. If the model was trained with " +
        "scaling, its answers are wrong; train or save it again.";

    /// <param name="modelFactory">Creates the model, when the caller supplied a way to.</param>
    /// <param name="into">The result that takes over what the file holds.</param>
    internal static AiModelResult<T, TInput, TOutput> Load<T, TInput, TOutput>(
        string filePath, string? licenseKey, byte[]? decryptionToken,
        Func<ModelMetadata<T>, IFullModel<T, TInput, TOutput>>? modelFactory, AiModelResult<T, TInput, TOutput> into)
        => (AiModelResult<T, TInput, TOutput>)Open<T>(filePath, licenseKey, decryptionToken,
            modelFactory is null ? null : metadata => modelFactory(metadata),
            new ResultBuilder<T, TInput, TOutput>(into));

    /// <summary>
    /// The same for a caller that doesn't know what kind of input the model takes: the model in the file decides.
    /// </summary>
    internal static IModelSerializer LoadUntyped<T>(string filePath, string? licenseKey, byte[]? decryptionToken)
        => Open<T>(filePath, licenseKey, decryptionToken, null, null);

    private static IModelSerializer Open<T>(
        string filePath, string? licenseKey, byte[]? decryptionToken,
        Func<ModelMetadata<T>, IModelSerializer>? modelFactory, IResultBuilder<T>? builder)
    {
        if (!ModelFileHeader.HasHeader(filePath))
        {
            string text = Encoding.UTF8.GetString(CompressionHelper.DecompressIfNeeded(File.ReadAllBytes(filePath)));
            var skeleton = ModelResultJson.FindSkeleton(text);
            // A result can be saved without a model, as an agent's can.
            var plain = skeleton is null && modelFactory is null && builder is not null
                ? null
                : Create<T>(null, text, skeleton, modelFactory);
            return (builder ?? BuilderFor<T>(plain?.Model)).FromJson(plain, text, null, false);
        }

        using var file = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20);
        var header = ModelFileHeader.ReadHeaderFromStream(file);
        if (header.EnvelopeVersion < ModelFileHeader.ResultEnvelopeVersion)
        {
            var model = ModelLoader.ReadModel(file, header, typeof(T), licenseKey, decryptionToken,
                modelFactory is null ? null : () => modelFactory(new ModelMetadata<T>()));
            return (builder ?? BuilderFor<T>(model)).FromModelOnly(model);
        }

        return ModelResultFile.Read<IModelSerializer>(file, header, licenseKey, decryptionToken, (json, modelBytes) =>
        {
            var created = Create<T>(header, json, ModelResultJson.FindSkeleton(json), modelFactory);
            bool offersModelData = (header.ResultFlags & ModelResultFileFlags.HasMetadataModelData) != 0;
            return (builder ?? BuilderFor<T>(created.Model)).FromJson(created, json, modelBytes, offersModelData);
        });
    }

    private static ModelCreation.CreatedModel Create<T>(
        ModelFileInfo? header, string json, JObject? skeleton, Func<ModelMetadata<T>, IModelSerializer>? modelFactory)
        => ModelCreation.CreateModelForLoading(typeof(T), header, skeleton,
            modelFactory is null ? null : () => modelFactory(ModelResultJson.ReadMetadata<T>(json)));

    private static IResultBuilder<T> BuilderFor<T>(IModelSerializer? model) => model switch
    {
        IFullModel<T, Vector<T>, Vector<T>> => new ResultBuilder<T, Vector<T>, Vector<T>>(new()),
        IFullModel<T, Matrix<T>, Vector<T>> => new ResultBuilder<T, Matrix<T>, Vector<T>>(new()),
        IFullModel<T, Tensor<T>, Tensor<T>> => new ResultBuilder<T, Tensor<T>, Tensor<T>>(new()),
        _ => throw new InvalidOperationException(
            $"The saved {model?.GetType().Name ?? "result"} takes neither vectors, matrices nor tensors of {typeof(T).Name}.")
    };

    private interface IResultBuilder<T>
    {
        IModelSerializer FromJson(ModelCreation.CreatedModel? created, string json, Stream? modelBytes, bool offersModelData);

        IModelSerializer FromModelOnly(IModelSerializer model);
    }

    private sealed class ResultBuilder<T, TInput, TOutput> : IResultBuilder<T>
    {
        private readonly AiModelResult<T, TInput, TOutput> _result;

        internal ResultBuilder(AiModelResult<T, TInput, TOutput> result) => _result = result;

        public IModelSerializer FromJson(
            ModelCreation.CreatedModel? created, string json, Stream? modelBytes, bool offersModelData)
        {
            if (created is not null) _result.Model = Typed(created.Model);
            _result.RestoreFrom(json, created, modelBytes, offersModelData);
            return _result;
        }

        public IModelSerializer FromModelOnly(IModelSerializer model)
        {
            _result.RestoreFromModelOnly(Typed(model), ModelOnlyNotice);
            return _result;
        }

        private static IFullModel<T, TInput, TOutput> Typed(IModelSerializer model)
            => model as IFullModel<T, TInput, TOutput>
                ?? throw new InvalidOperationException(
                    $"The file holds a {model.GetType().Name}, which doesn't take {Name(typeof(TInput))} and return " +
                    $"{Name(typeof(TOutput))} with numbers of type {typeof(T).Name}. Load it with the same types it was trained with.");

        private static string Name(Type type) => type.Name.Split('`')[0];
    }
}
