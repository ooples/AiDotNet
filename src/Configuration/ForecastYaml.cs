using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Finance.Forecasting.StateSpace;
using AiDotNet.Finance.Forecasting.Transformers;
using AiDotNet.Finance.Probabilistic;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using YamlDotNet.Serialization;
using YamlDotNet.Serialization.NamingConventions;

namespace AiDotNet.Configuration;

/// <summary>The strict model section of a training recipe. Selection belongs to the
/// configuration, independent of the implementation of any particular network.</summary>
internal sealed class ModelRecipeConfig
{
    public ModelRecipeConfig() { }
    public string Type { get; set; } = string.Empty;
    public string Family { get; set; } = "forecast";
    public int InputHeight { get; set; }
    public int InputWidth { get; set; } = 1;
    public int OutputSize { get; set; }
    public Dictionary<string, object>? Options { get; set; }

    internal static void Apply<T, TInput, TOutput>(Dictionary<string, object> model,
        Dictionary<string, object>? adam, AiModelBuilder<T, TInput, TOutput> builder)
    {
        // The outer document allows unrelated keys for compatibility. Bind the selected model
        // strictly so that a misspelled training option cannot silently select a default.
        var writer = new SerializerBuilder().Build();
        var reader = new DeserializerBuilder().WithNamingConvention(CamelCaseNamingConvention.Instance)
            .WithDuplicateKeyChecking().Build();
        var spec = reader.Deserialize<ModelRecipeConfig>(writer.Serialize(model));
        if (string.IsNullOrWhiteSpace(spec.Type))
            throw new ArgumentException("A model.type is required.", nameof(model));
        if (string.Equals(spec.Family, "latentDiffusion", StringComparison.OrdinalIgnoreCase))
        {
            if (adam is not null)
                throw new ArgumentException("Diffusion optimizer settings cannot be supplied as forecast options.", nameof(adam));
            DiffusionYamlConfig.Apply(spec, builder, writer, reader);
            return;
        }
        if (!string.Equals(spec.Family, "forecast", StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException($"Unknown model family '{spec.Family}'.", nameof(model));
        ForecastYaml<T>.Apply(spec, adam, builder, writer, reader);
    }
}

/// <summary>Bind only known forecasting types. No type name from a file is activated by reflection.</summary>
internal static class ForecastYaml<T>
{
    internal static void Apply<TInput, TOutput>(ModelRecipeConfig spec,
        Dictionary<string, object>? adam, AiModelBuilder<T, TInput, TOutput> builder,
        ISerializer writer, IDeserializer reader)
    {
        TOptions Read<TOptions>(Dictionary<string, object> values) =>
            reader.Deserialize<TOptions>(writer.Serialize(values));

        var type = spec.Type.Trim().ToUpperInvariant();

        TOptions Options<TOptions>() where TOptions : ModelOptions, new()
        {
            var result = spec.Options is null ? new TOptions() : Read<TOptions>(spec.Options);
            if (result is TimeSeriesFoundationModelOptions foundation) foundation.Validate();
            return result;
        }

        if (typeof(TInput) == typeof(Matrix<T>) && typeof(TOutput) == typeof(Vector<T>))
        {
            if (adam is not null)
                throw new ArgumentException("Matrix series trainers take learning settings through model.options.", nameof(adam));
            var series = SeriesRecipe<T>.CreateSeries(spec, writer, reader);
            var matrices = (AiModelBuilder<T, Matrix<T>, Vector<T>>)(object)builder;
            matrices.ConfigureModel(series);
            return;
        }

        if (typeof(TInput) != typeof(Tensor<T>) || typeof(TOutput) != typeof(Tensor<T>))
            throw new ArgumentException("Expected tensor pairs or a matrix with vector targets for forecasting.", nameof(spec));

        if (spec.InputHeight <= 0 || spec.InputWidth <= 0 || spec.OutputSize <= 0)
            throw new ArgumentException("model.inputHeight, inputWidth and outputSize must be positive.", nameof(spec));

        // TSMixer represents each observation as a vector. Its options carry the sequence length.
        var shape = type == "TSMIXER"
            ? new NeuralNetworkArchitecture<T>(InputType.OneDimensional, NeuralNetworkTaskType.TimeSeriesForecasting,
                inputSize: spec.InputWidth, outputSize: spec.OutputSize)
            : new NeuralNetworkArchitecture<T>(InputType.TwoDimensional, NeuralNetworkTaskType.TimeSeriesForecasting,
                inputHeight: spec.InputHeight, inputWidth: spec.InputWidth, outputSize: spec.OutputSize);

        var settings = adam is null ? null : Read<AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>>(adam);
        var optimizer = settings is null ? null : new AdamOptimizer<T, Tensor<T>, Tensor<T>>(null, settings);
        IFullModel<T, Tensor<T>, Tensor<T>> network = type switch
        {
            "CCDM" => new CCDM<T>(shape, Options<CCDMOptions<T>>(), optimizer),
            "CHRONOS" => new Chronos<T>(shape, Options<ChronosFinanceOptions<T>>(), optimizer),
            "CHRONOSBOLT" => new ChronosBolt<T>(shape, Options<ChronosBoltOptions<T>>(), optimizer),
            "CSDI" => new CSDI<T>(shape, Options<CSDIOptions<T>>(), optimizer),
            "FLOWSTATE" => new FlowState<T>(shape, Options<FlowStateOptions<T>>(), optimizer),
            "GPT4TS" => new GPT4TS<T>(shape, Options<GPT4TSOptions<T>>(), optimizer),
            "KAIROS" => new Kairos<T>(shape, Options<KairosOptions<T>>(), optimizer),
            "KRONOS" => new Kronos<T>(shape, Options<KronosOptions<T>>(), optimizer),
            "LAGLLAMA" => new LagLlama<T>(shape, Options<LagLlamaOptions<T>>(), optimizer),
            "LLMTIME" => new LLMTime<T>(shape, Options<LLMTimeOptions<T>>(), optimizer),
            "MGTSD" => new MGTSD<T>(shape, Options<MGTSDOptions<T>>(), optimizer),
            "MOIRAI" => new MOIRAI<T>(shape, Options<MOIRAIOptions<T>>(), optimizer),
            "MOMENT" => new MOMENT<T>(shape, Options<MOMENTOptions<T>>(), optimizer),
            "SIMMTM" => new SimMTM<T>(shape, Options<SimMTMOptions<T>>(), optimizer),
            "SUNDIAL" => new Sundial<T>(shape, Options<SundialOptions<T>>(), optimizer),
            "TEST" => new TEST<T>(shape, Options<TESTOptions<T>>(), optimizer),
            "TFC" => new TFC<T>(shape, Options<TFCOptions<T>>(), optimizer),
            "TIMEBRIDGE" => new TimeBridge<T>(shape, Options<TimeBridgeOptions<T>>(), optimizer),
            "TIMEDIFF" => new TimeDiff<T>(shape, Options<TimeDiffOptions<T>>(), optimizer),
            "TIMEGPT" => new TimeGPT<T>(shape, Options<TimeGPTOptions<T>>(), optimizer),
            "TIMEGRAD" => new TimeGrad<T>(shape, Options<TimeGradOptions<T>>(), optimizer),
            "TIMELLM" => new TimeLLM<T>(shape, Options<TimeLLMOptions<T>>(), optimizer),
            "TIMEMAE" => new TimeMAE<T>(shape, Options<TimeMAEOptions<T>>(), optimizer),
            "TIMEMOE" => new TimeMoE<T>(shape, Options<TimeMoEOptions<T>>(), optimizer),
            "TIMER" => new AiDotNet.Finance.Forecasting.Foundation.Timer<T>(shape, Options<TimerOptions<T>>(), optimizer),
            "TIMESFM" => new TimesFM<T>(shape, Options<TimesFMOptions<T>>(), optimizer),
            "TINYTIMEMIXERS" => new TinyTimeMixers<T>(shape, Options<TinyTimeMixersOptions<T>>(), optimizer),
            "TOTEM" => new TOTEM<T>(shape, Options<TOTEMOptions<T>>(), optimizer),
            "TOTO" => new TOTO<T>(shape, Options<TOTOOptions<T>>(), optimizer),
            "TS2VEC" => new TS2Vec<T>(shape, Options<TS2VecOptions<T>>(), optimizer),
            "TSDIFF" => new TSDiff<T>(shape, Options<TSDiffOptions<T>>(), optimizer),
            "UNITS" => new UniTS<T>(shape, Options<UniTSOptions<T>>(), optimizer),
            "VISIONTS" => new VisionTS<T>(shape, Options<VisionTSOptions<T>>(), optimizer),
            "YINGLONG" => new YingLong<T>(shape, Options<YingLongOptions<T>>(), optimizer),
            "AUTOFORMER" => new Autoformer<T>(shape, options: Options<AutoformerOptions<T>>(), optimizer: optimizer),
            "CROSSFORMER" => new Crossformer<T>(shape, options: Options<CrossformerOptions<T>>(), optimizer: optimizer),
            "DEEPAR" => new DeepAR<T>(shape, options: Options<DeepAROptions<T>>(), optimizer: optimizer),
            "DEEPFACTOR" => new DeepFactor<T>(shape, options: Options<DeepFactorOptions<T>>(), optimizer: optimizer),
            "DEEPSTATE" => new DeepState<T>(shape, options: Options<DeepStateOptions<T>>(), optimizer: optimizer),
            "DIFFUSIONTS" => new DiffusionTS<T>(shape, options: Options<DiffusionTSOptions<T>>(), optimizer: optimizer),
            "FEDFORMER" => new FEDformer<T>(shape, options: Options<FEDformerOptions<T>>(), optimizer: optimizer),
            "HIPPO" => new Hippo<T>(shape, options: Options<HippoOptions<T>>(), optimizer: optimizer),
            "INFORMER" => new Informer<T>(shape, options: Options<InformerOptions<T>>(), optimizer: optimizer),
            "ITRANSFORMER" => new ITransformer<T>(shape, options: Options<ITransformerOptions<T>>(), optimizer: optimizer),
            "LSTNET" => new LSTNet<T>(shape, options: Options<LSTNetOptions<T>>(), optimizer: optimizer),
            "MAMBA" => new Mamba<T>(shape, options: Options<MambaOptions<T>>(), optimizer: optimizer),
            "MAMBA2" => new Mamba2<T>(shape, options: Options<Mamba2Options<T>>(), optimizer: optimizer),
            "MQCNN" => new MQCNN<T>(shape, options: Options<MQCNNOptions<T>>(), optimizer: optimizer),
            "NBEATSFINANCE" => new NBEATSFinance<T>(shape, options: Options<NBEATSModelOptions<T>>(), optimizer: optimizer),
            "NHITSFINANCE" => new NHiTSFinance<T>(shape, options: Options<NHiTSOptions<T>>(), optimizer: optimizer),
            "NONSTATIONARYTRANSFORMER" => new NonStationaryTransformer<T>(shape, options: Options<NonStationaryTransformerOptions<T>>(), optimizer: optimizer),
            "PATCHTST" => new PatchTST<T>(shape, options: Options<PatchTSTOptions<T>>(), optimizer: optimizer),
            "RWKVFORECASTER" => new RWKVForecaster<T>(shape, options: Options<RWKVForecastingOptions<T>>(), optimizer: optimizer),
            "S4" => new S4<T>(shape, options: Options<S4Options<T>>(), optimizer: optimizer),
            "TCN" => new TCN<T>(shape, options: Options<TCNOptions<T>>(), optimizer: optimizer),
            "TFT" => new TFT<T>(shape, options: Options<TemporalFusionTransformerOptions<T>>(), optimizer: optimizer),
            "TIMEMACHINE" => new TimeMachine<T>(shape, options: Options<TimeMachineOptions<T>>(), optimizer: optimizer),
            "TIMESNET" => new TimesNet<T>(shape, options: Options<TimesNetOptions<T>>(), optimizer: optimizer),
            "TSMIXER" => new TSMixer<T>(shape, options: Options<TSMixerOptions<T>>(), optimizer: optimizer),
            "WAVENET" => new WaveNet<T>(shape, options: Options<WaveNetOptions<T>>(), optimizer: optimizer),
            _ => throw new ArgumentException($"Unknown forecasting model '{spec.Type}'.", nameof(spec))
        };

        var tensors = (AiModelBuilder<T, Tensor<T>, Tensor<T>>)(object)builder;
        tensors.ConfigureModel(network);
        if (settings is not null)
            tensors.ConfigureOptimizer(new AdamOptimizer<T, Tensor<T>, Tensor<T>>(network, settings));
    }
}
