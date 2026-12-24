using System.IO;
using System.Linq;
using AiDotNet.Diffusion.Conditioning;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Enums;
using AiDotNet.ModelLoading;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Diffusion.TextToImage;

/// <summary>
/// A published Stable Diffusion 1.x model in diffusers' layout, one folder per part. The configurations are read once; the weights
/// go straight into the network that asks for them. A setting this library's networks don't have is an error.
/// </summary>
internal sealed class StableDiffusionCheckpoint
{
    private const int LatentChannels = 4;

    private readonly PretrainedSource _source;
    private readonly JObject _scheduler;
    private JObject? _unet;
    private JObject? _vae;

    public StableDiffusionCheckpoint(PretrainedSource source)
    {
        _source = source;
        _scheduler = Files("scheduler").ReadConfig("scheduler_config.json");
    }

    private PretrainedFiles Files(string part) => new PretrainedFiles(_source).Folder(part);

    // A copy of a model gets its original's weights.
    private static bool ReadsWeights => !CloneEngine.IsRebuildingModel;

    #region Noise schedule

    /// <summary>Puts the published noise schedule into <paramref name="options"/>.</summary>
    /// <exception cref="ArgumentException">A schedule setting was changed to a value the published model doesn't have.</exception>
    public void ApplySchedule<T>(DiffusionModelOptions<T> options)
    {
        var chosen = Schedule(options);
        var defaults = Schedule(new StableDiffusion15Options<T>());
        ReadSchedule(options);
        var published = Schedule(options);
        for (int i = 0; i < chosen.Length; i++)
            if (!chosen[i].Value.Equals(published[i].Value) && !chosen[i].Value.Equals(defaults[i].Value))
                throw new ArgumentException(
                    $"{chosen[i].Name} is {chosen[i].Value}, but the {nameof(StableDiffusion15Options<T>.Pretrained)} source was trained with "
                    + $"{published[i].Value}. Leave {chosen[i].Name} unset. A scheduler passed to the constructor may use another value.", nameof(options));
    }

    private static (string Name, object Value)[] Schedule<T>(DiffusionModelOptions<T> options) => new (string, object)[]
    {
        (nameof(options.TrainTimesteps), options.TrainTimesteps), (nameof(options.BetaStart), options.BetaStart),
        (nameof(options.BetaEnd), options.BetaEnd), (nameof(options.BetaSchedule), options.BetaSchedule),
        (nameof(options.PredictionType), options.PredictionType), (nameof(options.TimestepSpacing), options.TimestepSpacing),
        (nameof(options.StepsOffset), options.StepsOffset), (nameof(options.RescaleBetasZeroSnr), options.RescaleBetasZeroSnr),
        (nameof(options.ClipSample), options.ClipSample),
    };

    private void ReadSchedule<T>(DiffusionModelOptions<T> options)
    {
        Require(_scheduler, "trained_betas", null);
        Require(_scheduler, "thresholding", false);
        options.TrainTimesteps = Value(_scheduler, "num_train_timesteps", 1000);
        options.BetaStart = Value(_scheduler, "beta_start", 0.0001);
        options.BetaEnd = Value(_scheduler, "beta_end", 0.02);
        options.BetaSchedule = Named(_scheduler, "beta_schedule", "linear", new Dictionary<string, BetaSchedule>
        {
            ["linear"] = BetaSchedule.Linear, ["scaled_linear"] = BetaSchedule.ScaledLinear, ["squaredcos_cap_v2"] = BetaSchedule.SquaredCosine,
        });
        options.PredictionType = Named(_scheduler, "prediction_type", "epsilon", new Dictionary<string, DiffusionPredictionType>
        {
            ["epsilon"] = DiffusionPredictionType.Epsilon, ["v_prediction"] = DiffusionPredictionType.VPrediction,
        });
        options.TimestepSpacing = Named(_scheduler, "timestep_spacing", "leading", new Dictionary<string, TimestepSpacing>
        {
            ["leading"] = TimestepSpacing.Leading, ["trailing"] = TimestepSpacing.Trailing, ["linspace"] = TimestepSpacing.Linspace,
        });
        options.StepsOffset = Value(_scheduler, "steps_offset", 0);
        options.RescaleBetasZeroSnr = Value(_scheduler, "rescale_betas_zero_snr", false);
        // PNDM never clips, whatever its file says.
        options.ClipSample = !IsPndm && Value(_scheduler, "clip_sample", true);
    }

    /// <summary>The published sampler, with the schedule <see cref="ApplySchedule"/> put into <paramref name="options"/>.</summary>
    public INoiseScheduler<T> CreateScheduler<T>(DiffusionModelOptions<T> options)
    {
        var config = options.CreateSchedulerConfig(Value(_scheduler, "set_alpha_to_one", !IsPndm));
        if (!IsPndm) return new DDIMScheduler<T>(config);
        Require(_scheduler, "skip_prk_steps", true, whenAbsent: false);
        return new PNDMScheduler<T>(config);
    }

    private bool IsPndm => Named(_scheduler, "_class_name", "PNDMScheduler", new Dictionary<string, bool>
    {
        ["PNDMScheduler"] = true, ["DDIMScheduler"] = false,
    });

    #endregion

    #region Networks

    public UNetNoisePredictor<T> CreateUNet<T>(int? seed)
    {
        var config = _unet ??= Files("unet").ReadConfig();
        int[] widths = Widths(config);
        var down = Names(config, "down_block_types", new[] { "CrossAttnDownBlock2D", "CrossAttnDownBlock2D", "CrossAttnDownBlock2D", "DownBlock2D" });
        var up = Names(config, "up_block_types", new[] { "UpBlock2D", "CrossAttnUpBlock2D", "CrossAttnUpBlock2D", "CrossAttnUpBlock2D" });
        if (down.Length != widths.Length || up.Length != widths.Length)
            throw Unsupported(config, "down_block_types");
        var attends = down.Select(name => name switch
        {
            "CrossAttnDownBlock2D" => true,
            "DownBlock2D" => false,
            _ => throw Unsupported(config, "down_block_types"),
        }).ToArray();
        if (!Enumerable.Reverse(up).SequenceEqual(attends.Select(attention => attention ? "CrossAttnUpBlock2D" : "UpBlock2D")))
            throw Unsupported(config, "up_block_types");
        Require(config, "mid_block_type", "UNetMidBlock2DCrossAttn");
        Require(config, "flip_sin_to_cos", true);
        Require(config, "freq_shift", 0);
        Require(config, "norm_eps", 1e-5);
        Require(config, "act_fn", "silu");
        Require(config, "center_input_sample", false);
        Require(config, "downsample_padding", 1);
        Require(config, "mid_block_scale_factor", 1);
        Require(config, "only_cross_attention", false);
        Require(config, "dual_cross_attention", false);
        Require(config, "resnet_time_scale_shift", "default");
        Require(config, "class_embed_type", null);
        Require(config, "num_class_embeds", null);
        Require(config, "addition_embed_type", null);
        Require(config, "encoder_hid_dim", null);
        Require(config, "upcast_attention", false);
        // diffusers' attention_head_dim is the number of heads here, despite its name.
        if (config["num_attention_heads"] is { Type: not JTokenType.Null } || config["attention_head_dim"] is JArray)
            throw Unsupported(config, "num_attention_heads");
        CheckGroups(config, 32);

        Require(config, "in_channels", LatentChannels);
        Require(config, "out_channels", LatentChannels);
        var unet = new UNetNoisePredictor<T>(
            inputChannels: LatentChannels,
            outputChannels: LatentChannels,
            baseChannels: widths[0],
            channelMultipliers: widths.Select(width => width / widths[0]).ToArray(),
            numResBlocks: Value(config, "layers_per_block", 2),
            attentionResolutions: Enumerable.Range(0, attends.Length).Where(level => attends[level]).Select(level => 1 << level).ToArray(),
            contextDim: Value(config, "cross_attention_dim", 1280),
            numHeads: Value(config, "attention_head_dim", 8),
            inputHeight: Value(config, "sample_size", 64),
            seed: seed);
        Load("unet", PretrainedFiles.DiffusersWeights, unet.LoadTorchWeights);
        return unet;
    }

    public StandardVAE<T> CreateVae<T>(int? seed)
    {
        var config = _vae ??= Files("vae").ReadConfig();
        int[] widths = Widths(config);
        if (Names(config, "down_block_types", new[] { "DownEncoderBlock2D" }).Any(name => name != "DownEncoderBlock2D"))
            throw Unsupported(config, "down_block_types");
        if (Names(config, "up_block_types", new[] { "UpDecoderBlock2D" }).Any(name => name != "UpDecoderBlock2D"))
            throw Unsupported(config, "up_block_types");
        Require(config, "act_fn", "silu");
        Require(config, "shift_factor", null);
        Require(config, "latents_mean", null);
        Require(config, "use_quant_conv", true);
        Require(config, "use_post_quant_conv", true);
        Require(config, "mid_block_add_attention", true);

        int input = Value(config, "in_channels", 3);
        Require(config, "out_channels", input);
        Require(config, "latent_channels", LatentChannels);
        var vae = new StandardVAE<T>(
            inputChannels: input,
            latentChannels: LatentChannels,
            baseChannels: widths[0],
            channelMultipliers: widths.Select(width => width / widths[0]).ToArray(),
            numResBlocksPerLevel: Value(config, "layers_per_block", 1),
            latentScaleFactor: Value(config, "scaling_factor", 0.18215),
            seed: seed);
        CheckGroups(config, vae.NormalizationGroups);
        Load("vae", PretrainedFiles.DiffusersWeights, vae.LoadDiffusersWeights);
        return vae;
    }

    /// <summary>The published CLIP text encoder with its tokenizer.</summary>
    public CLIPTextConditioner<T> CreateTextEncoder<T>()
    {
        var part = _source.Kind == PretrainedModelKind.HuggingFace
            ? PretrainedSource.HuggingFace($"{_source.Locator}/text_encoder").WithRevision(_source.Revision)
            : PretrainedSource.Safetensors(Path.Combine(_source.Locator, "text_encoder"));
        if (_source.CacheDirectory is { } cache) part.WithCacheDirectory(cache);
        if (_source.TokenizerLocator is { } tokenizer) part.WithTokenizer(tokenizer);
        return new CLIPTextConditioner<T>(options: new CLIPTextConditionerOptions { Pretrained = part });
    }

    private void Load(string part, IReadOnlyList<string> files, Action<TorchTensorSource> load)
    {
        if (!ReadsWeights) return;
        using var weights = Files(part).OpenWeights(files, _ => true);
        load(weights.Weights);
        weights.RequireAllUsed();
    }

    #endregion

    #region Configuration values

    private static int[] Widths(JObject config)
    {
        var widths = (config["block_out_channels"] as JArray)?.Select(width => (int)width).ToArray() ?? Array.Empty<int>();
        if (widths.Length == 0 || widths[0] <= 0 || widths.Any(width => width <= 0 || width % widths[0] != 0))
            throw Unsupported(config, "block_out_channels");
        return widths;
    }

    private static string[] Names(JObject config, string name, string[] whenAbsent) =>
        (config[name] as JArray)?.Select(item => (string?)item ?? string.Empty).ToArray() ?? whenAbsent;

    private static void CheckGroups(JObject config, int groups) => Require(config, "norm_num_groups", groups, whenAbsent: 32);

    private static TValue Value<TValue>(JObject config, string name, TValue whenAbsent) where TValue : struct =>
        config[name] is { Type: not JTokenType.Null } token ? token.ToObject<TValue>() : whenAbsent;

    private static TValue Named<TValue>(JObject config, string name, string whenAbsent, IReadOnlyDictionary<string, TValue> values) =>
        values.TryGetValue((string?)config[name] ?? whenAbsent, out var value) ? value : throw Unsupported(config, name);

    // An absent setting has the value the networks here use, unless its published default is another.
    private static void Require(JObject config, string name, JToken? expected, JToken? whenAbsent = null)
    {
        var actual = config[name] ?? whenAbsent;
        if (actual is null || (actual.Type == JTokenType.Null && expected is null)) return;
        bool same = expected is not null && (actual.Type is JTokenType.Integer or JTokenType.Float && expected.Type is JTokenType.Integer or JTokenType.Float
            ? (double)actual == (double)expected
            : JToken.DeepEquals(actual, expected));
        if (!same) throw Unsupported(config, name);
    }

    private static NotSupportedException Unsupported(JObject config, string name) => new(
        $"The published model sets {name} to {config[name]?.ToString(Newtonsoft.Json.Formatting.None) ?? "nothing"}, which Stable "
        + "Diffusion 1.5's networks do not have. Pass that part to the constructor instead.");

    #endregion
}
