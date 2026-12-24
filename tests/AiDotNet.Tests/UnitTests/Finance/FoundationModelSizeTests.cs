using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// ModelSize fills in a published model's sizes. A size the caller set wins in either order, unset options keep their
/// defaults, and a copy still tells the two apart.
/// </summary>
public class FoundationModelSizeTests
{
    // The model, a published size, the width option, and the width and depth of that size and of the defaults.
    public static IEnumerable<object[]> Presets() => new[]
    {
        new object[] { typeof(ChronosBoltOptions<double>), FoundationModelSize.Base, "EncoderHiddenDim", "NumEncoderLayers", 768, 12, 512, 6 },
        new object[] { typeof(LLMTimeOptions<double>), FoundationModelSize.Small, "HiddenDimension", "NumLayers", 4096, 32, 768, 12 },
        new object[] { typeof(MOIRAIOptions<double>), FoundationModelSize.Small, "HiddenDimension", "NumLayers", 384, 6, 768, 12 },
        new object[] { typeof(MOMENTOptions<double>), FoundationModelSize.Base, "HiddenDimension", "NumLayers", 768, 12, 1024, 24 },
        new object[] { typeof(TimeMoEOptions<double>), FoundationModelSize.XLarge, "HiddenDimension", "NumLayers", 1024, 36, 1024, 24 },
        new object[] { typeof(TinyTimeMixersOptions<double>), FoundationModelSize.Mini, "HiddenDimension", "NumMixerLayers", 384, 2, 64, 4 },
        new object[] { typeof(VisionTSOptions<double>), FoundationModelSize.XLarge, "HiddenDimension", "NumLayers", 1280, 32, 768, 12 },
        new object[] { typeof(TimesFMOptions<double>), FoundationModelSize.Large, "HiddenDimension", "NumLayers", 1280, 20, 256, 8 },
    };

    private static object New(Type type) =>
        Activator.CreateInstance(type) ?? throw new InvalidOperationException(type.Name);

    private static void Set(object options, string name, object value) => Property(options, name).SetValue(options, value);

    private static int Get(object options, string name) =>
        Property(options, name).GetValue(options) is int value ? value : throw new InvalidOperationException(name);

    private static System.Reflection.PropertyInfo Property(object options, string name) =>
        options.GetType().GetProperty(name) ?? throw new InvalidOperationException(name);

    [Theory]
    [MemberData(nameof(Presets))]
    public void Preset_FillsWhatWasNotSet_InEitherOrder(
        Type type, FoundationModelSize size, string width, string depth, int presetWidth, int presetDepth, int defaultWidth, int defaultDepth)
    {
        var options = New(type);
        Assert.Equal((defaultWidth, defaultDepth), (Get(options, width), Get(options, depth)));
        Set(options, "ModelSize", size);
        Assert.Equal((presetWidth, presetDepth), (Get(options, width), Get(options, depth)));

        Set(options, depth, 3);
        Assert.Equal((presetWidth, 3), (Get(options, width), Get(options, depth)));

        var reversed = New(type);
        Set(reversed, depth, 3);
        Set(reversed, "ModelSize", size);
        Assert.Equal((presetWidth, 3), (Get(reversed, width), Get(reversed, depth)));
    }

    [Theory]
    [MemberData(nameof(Presets))]
    public void Copies_KeepChosenApartFromFilledIn(
        Type type, FoundationModelSize size, string width, string depth, int presetWidth, int presetDepth, int defaultWidth, int defaultDepth)
    {
        Func<object, object>[] copies =
        {
            CloneEngine.CopyConfiguration,
            source => Activator.CreateInstance(type, source) ?? throw new InvalidOperationException(type.Name),
        };
        foreach (var copyOf in copies)
        {
            // Nothing chosen: the copy still takes a preset.
            var untouched = copyOf(New(type));
            Assert.Equal((defaultWidth, defaultDepth), (Get(untouched, width), Get(untouched, depth)));
            Set(untouched, "ModelSize", size);
            Assert.Equal((presetWidth, presetDepth), (Get(untouched, width), Get(untouched, depth)));

            // The depth chosen, before the size is.
            var chosen = New(type);
            Set(chosen, depth, 3);
            var copy = copyOf(chosen);
            Set(copy, "ModelSize", size);
            Assert.Equal((presetWidth, 3), (Get(copy, width), Get(copy, depth)));

            var sized = copyOf(copy);
            Assert.Equal(Property(copy, "ModelSize").GetValue(copy), Property(sized, "ModelSize").GetValue(sized));
            Assert.Equal((presetWidth, 3), (Get(sized, width), Get(sized, depth)));
        }
    }

    [Fact]
    public void UnpublishedSizes_AreRefused()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new ChronosBoltOptions<double> { ModelSize = FoundationModelSize.Large });
        Assert.Throws<ArgumentOutOfRangeException>(() => new LLMTimeOptions<double> { ModelSize = FoundationModelSize.Tiny });
        Assert.Throws<ArgumentOutOfRangeException>(() => new MOIRAIOptions<double> { ModelSize = FoundationModelSize.XLarge });
        Assert.Throws<ArgumentOutOfRangeException>(() => new MOMENTOptions<double> { ModelSize = FoundationModelSize.Tiny });
        Assert.Throws<ArgumentOutOfRangeException>(() => new TimeMoEOptions<double> { ModelSize = FoundationModelSize.Small });
        Assert.Throws<ArgumentOutOfRangeException>(() => new TinyTimeMixersOptions<double> { ModelSize = FoundationModelSize.Large });
        Assert.Throws<ArgumentOutOfRangeException>(() => new VisionTSOptions<double> { ModelSize = FoundationModelSize.Mini });
        Assert.Throws<ArgumentOutOfRangeException>(() => new TimesFMOptions<double> { ModelSize = FoundationModelSize.Mini });
        Assert.Null(new TimesFMOptions<double> { ModelSize = null }.ModelSize);
    }

    [Fact]
    public void TinyTimeMixers_Preset_TurnsAdaptivePatchingOn_UnlessItWasSet()
    {
        Assert.Null(new TinyTimeMixersOptions<double>().UseAdaptivePatching);
        Assert.True(new TinyTimeMixersOptions<double> { ModelSize = FoundationModelSize.Tiny }.UseAdaptivePatching);
        Assert.False(new TinyTimeMixersOptions<double> { UseAdaptivePatching = false, ModelSize = FoundationModelSize.Tiny }.UseAdaptivePatching);
    }

    [Fact]
    public void Model_UsesThePreset_AndSurvivesCloneAndSerialization()
    {
        // MOMENT Small's depth and heads, on a width small enough to test.
        MOMENT<double> Create(FoundationModelSize? size)
        {
            var options = new MOMENTOptions<double>
            {
                ContextLength = 16, ForecastHorizon = 2, PatchLength = 4, HiddenDimension = 16, IntermediateSize = 16,
                DropoutRate = 0, Seed = 3,
            };
            if (size is { } chosen) options.ModelSize = chosen;
            return new MOMENT<double>(
                new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 16), options);
        }

        using var model = Create(FoundationModelSize.Small);
        Assert.Equal(FoundationModelSize.Small, model.ModelSize);
        var input = new Tensor<double>(new[] { 1, 16, 1 }, new Vector<double>(Enumerable.Range(0, 16).Select(i => Math.Sin(i)).ToArray()));
        var expected = model.Predict(input).ToArray();

        var clone = Assert.IsType<MOMENT<double>>(model.Clone());
        Assert.Equal(expected, clone.Predict(input).ToArray());

        using var loaded = Create(FoundationModelSize.Small);
        loaded.Deserialize(model.Serialize());
        Assert.Equal(FoundationModelSize.Small, loaded.ModelSize);
        Assert.Equal(expected, loaded.Predict(input).ToArray());
    }
}
