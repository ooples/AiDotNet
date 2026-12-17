using System;
using System.Linq;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.TimeSeries;

/// <summary>
/// TemporalFusionTransformer's parameter vector must carry every trained weight: copying a trained model's
/// GetParameters into a fresh model must reproduce its forecasts. The four GRNs and the Q/K/V/O projections used to be
/// missing from ParameterCount/GetParameters/SetParameters (931 values for a ~22k-weight model), so the copy kept its
/// random initialization for most of the network.
/// </summary>
public class TftParameterRoundTripTests
{
    [Fact]
    public void GetSetParameters_CarriesEveryTrainedWeight()
    {
        TemporalFusionTransformerOptions<double> Options() => new()
        {
            LookbackWindow = 10, HiddenSize = 8, NumAttentionHeads = 2, ForecastHorizon = 2, Epochs = 3,
            UseEarlyStopping = false, Seed = 6,
        };
        int n = 60;
        var x = new Matrix<double>(n, 1);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++) { x[i, 0] = i; y[i] = Math.Sin(i * 0.3) + 0.02 * i; }
        var trained = new TemporalFusionTransformer<double>(Options());
        trained.Train(x, y);

        // 8-wide: embedding 16, Q/K/V/O 4x64, quantile head 8x6+6, four GRNs of 4x(64+8)+2x8 = 304 each.
        long trainable = 16 + 256 + 54 + 4 * 304;
        Assert.True(trained.ParameterCount >= trainable,
            $"ParameterCount {trained.ParameterCount} < {trainable} trainable weights");
        Assert.Equal(trained.ParameterCount, trained.GetParameters().Length);

        var fresh = new TemporalFusionTransformer<double>(new TemporalFusionTransformerOptions<double>(Options()) { Seed = 99 });
        fresh.Train(x, y);   // fits normalization statistics and the training series; weights are then overwritten
        fresh.SetParameters(trained.GetParameters());

        var window = new Vector<double>(10);
        for (int t = 0; t < 10; t++) window[t] = y[40 + t];
        double expected = trained.PredictSingle(window), actual = fresh.PredictSingle(window);
        Assert.True(Math.Abs(expected - actual) <= 1e-12 * Math.Max(1, Math.Abs(expected)),
            $"copied model predicts {actual:R}, trained model {expected:R}");
    }

    [Fact]
    public void Checkpoint_MissingAnAttentionSlot_IsRejectedNamingTheSlot()
    {
        // A checkpoint whose manifest has no slot for one of this model's attention weights (as one saved before the
        // attention stack became list members, whose weights sat under other stable IDs) must not load with that
        // block left at its initialization: the load is refused and the error names the slot.
        var options = new TemporalFusionTransformerOptions<double>
        {
            LookbackWindow = 10, HiddenSize = 8, NumAttentionHeads = 2, ForecastHorizon = 2, Epochs = 1,
            UseEarlyStopping = false, Seed = 6,
        };
        int n = 40;
        var x = new Matrix<double>(n, 1);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++) { x[i, 0] = i; y[i] = Math.Sin(i * 0.3); }
        var trained = new TemporalFusionTransformer<double>(options);
        trained.Train(x, y);

        // The slot comes from the model's own manifest, the one Serialize writes into the checkpoint.
        var slotId = ((AiDotNet.Models.Parameters.IParameterManifestProvider)trained).ParameterLayout.Slots
            .Select(slot => slot.StableId)
            .FirstOrDefault(id => id.IndexOf("attention", StringComparison.OrdinalIgnoreCase) >= 0);
        Assert.NotNull(slotId);
        string missing = slotId ?? string.Empty;

        // Drop the slot from the checkpoint by renaming its manifest entry (same length, so every offset stays
        // valid): the checkpoint then carries those values under an ID this model does not declare.
        var payload = trained.Serialize();
        var name = System.Text.Encoding.UTF8.GetBytes(missing);
        Assert.True(name.Length < 128, "a stable ID this long has a multi-byte length prefix");
        int renamed = 0;
        for (int i = 1; i + name.Length <= payload.Length; i++)
        {
            if (payload[i - 1] != name.Length) continue;
            int j = 0;
            while (j < name.Length && payload[i + j] == name[j]) j++;
            if (j < name.Length) continue;
            payload[i + name.Length - 1] = (byte)(name[name.Length - 1] == (byte)'~' ? '!' : '~');
            renamed++;
        }

        Assert.True(renamed > 0, $"the checkpoint has no manifest entry '{missing}'");

        var ex = Assert.ThrowsAny<Exception>(() => new TemporalFusionTransformer<double>(options).Deserialize(payload));
        var messages = new System.Text.StringBuilder();
        for (Exception? e = ex; e is not null; e = e.InnerException) messages.Append(e.Message).Append(' ');
        Assert.Contains(missing, messages.ToString());
    }

    [Fact]
    public void Checkpoint_WithMoreLayersThanTheModel_IsRejectedNamingTheExtraSlot()
    {
        // A 3-layer checkpoint loaded into a 2-layer model: every live slot has a saved match, but the saved third
        // layer has no place here. It must not be dropped silently; the load is refused naming its slots.
        TemporalFusionTransformerOptions<double> Options(int layers) => new()
        {
            LookbackWindow = 10, HiddenSize = 8, NumAttentionHeads = 2, ForecastHorizon = 2, Epochs = 1,
            UseEarlyStopping = false, Seed = 6, NumLayers = layers,
        };
        int n = 40;
        var x = new Matrix<double>(n, 1);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++) { x[i, 0] = i; y[i] = Math.Sin(i * 0.3); }
        var threeLayers = new TemporalFusionTransformer<double>(Options(3));
        threeLayers.Train(x, y);
        var twoLayers = new TemporalFusionTransformer<double>(Options(2));

        var liveIds = ((AiDotNet.Models.Parameters.IParameterManifestProvider)twoLayers).ParameterLayout.Slots
            .Select(slot => slot.StableId).ToList();
        var extra = ((AiDotNet.Models.Parameters.IParameterManifestProvider)threeLayers).ParameterLayout.Slots
            .Where(slot => slot.ParameterCount > 0 && !liveIds.Contains(slot.StableId))
            .Select(slot => slot.StableId)
            .ToList();
        Assert.NotEmpty(extra);

        var ex = Assert.ThrowsAny<Exception>(() => twoLayers.Deserialize(threeLayers.Serialize()));
        var messages = new System.Text.StringBuilder();
        for (Exception? e = ex; e is not null; e = e.InnerException) messages.Append(e.Message).Append(' ');
        Assert.Contains(extra[0], messages.ToString());
    }
}
