using System;
using System.Diagnostics;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.Configuration;
using AiDotNet.Inference;
using AiDotNet.NeuralNetworks;
using Xunit;
using Xunit.Abstractions;
namespace AiDotNet.Tests.Tmp;
public class CaptureProbe(ITestOutputHelper log)
{
    private sealed class L(ITestOutputHelper o) : TraceListener
    {
        public override void Write(string? m) { }
        public override void WriteLine(string? m) => o.WriteLine("  trace: " + (m ?? "")[..Math.Min(420, (m ?? "").Length)]);
    }
    [Theory(Timeout = 600000)]
    [InlineData("Bark")][InlineData("CosyVoice")][InlineData("Vevo")][InlineData("Pheme")][InlineData("VALLE")]
    public async Task Probe(string name)
    {
        await Task.Yield();
        var fixture = typeof(CaptureProbe).Assembly.GetTypes().First(t => t.Name == name + "Tests" && !t.IsAbstract
            && t.Namespace!.Contains("ModelFamilyTests"));
        var instance = Activator.CreateInstance(fixture)!;
        object? Call(string m, params object[] a)
        {
            for (var t = fixture; t != null; t = t.BaseType)
                if (t.GetMethod(m, BindingFlags.Instance | BindingFlags.Static | BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.DeclaredOnly) is { } i) return i.Invoke(i.IsStatic ? null : instance, a);
            throw new MissingMethodException(m);
        }
        var network = (NeuralNetworkBase<double>)Call("CreateNetwork")!;
        var random = new Random(1);
        Tensor<double> Ids(int seed) { var r = new Random(seed); return new Tensor<double>(new[] { 8 }, new Vector<double>(Enumerable.Range(0, 8).Select(_ => (double)r.Next(1, 14)).ToArray())); }
        if (network is AiDotNet.TextToSpeech.TtsModelBase<double> tts && tts.Voice is null)
            tts.Voice = new AiDotNet.TextToSpeech.TtsVoice<double> { ReferenceAudio = new Tensor<double>(new[] { tts.SampleRate }, new Vector<double>(Enumerable.Range(0, tts.SampleRate).Select(i => 0.3 * Math.Sin(i * 0.06)).ToArray())), ReferenceTokens = Ids(9) };
        network.SetTrainingMode(false);
        var listener = new L(log);
        Trace.Listeners.Add(listener);
        try
        {
            var p = new CompiledNeuralPredictor<double>(network, JitCompilationConfig.Default);
            for (int s = 1; s < 5; s++)
            {
                var x = Ids(s);
                var watch = Stopwatch.StartNew();
                var eager = network.Predict(x).ToArray();
                double te = watch.Elapsed.TotalMilliseconds; watch.Restart();
                var got = p.Predict(new[] { x })[0].ToArray();
                log.WriteLine($"{name} input {s}: eager {eager.Length} in {te:F0} ms, predictor {got.Length} in {watch.Elapsed.TotalMilliseconds:F0} ms, " +
                    (eager.Length == got.Length ? "max diff " + eager.Zip(got, (a, b) => Math.Abs(a - b)).DefaultIfEmpty().Max().ToString("R") : "LENGTHS DIFFER"));
            }
            log.WriteLine("disabled program tier: " + p.GetType().GetField("_programDisabled", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(p));
        }
        finally { Trace.Listeners.Remove(listener); }
    }
}
